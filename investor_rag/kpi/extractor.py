"""KPI extraction: one Groq call per KPI, structured output, code-side parsing and verification.

The LLM only *reads*: it returns the value exactly as printed, its unit, the year column it
used, the chunk it came from and the evidence row. Page, entity and basis come from that
chunk's metadata. Code parses the number, converts units and runs the checks.
"""

import logging
import re
from dataclasses import asdict, dataclass, field

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from investor_rag.kpi.definitions import KPIS, KPIDefinition
from investor_rag.kpi.numbers import digits_key, numbers_in_text, parse_indian_number, to_crore
from investor_rag.llm import format_chunks
from investor_rag.retrieval.retriever import ReportRetriever

log = logging.getLogger(__name__)


class KPIResult(BaseModel):
    """What the LLM returns for one KPI."""

    found: bool = Field(description="False if the excerpts do not contain this KPI. Never guess.")
    value_as_printed: str | None = Field(None, description="The value exactly as printed, e.g. '10,75,675' or '(1,246)'.")
    unit_as_printed: str | None = Field(None, description="The unit stated for the table, e.g. 'crore', 'lakh', 'million'; 'per share' for EPS.")
    year_column: str | None = Field(None, description="Header of the column the value was taken from, e.g. '2025-26' or 'March 31, 2026'.")
    chunk_id: str | None = Field(None, description="chunk_id of the excerpt containing the value.")
    evidence: str | None = Field(None, description="The full table row (or sentence) the value was copied from.")


SYSTEM_PROMPT = """You extract one financial KPI from excerpts of an Indian company's annual report.

Rules:
1. Use the CONSOLIDATED financial statements of {company_name} (the parent company).
   Each excerpt has metadata: prefer excerpts with basis 'consolidated' and entity '{company_name}'.
   Do not use standalone figures or figures of a subsidiary or other entity.
2. Use the CURRENT-YEAR column: {fy_label}, the year ended 31 March {end_year}.
   Tables show the current and previous year side by side; never take the previous year ({prev_label}).
3. Copy the value EXACTLY as printed (keep commas and brackets). Do not calculate, round or convert.
4. unit_as_printed: the unit stated for that table (e.g. 'crore'); the rupee symbol may appear as a
   stray letter such as `, I, H or K before 'in crore'. For EPS use 'per share'.
5. If the KPI is not in the excerpts, return found=false. Never guess."""

USER_PROMPT = """KPI: {label}
What to extract: {guidance}

Excerpts:
{context}"""

_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", USER_PROMPT)])


@dataclass
class ExtractedKPI:
    kpi: str
    label: str
    found: bool
    value_as_printed: str | None = None
    unit_as_printed: str | None = None
    value_normalized: float | None = None
    unit_normalized: str | None = None
    year_column: str | None = None
    chunk_id: str | None = None
    page_number: int | None = None
    section: str | None = None
    statement: str | None = None
    basis: str | None = None
    entity: list[str] = field(default_factory=list)
    evidence: str | None = None
    verified: bool = False
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _fy_parts(fiscal_year: str) -> tuple[int, str, str]:
    end = int(fiscal_year[2:])
    return end, f"FY{end - 1}-{str(end)[-2:]}", f"FY{end - 2}-{str(end - 1)[-2:]}"


def year_matches(year_column: str | None, fiscal_year: str) -> bool:
    """True if the column label refers to the current financial year (e.g. '2025-26' or '2026')."""
    if not year_column:
        return False
    end = int(fiscal_year[2:])
    col = year_column.replace("–", "-").replace(" ", "")
    if f"{end - 1}-{str(end)[-2:]}" in col or f"{end - 1}-{end}" in col:
        return True
    return str(end) in col and f"{end - 1}-{str(end - 1)[-2:]}" not in col


def _unit_from_chunk(text: str) -> str | None:
    m = re.search(r"in\s*(crore|lakh|lac|million|billion|thousand)", text, re.IGNORECASE)
    return m.group(1).lower() if m else None


def build_result(kpi: KPIDefinition, raw: KPIResult | None, chunks: list[Document],
                 fiscal_year: str) -> ExtractedKPI:
    """Turn the LLM's answer into a parsed, verified record."""
    result = ExtractedKPI(kpi=kpi.key, label=kpi.label, found=bool(raw and raw.found))
    if raw is None:
        result.flags.append("llm_error")
        return result
    if not raw.found:
        result.flags.append("not_found")
        return result

    result.value_as_printed = raw.value_as_printed
    result.unit_as_printed = raw.unit_as_printed
    result.year_column = raw.year_column
    result.chunk_id = raw.chunk_id
    result.evidence = raw.evidence

    by_id = {c.metadata.get("chunk_id"): c for c in chunks}
    chunk = by_id.get(raw.chunk_id)
    if chunk is None:
        result.flags.append("unknown_chunk")
    else:
        m = chunk.metadata
        result.page_number = m.get("page_number")
        result.section, result.statement, result.basis = m.get("section"), m.get("statement"), m.get("basis")
        result.entity = list(m.get("entity") or [])
        if digits_key(raw.value_as_printed) not in numbers_in_text(chunk.page_content):
            result.flags.append("value_not_in_source")

    value = parse_indian_number(raw.value_as_printed)
    if value is None:
        result.flags.append("unparseable_value")
    elif kpi.unit_kind == "per_share":
        result.value_normalized, result.unit_normalized = value, "INR per share"
    else:
        unit = raw.unit_as_printed
        if to_crore(1.0, unit) is None and chunk is not None:
            unit = _unit_from_chunk(chunk.page_content)
        converted = to_crore(value, unit)
        if converted is None:
            result.flags.append("unit_unknown")
        else:
            result.value_normalized, result.unit_normalized = converted, "INR crore"

    if not year_matches(raw.year_column, fiscal_year):
        result.flags.append("year_mismatch")

    result.verified = result.found and not result.flags
    return result


CROSS_CHECKS = [
    ("revenue", "total_income", "revenue<=total_income"),
    ("profit_before_tax", "total_income", "profit_before_tax<=total_income"),
    ("total_equity", "total_assets", "total_equity<=total_assets"),
]


def apply_cross_checks(results: dict[str, ExtractedKPI]) -> None:
    """Flag both KPIs when a relationship that must hold does not."""
    for small, big, name in CROSS_CHECKS:
        a, b = results.get(small), results.get(big)
        if a and b and a.value_normalized is not None and b.value_normalized is not None:
            if a.value_normalized > b.value_normalized:
                for r in (a, b):
                    r.flags.append(f"check_failed:{name}")
                    r.verified = False


class KPIExtractor:
    def __init__(self, retriever: ReportRetriever, llm=None):
        self.retriever = retriever
        self._llm = llm  # a chat model; resolved lazily so tests can inject a fake chain

    def _chain(self) -> Runnable:
        if self._llm is None:
            from investor_rag.llm import chat_model
            self._llm = chat_model()
        structured = self._llm.with_structured_output(KPIResult)
        return (_PROMPT | structured).with_retry(stop_after_attempt=2)

    def extract(self, company: str, company_name: str, fiscal_year: str,
                chain: Runnable | None = None) -> dict[str, ExtractedKPI]:
        end, fy_label, prev_label = _fy_parts(fiscal_year)
        chain = chain or self._chain()

        contexts = [self.retriever.retrieve(k.query, company, fiscal_year) for k in KPIS]
        inputs = [
            {"company_name": company_name, "fy_label": fy_label, "end_year": end,
             "prev_label": prev_label, "label": k.label, "guidance": k.guidance,
             "context": format_chunks(chunks)}
            for k, chunks in zip(KPIS, contexts)
        ]
        raws = chain.batch(inputs, config={"max_concurrency": 4}, return_exceptions=True)

        results = {}
        for kpi, chunks, raw in zip(KPIS, contexts, raws):
            if isinstance(raw, Exception):
                log.warning("KPI %s (%s %s): LLM call failed: %s: %s",
                            kpi.key, company, fiscal_year, type(raw).__name__, raw)
                raw = None
            results[kpi.key] = build_result(kpi, raw, chunks, fiscal_year)
        apply_cross_checks(results)
        return results
