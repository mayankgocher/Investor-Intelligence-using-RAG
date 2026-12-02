"""Page-level metadata tagging: section, statement, basis and entity.

Rules (decided in the design):
- Tags are read from each page's *header zone*: the first 4 non-noise lines of its Markdown,
  stopping at the first table row or normal paragraph; lines 3-4 count only if they are a
  heading (#) or bold (**). Footers are never read.
- Labels come from fixed keyword lists.
- section, statement and basis carry forward to pages without a clue; entity does not.
- Tags are metadata for the LLM. They are not used to filter search results.

Runs in milliseconds per report: plain string matching, no model calls.
"""

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document

HEADER_ZONE_LINES = 4
_PAGE_NUMBER = re.compile(r"\**\d{1,4}\**")
_TAG = re.compile(r"<[^>]+>")

# Order matters: the first matching label wins.
SECTION_KEYWORDS: list[tuple[str, list[str]]] = [
    ("aoc1", ["form aoc-1", "form aoc 1", "form no. aoc-1", "form no aoc-1"]),
    ("auditor_report", ["independent auditor's report", "independent auditors' report",
                        "auditor's report", "report on the audit of"]),
    ("agm_notice", ["notice of the annual general meeting", "notice of annual general meeting",
                    "notice of agm"]),
    ("esg", ["business responsibility and sustainability", "brsr"]),
    ("governance", ["corporate governance"]),
    ("mdna", ["management discussion and analysis", "management's discussion and analysis",
              "management discussion & analysis"]),
    ("board_report", ["board's report", "boards' report", "directors' report",
                      "report of the directors"]),
    ("fin_standalone", ["standalone financial statements"]),
    ("fin_consolidated", ["consolidated financial statements"]),
]

STATEMENT_KEYWORDS: list[tuple[str, list[str]]] = [
    ("equity_changes", ["statement of changes in equity"]),
    ("cash_flow", ["statement of cash flows", "statement of cash flow", "cash flow statement"]),
    ("profit_and_loss", ["statement of profit and loss", "statement of profit & loss",
                         "profit and loss account"]),
    ("balance_sheet", ["balance sheet"]),
    ("notes", ["notes to the", "notes forming part"]),
]
_NOTES_LINE = re.compile(r"(^|\| )notes( \||$)")

FINANCIAL_SECTIONS = {"fin_standalone", "fin_consolidated"}
BASIS_SECTIONS = FINANCIAL_SECTIONS | {"auditor_report", "aoc1"}
ENTITY_SECTIONS = FINANCIAL_SECTIONS | {"aoc1"}

_COMPANY_NAME = re.compile(r"([A-Z][\w&.,'’()\- ]*?\s(?:Limited|Ltd\.?))(?![A-Za-z])")


def normalize(line: str) -> str:
    """Lowercase, strip Markdown/HTML markup, straighten quotes, collapse spaces."""
    line = _TAG.sub(" ", line)
    line = re.sub(r"[*#`_]", "", line)
    line = line.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", line).strip().lower()


def header_zone(text: str, max_lines: int = HEADER_ZONE_LINES) -> list[str]:
    """First lines of the page that can carry a section/statement/entity clue."""
    zone: list[str] = []
    in_picture = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("<!--"):
            in_picture = "start" in line.lower() and "-->" in line and "end" not in line.lower()
            continue
        if in_picture or _PAGE_NUMBER.fullmatch(line):
            continue
        if line.startswith("|"):
            break
        marked = line.startswith(("#", "**"))
        if not marked and len(line) > 120:       # a normal paragraph ends the zone
            break
        if len(zone) >= 2 and not marked:        # lines 3-4 must be a heading or bold
            break
        zone.append(line)
        if len(zone) == max_lines:
            break
    return zone


def _match(joined: str, table: list[tuple[str, list[str]]]) -> str | None:
    for label, keywords in table:
        if any(k in joined for k in keywords):
            return label
    return None


# A section keyword must start within the first characters of a line (room for a running
# prefix like "Statutory reports"), so body sentences and annexure titles that merely
# mention a section ("... set out in the Management's Discussion and Analysis") don't count.
SECTION_KEYWORD_MAX_START = 20


def _match_section(lines: list[str]) -> str | None:
    """First header-zone line (top to bottom) that starts with a section keyword."""
    for line in lines:
        best: tuple[int, str] | None = None
        for label, keywords in SECTION_KEYWORDS:
            for k in keywords:
                pos = line.find(k)
                if 0 <= pos <= SECTION_KEYWORD_MAX_START and (best is None or pos < best[0]):
                    best = (pos, label)
        if best:
            return best[1]
    return None


def _same_company(candidate: str, parent: str) -> bool:
    def n(s: str) -> str:
        s = re.sub(r"\bltd\b\.?", "limited", normalize(s))
        return re.sub(r"[^a-z0-9]", "", s)
    return n(candidate).endswith(n(parent))


# List items and footnotes ("- (14) Wholly-owned subsidiary of Infosys Fluido UK, Ltd.")
# name companies without being a page header, so they are skipped.
_LIST_LINE = re.compile(r"^\s*([-•–]|\(|\d)")


def find_entities(zone: list[str], parent: str) -> list[str]:
    """Company names in the header zone that are not the parent. Empty if none."""
    found: list[str] = []
    for line in zone:
        clean = re.sub(r"\s+", " ", re.sub(r"[*#`]|<[^>]+>", "", line)).strip()
        if _LIST_LINE.match(clean):
            continue
        for name in _COMPANY_NAME.findall(clean):
            name = name.strip(" ,.")
            if not _same_company(name, parent) and name not in found:
                found.append(name)
    return found


class ReportTagger(BaseDocumentTransformer):
    """Adds section / statement / basis / entity to each page Document, in page order."""

    def transform_documents(self, documents: Sequence[Document], **kwargs: Any) -> list[Document]:
        section, statement, basis = "overview", None, None
        out: list[Document] = []
        for doc in sorted(documents, key=lambda d: d.metadata["page_number"]):
            parent = doc.metadata["company_name"]
            zone = header_zone(doc.page_content)
            lines = [normalize(line) for line in zone]
            joined = " | ".join(lines)

            # Section: a line starting with a section keyword, else carry forward.
            new_section = _match_section(lines)
            found_statement = _match(joined, STATEMENT_KEYWORDS)
            if found_statement is None and _NOTES_LINE.search(joined):
                found_statement = "notes"
            # A statement title naming its basis ("Consolidated Balance Sheet") also sets
            # the section, e.g. right after the auditor's report.
            if new_section is None and found_statement:
                if "consolidated" in joined:
                    new_section = "fin_consolidated"
                elif "standalone" in joined:
                    new_section = "fin_standalone"
            if new_section and new_section != section:
                section = new_section
                statement = None
                basis = None

            # Statement: only meaningful inside the financial statements.
            if section in FINANCIAL_SECTIONS:
                if found_statement:
                    statement = found_statement
            else:
                statement = None

            # Basis: a word in the header zone wins, else follow the section, else carry.
            if section in BASIS_SECTIONS:
                if "standalone" in joined:
                    basis = "standalone"
                elif "consolidated" in joined:
                    basis = "consolidated"
                elif section == "fin_standalone":
                    basis = "standalone"
                elif section == "fin_consolidated":
                    basis = "consolidated"
            else:
                basis = None

            # Entity: per page, never carried forward.
            entity = [parent]
            if section in ENTITY_SECTIONS:
                others = find_entities(zone, parent)
                if others:
                    entity = others

            out.append(
                Document(
                    page_content=doc.page_content,
                    metadata={**doc.metadata, "section": section, "statement": statement,
                              "basis": basis, "entity": entity},
                )
            )
        return out
