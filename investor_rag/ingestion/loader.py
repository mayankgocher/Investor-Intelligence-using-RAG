"""Load a PDF as one LangChain Document per page (Markdown text).

We call pymupdf4llm 2.1 directly instead of the `langchain-pymupdf4llm` loader: that package
pins pymupdf4llm 1.28.0, which on two-page spreads (e.g. Reliance) merges the left and right
pages into one table and drops the "fi" ligature ("Profit" -> "Proft"). The output here is the
same shape the LangChain loader produces: one Document per page.
"""

import re
from pathlib import Path

import pymupdf4llm
from langchain_core.documents import Document

from investor_rag.ingestion.report_file import ReportFile

_PICTURE_MARKER = re.compile(r"<!--.*?-->", re.DOTALL)
_MIN_PAGE_CHARS = 30


# A row label split across two cells, e.g. "|Ba|sic (inI)|" or "|**Ea**|**rnings Per ...**|":
# a first cell of 1-3 letters followed by a cell starting with a lowercase letter.
_SPLIT_LABEL = re.compile(r"^\|(\**)([A-Za-z]{1,3})\**\|\**([a-z])")


def _repair_split_labels(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith("|"):
            line = _SPLIT_LABEL.sub(lambda m: f"|{m[1]}{m[2]}{m[3]}", line, count=1)
        lines.append(line)
    return "\n".join(lines)


def _normalize(text: str) -> str:
    """Light, meaning-preserving clean-up of parser output."""
    text = (
        text.replace(" ", " ")    # non-breaking space
        .replace("‑", "-")        # non-breaking hyphen
        .replace("‐", "-")        # hyphen
        .replace("­", "")         # soft hyphen
    )
    return _repair_split_labels(text)


def _is_blank(text: str) -> bool:
    """Blank or image-only page (nothing but picture markers and whitespace)."""
    return len(_PICTURE_MARKER.sub("", text).strip()) < _MIN_PAGE_CHARS


def load_report_pages(pdf_path: str | Path, report: ReportFile) -> list[Document]:
    """Parse the PDF and return one Document per non-blank page, in page order."""
    pages = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    docs: list[Document] = []
    for page in pages:
        text = _normalize(page["text"])
        if _is_blank(text):
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": report.filename,
                    "page_number": int(page["metadata"]["page_number"]),  # PDF page, 1-based
                    "company": report.company,
                    "company_name": report.company_name,
                    "fiscal_year": report.fiscal_year,
                },
            )
        )
    return docs
