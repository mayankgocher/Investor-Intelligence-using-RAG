"""Table-aware chunking for annual-report pages.

Steps (see the chunking design doc):
1. Split each page at every Markdown heading (MarkdownHeaderTextSplitter, all six levels).
2. Merge pieces under `min_tokens` forward into the next piece on the same page.
3. Enforce `max_tokens`:
   a. break an oversized piece into text and table blocks,
   b. pack blocks back into chunks without splitting any table that fits,
   c. split text that is too long on its own with RecursiveCharacterTextSplitter (+ overlap),
   d. split tables that are too long on their own by rows, repeating the header block
      (rows up to the |---| separator + at most two column-name rows) unless that header
      block is itself over `header_block_max_tokens`,
   e. put the nearest heading on top of every later piece of a split section.
4. Every chunk carries its page's metadata + heading keys + a stable chunk_id.
"""

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from investor_rag.config import get_settings
from investor_rag.ingestion.tokens import count_tokens

HEADING_KEYS = [(("#" * i), f"heading_level_{i}") for i in range(1, 7)]
_SEPARATOR_ROW = re.compile(r"^\|\s*:?-{3,}")
_YEAR = re.compile(r"20\d\d")


def is_table_line(line: str) -> bool:
    return line.strip().startswith("|")


def split_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into consecutive ('table' | 'text', block) pairs, keeping order."""
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        kind = "table" if is_table_line(line) else "text"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)
        else:
            blocks.append((kind, [line]))
    return [(kind, "\n".join(lines)) for kind, lines in blocks if "".join(lines).strip()]


def header_block(rows: list[str]) -> list[str]:
    """Rows to repeat on every piece of a split table.

    All rows up to and including the |---| separator, plus the column-name rows right after
    it: up to and including the first row containing a year (max two rows); if neither of
    the next two rows has a year, just the first one.
    """
    sep = next((i for i, r in enumerate(rows) if _SEPARATOR_ROW.match(r.strip())), None)
    if sep is None:
        return []
    after = rows[sep + 1: sep + 3]
    take = 1 if after else 0
    for i, row in enumerate(after):
        if _YEAR.search(row):
            take = i + 1
            break
    return rows[: sep + 1 + take]


def nearest_heading(metadata: dict) -> str:
    """The deepest heading_level_N in the metadata, as a Markdown heading line."""
    for level in range(6, 0, -1):
        text = metadata.get(f"heading_level_{level}")
        if text:
            return f"{'#' * level} {text}"
    return ""


class FinancialReportChunker(BaseDocumentTransformer):
    """Turns tagged page Documents into search-ready chunks (LangChain document transformer)."""

    def __init__(self, max_tokens: int | None = None, min_tokens: int | None = None,
                 overlap_tokens: int | None = None, header_block_max_tokens: int | None = None):
        s = get_settings()
        self.max_tokens = max_tokens or s.chunk_max_tokens
        self.min_tokens = min_tokens or s.chunk_min_tokens
        self.overlap_tokens = s.text_overlap_tokens if overlap_tokens is None else overlap_tokens
        self.header_block_max_tokens = header_block_max_tokens or s.header_block_max_tokens
        self._heading_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=HEADING_KEYS, strip_headers=False)

    # -- LangChain interface -------------------------------------------------------------
    def transform_documents(self, documents: Sequence[Document], **kwargs: Any) -> list[Document]:
        chunks: list[Document] = []
        for page in documents:
            chunks.extend(self.chunk_page(page))
        return chunks

    # -- one page --------------------------------------------------------------------------
    def chunk_page(self, page: Document) -> list[Document]:
        sections = self._heading_split(page.page_content)        # step 1
        sections = self._merge_tiny(sections)                      # step 2
        texts_and_meta: list[tuple[str, dict]] = []
        for text, heading_meta in sections:                        # step 3
            for piece in self._limit_size(text, heading_meta):
                texts_and_meta.append((piece, heading_meta))

        meta = page.metadata
        out = []
        for i, (text, heading_meta) in enumerate(texts_and_meta):
            chunk_id = f"{meta['company']}_{meta['fiscal_year']}_p{meta['page_number']:04d}_c{i:02d}"
            out.append(Document(page_content=text,
                                metadata={**meta, **heading_meta, "chunk_id": chunk_id}))
        return out

    def _heading_split(self, text: str) -> list[tuple[str, dict]]:
        return [(d.page_content, dict(d.metadata)) for d in self._heading_splitter.split_text(text)
                if d.page_content.strip()]

    def _merge_tiny(self, sections: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
        """A piece under min_tokens joins the start of the next piece (same page only).
        The merged piece keeps the next piece's heading metadata. A tiny last piece stays."""
        merged: list[tuple[str, dict]] = []
        carry: str | None = None
        for text, meta in sections:
            if carry is not None:
                text = f"{carry}\n\n{text}"
                carry = None
            if count_tokens(text) < self.min_tokens:
                carry = text
                continue
            merged.append((text, meta))
        if carry is not None:
            merged.append((carry, sections[-1][1] if sections else {}))
        return merged

    def _limit_size(self, text: str, heading_meta: dict) -> list[str]:
        if count_tokens(text) <= self.max_tokens:
            return [text]

        units: list[str] = []                                       # 3a + 3c + 3d
        for kind, block in split_blocks(text):
            if count_tokens(block) <= self.max_tokens:
                units.append(block)
            elif kind == "text":
                units.extend(self._split_text(block))
            else:
                units.extend(self._split_table(block))

        # Tiny units (a title, "For the year ended ...") join the unit that follows them,
        # the same rule as step 2, so a statement's first table piece keeps its title.
        joined: list[str] = []
        carry = ""
        for unit in units:
            unit = f"{carry}\n{unit}" if carry else unit
            carry = ""
            if count_tokens(unit) < self.min_tokens:
                carry = unit
            else:
                joined.append(unit)
        if carry:
            joined.append(carry)
        units = joined

        pieces: list[str] = []                                      # 3b: pack in order
        current, used = "", 0
        for unit in units:
            n = count_tokens(unit)
            if current and used + n > self.max_tokens:
                pieces.append(current)
                current, used = "", 0
            current = f"{current}\n{unit}" if current else unit
            used += n
        if current:
            pieces.append(current)

        heading = nearest_heading(heading_meta)                     # 3e
        if heading:
            pieces = [pieces[0]] + [
                p if p.lstrip().startswith(heading) else f"{heading}\n{p}" for p in pieces[1:]]
        return pieces

    def _split_text(self, block: str) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_tokens, chunk_overlap=self.overlap_tokens,
            length_function=count_tokens)
        return splitter.split_text(block)

    def _split_table(self, block: str) -> list[str]:
        rows = block.splitlines()
        header = header_block(rows)
        header_text = "\n".join(header)
        if header and count_tokens(header_text) > self.header_block_max_tokens:
            header, header_text = [], ""                            # safety net
        body = rows[len(header):]
        budget = self.max_tokens - (count_tokens(header_text) if header_text else 0)

        pieces: list[str] = []
        current: list[str] = []
        used = 0
        for row in body:
            n = count_tokens(row)
            if current and used + n > budget:
                pieces.append("\n".join(header + current))
                current, used = [], 0
            current.append(row)
            used += n
        if current:
            pieces.append("\n".join(header + current))
        return pieces
