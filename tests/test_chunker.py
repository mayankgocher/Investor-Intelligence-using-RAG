from langchain_core.documents import Document

from investor_rag.ingestion.chunker import FinancialReportChunker, header_block, split_blocks
from investor_rag.ingestion.tokens import count_tokens

META = {"page_number": 101, "company": "RELIANCE", "fiscal_year": "FY2026", "section": "fin_consolidated",
        "statement": "profit_and_loss", "basis": "consolidated", "entity": ["Reliance Industries Limited"]}


def chunker(**kw):
    return FinancialReportChunker(max_tokens=kw.get("max_tokens", 120), min_tokens=kw.get("min_tokens", 12),
                                  overlap_tokens=kw.get("overlap", 10),
                                  header_block_max_tokens=kw.get("header_max", 40))


def table(n_rows):
    head = ["||||(Iin crore)|", "|---|---|---|---|", "||**Notes**|**2025-26**|**2024-25**|"]
    rows = [f"|Line item number {i} with a fairly long label|{i}|{i},00,000|{i},11,111|" for i in range(n_rows)]
    return "\n".join(head + rows)


def test_header_block_takes_rows_up_to_year_row():
    rows = table(3).splitlines()
    assert header_block(rows) == rows[:3]
    infosys = ["||||(In`crore)|", "|---|---|---|---|", "|**Particulars**|**Note**|**As at Mar**|**ch 31,**|",
               "|||**2026**|**2025**|", "|Assets||||"]
    assert header_block(infosys) == infosys[:4]
    no_year = ["|Name|Country|", "|---|---|", "|Jio|India|", "|Retail|India|"]
    assert header_block(no_year) == no_year[:3]


def test_split_blocks_keeps_order():
    kinds = [k for k, _ in split_blocks("intro text\n|a|b|\n|---|---|\n|1|2|\nafter text")]
    assert kinds == ["text", "table", "text"]


def test_small_page_is_one_chunk_with_metadata_and_id():
    page = Document(page_content="###### Credit Rating\nS&P raised the rating from BBB+ to A- in December 2025.",
                    metadata=META)
    chunks = chunker().transform_documents([page])
    assert len(chunks) == 1
    m = chunks[0].metadata
    assert m["heading_level_6"] == "Credit Rating" and m["section"] == "fin_consolidated"
    assert m["chunk_id"] == "RELIANCE_FY2026_p0101_c00"


def test_tiny_pieces_merge_forward():
    text = ("###### Liquidity and Capital Resources\n\n###### Macro Environment\n"
            + "FY 2025-26 saw heightened volatility in financial markets. " * 6)
    chunks = chunker().transform_documents([Document(page_content=text, metadata=META)])
    assert len(chunks) == 1
    assert "Liquidity and Capital Resources" in chunks[0].page_content
    assert chunks[0].metadata["heading_level_6"] == "Macro Environment"


def test_big_table_is_split_with_header_block_and_heading_repeated():
    text = "###### Consolidated Statement of Profit and Loss\n" + table(30)
    chunks = chunker().transform_documents([Document(page_content=text, metadata=META)])
    assert len(chunks) > 1
    for c in chunks:
        assert "(Iin crore)" in c.page_content and "2025-26" in c.page_content
        assert c.page_content.lstrip().startswith("###### Consolidated Statement of Profit and Loss")
        assert c.metadata["page_number"] == 101
    rows = [r for c in chunks for r in c.page_content.splitlines() if r.startswith("|Line item")]
    assert len(rows) == 30                                  # every row kept exactly once


def test_table_that_fits_is_never_split():
    text = "###### Note 12\n" + "Some explanation of the note. " * 20 + "\n" + table(4)
    chunks = chunker(max_tokens=150).transform_documents([Document(page_content=text, metadata=META)])
    holders = [c for c in chunks if "|Line item number 0" in c.page_content]
    assert len(holders) == 1 and "|Line item number 3" in holders[0].page_content


def test_huge_header_block_is_not_repeated():
    wide_head = "|" + "|".join(f"**Very long garbled column header {i}**" for i in range(12)) + "|"
    rows = [wide_head, "|" + "---|" * 12] + [f"|row {i}|" + "1|" * 11 for i in range(40)]
    text = "###### Subsidiaries\n" + "\n".join(rows)
    chunks = chunker().transform_documents([Document(page_content=text, metadata=META)])
    assert sum("Very long garbled column header 0" in c.page_content for c in chunks) == 1
    assert all(count_tokens(c.page_content) <= 140 for c in chunks)


def test_never_merges_across_pages():
    p1 = Document(page_content="###### A\nshort", metadata={**META, "page_number": 1})
    p2 = Document(page_content="###### B\n" + "long text here. " * 20, metadata={**META, "page_number": 2})
    chunks = chunker().transform_documents([p1, p2])
    assert {c.metadata["page_number"] for c in chunks} == {1, 2}
