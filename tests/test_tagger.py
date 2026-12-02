from langchain_core.documents import Document

from investor_rag.ingestion.tagger import ReportTagger, header_zone

PARENT = "Reliance Industries Limited"
TABLE = "||||(Iin crore)|\n|---|---|---|---|\n||**Notes**|**2025-26**|**2024-25**|\n|Revenue|1|10|9|"


def page(n, text):
    return Document(page_content=text, metadata={"page_number": n, "company_name": PARENT})


def tag(pages):
    return {d.metadata["page_number"]: d.metadata for d in ReportTagger().transform_documents(pages)}


def test_header_zone_stops_at_table_and_caps_lines():
    text = "**Consolidated Financial Statements**\n\n###### Balance Sheet\n**As at 31 March 2026**\n" + TABLE
    assert header_zone(text) == ["**Consolidated Financial Statements**", "###### Balance Sheet",
                                 "**As at 31 March 2026**"]


def test_lines_three_and_four_must_be_heading_or_bold():
    text = "Line one\nLine two\nplain line three\n### Heading four"
    assert header_zone(text) == ["Line one", "Line two"]


def test_sections_statements_and_carry_forward():
    meta = tag([
        page(1, "# Chairman's letter\nSome text"),
        page(2, "**Board's Report**\nText"),
        page(3, "**Standalone Financial Statements**\n###### Balance Sheet\n" + TABLE),
        page(4, "**Standalone Financial Statements**\n###### Statement of Profit and Loss\n" + TABLE),
        page(5, "| a note table continues |\n|---|"),                       # no clue: carried forward
        page(6, "**Consolidated Financial Statements**\n###### Notes\n**To the Consolidated Financial Statements**"),
    ])
    assert meta[1]["section"] == "overview" and meta[1]["statement"] is None
    assert meta[2]["section"] == "board_report" and meta[2]["basis"] is None
    assert (meta[3]["section"], meta[3]["statement"], meta[3]["basis"]) == ("fin_standalone", "balance_sheet", "standalone")
    assert meta[4]["statement"] == "profit_and_loss"
    assert (meta[5]["section"], meta[5]["statement"], meta[5]["basis"]) == ("fin_standalone", "profit_and_loss", "standalone")
    assert (meta[6]["section"], meta[6]["statement"], meta[6]["basis"]) == ("fin_consolidated", "notes", "consolidated")


def test_statement_title_with_basis_word_sets_section_after_auditor_report():
    meta = tag([
        page(1, "###### Report on the audit of the Consolidated Financial Statements\nOpinion text"),
        page(2, "###### Consolidated Balance Sheet\n" + TABLE),
    ])
    assert meta[1]["section"] == "auditor_report" and meta[1]["basis"] == "consolidated"
    assert (meta[2]["section"], meta[2]["statement"]) == ("fin_consolidated", "balance_sheet")


def test_entity_detects_subsidiaries_and_is_not_carried_forward():
    meta = tag([
        page(1, "**Consolidated Financial Statements**\n###### Consolidated Balance Sheet\n" + TABLE),
        page(2, "**Consolidated Financial Statements**\n**Reliance Retail Ventures Limited**\n**Annexure A**\n"
                "###### **Consolidated Balance Sheet**\n" + TABLE),
        page(3, "**Jio Platforms Limited**\n**Consolidated Financial StatementsReliance Retail Ve tures Limited**\n" + TABLE),
        page(4, "| continued |\n|---|"),
    ])
    assert meta[1]["entity"] == [PARENT]
    assert meta[2]["entity"] == ["Reliance Retail Ventures Limited"]
    assert meta[3]["entity"][0] == "Jio Platforms Limited" and len(meta[3]["entity"]) == 2
    assert meta[4]["entity"] == [PARENT]


def test_list_lines_naming_subsidiaries_are_not_entities():
    meta = tag([page(1, "**Standalone Financial Statements**\n- (14) Wholly-owned subsidiary of Fluido Oy\n"
                        "- (15) Wholly-owned subsidiary of Infosys Fluido UK, Ltd.")])
    assert meta[1]["entity"] == [PARENT]


def test_body_sentence_mentioning_a_section_does_not_switch_section():
    meta = tag([
        page(1, "**Board's Report**\nText"),
        page(2, "Other disclosures and information are set out in the Management's Discussion and Analysis.\nMore"),
        page(3, "**Annexure 4: Independent auditor's certificate on corporate governance**\nText"),
        page(4, "**Board's report**\n**4. Corporate governance**\nText"),
        page(5, "**Statutory reports Management's discussion and analysis**\nText"),
    ])
    assert [meta[p]["section"] for p in range(1, 6)] == ["board_report"] * 4 + ["mdna"]


def test_parent_name_glued_to_header_is_still_the_parent():
    meta = tag([page(1, "**Consolidated Financial StatementsReliance Industries Limited**\n###### Balance Sheet\n" + TABLE)])
    assert meta[1]["entity"] == [PARENT]
