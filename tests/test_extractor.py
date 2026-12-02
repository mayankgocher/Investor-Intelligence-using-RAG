from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from investor_rag.kpi.definitions import KPI_BY_KEY, KPIS
from investor_rag.kpi.extractor import KPIExtractor, KPIResult, apply_cross_checks, build_result, year_matches

CHUNK = Document(
    page_content="|**Revenue from Operations**|25|**10,75,675**|**9,80,136**|\n|**Total Income**||**11,04,637**|**9,98,114**|",
    metadata={"chunk_id": "RELIANCE_FY2026_p0101_c00", "page_number": 101, "section": "fin_consolidated",
              "statement": "profit_and_loss", "basis": "consolidated", "entity": ["Reliance Industries Limited"]},
)


def raw(value="10,75,675", unit="crore", year="2025-26", chunk="RELIANCE_FY2026_p0101_c00"):
    return KPIResult(found=True, value_as_printed=value, unit_as_printed=unit, year_column=year, chunk_id=chunk,
                     evidence="|Revenue from Operations|25|10,75,675|9,80,136|")


def test_verified_value_takes_page_and_tags_from_chunk():
    r = build_result(KPI_BY_KEY["revenue"], raw(), [CHUNK], "FY2026")
    assert r.verified and r.flags == []
    assert r.value_normalized == 1075675.0 and r.unit_normalized == "INR crore"
    assert (r.page_number, r.basis) == (101, "consolidated")


def test_previous_year_column_is_flagged():
    r = build_result(KPI_BY_KEY["revenue"], raw(value="9,80,136", year="2024-25"), [CHUNK], "FY2026")
    assert "year_mismatch" in r.flags and not r.verified


def test_value_not_in_chunk_is_flagged():
    r = build_result(KPI_BY_KEY["revenue"], raw(value="10,75,000"), [CHUNK], "FY2026")
    assert "value_not_in_source" in r.flags


def test_unknown_chunk_and_not_found():
    assert "unknown_chunk" in build_result(KPI_BY_KEY["revenue"], raw(chunk="nope"), [CHUNK], "FY2026").flags
    nf = build_result(KPI_BY_KEY["revenue"], KPIResult(found=False), [CHUNK], "FY2026")
    assert not nf.found and nf.flags == ["not_found"]


def test_unit_falls_back_to_chunk_and_lakh_converts():
    chunk = Document(page_content="(Rs in lakh)\n|Revenue|1,00,000|", metadata={**CHUNK.metadata})
    r = build_result(KPI_BY_KEY["revenue"], raw(value="1,00,000", unit=None), [chunk], "FY2026")
    assert r.value_normalized == 1000.0


def test_eps_is_not_unit_converted():
    chunk = Document(page_content="|Basic (inI)|31|59.69|51.47|", metadata={**CHUNK.metadata})
    r = build_result(KPI_BY_KEY["basic_eps"], raw(value="59.69", unit="per share"), [chunk], "FY2026")
    assert r.value_normalized == 59.69 and r.unit_normalized == "INR per share" and r.verified


def test_year_matches():
    assert year_matches("2025-26", "FY2026") and year_matches("March 31, 2026", "FY2026")
    assert not year_matches("2024-25", "FY2026") and not year_matches("2025", "FY2026")


def test_cross_check_flags_both_kpis():
    rev = build_result(KPI_BY_KEY["revenue"], raw(value="11,04,637"), [CHUNK], "FY2026")
    tot = build_result(KPI_BY_KEY["total_income"], raw(value="10,75,675"), [CHUNK], "FY2026")
    results = {"revenue": rev, "total_income": tot}
    apply_cross_checks(results)
    assert all("check_failed:revenue<=total_income" in r.flags for r in results.values())


class FakeRetriever:
    def retrieve(self, query, company, fiscal_year):
        return [CHUNK]


def test_extract_runs_all_kpis_and_survives_llm_errors():
    def fake(inputs):
        if inputs["label"] == "Revenue from operations":
            return raw()
        if inputs["label"] == "Total income":
            return raw(value="11,04,637")
        raise RuntimeError("simulated Groq failure")

    results = KPIExtractor(FakeRetriever()).extract("RELIANCE", "Reliance Industries Limited", "FY2026",
                                                    chain=RunnableLambda(fake))
    assert set(results) == {k.key for k in KPIS}
    assert results["revenue"].verified and results["total_income"].verified
    assert results["total_assets"].flags == ["llm_error"]


def test_llm_error_message_is_logged(caplog):
    def fake(inputs):
        raise RuntimeError("model_decommissioned")

    with caplog.at_level("WARNING", logger="investor_rag.kpi.extractor"):
        KPIExtractor(FakeRetriever()).extract("RELIANCE", "Reliance Industries Limited", "FY2026",
                                              chain=RunnableLambda(fake))
    assert "RuntimeError: model_decommissioned" in caplog.text
    assert "KPI revenue (RELIANCE FY2026)" in caplog.text
