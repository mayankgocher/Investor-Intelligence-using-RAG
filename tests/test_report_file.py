import pytest

from investor_rag.ingestion.report_file import InvalidReportFile, parse_report_filename


def test_valid_filename_resolves_company():
    r = parse_report_filename("RELIANCE_FY2026.pdf")
    assert (r.company, r.fiscal_year, r.company_name) == ("RELIANCE", "FY2026", "Reliance Industries Limited")
    assert r.fy_label == "FY2025-26"


def test_lowercase_and_path_are_normalised():
    r = parse_report_filename("/some/dir/infy_fy2026.pdf")
    assert r.filename == "INFY_FY2026.pdf"


@pytest.mark.parametrize("name", ["Reliance annual report.pdf", "RELIANCE_2026.pdf", "RELIANCE_FY26.pdf",
                                  "RELIANCE_FY2026.docx", "../../etc/passwd"])
def test_bad_filenames_are_rejected(name):
    with pytest.raises(InvalidReportFile):
        parse_report_filename(name)


def test_unknown_symbol_is_rejected():
    with pytest.raises(InvalidReportFile, match="Unknown NSE symbol"):
        parse_report_filename("NOTACOMPANY_FY2026.pdf")
