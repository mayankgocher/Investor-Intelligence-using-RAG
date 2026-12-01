"""Report filenames and company names.

Filenames follow `<NSE_SYMBOL>_FY<year the financial year ends>.pdf`, e.g. `RELIANCE_FY2026.pdf`
for FY2025-26. The symbol is mapped to the company's legal name using NSE's `EQUITY_L.csv`
(download it into data/reference/) or, if that file is missing, the bundled
`company_names.csv`, which covers the project's 10 companies.
"""

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from investor_rag.config import get_settings

FILENAME_PATTERN = re.compile(r"^(?P<symbol>[A-Z0-9&\-]+)_FY(?P<year>\d{4})\.pdf$", re.IGNORECASE)


class InvalidReportFile(ValueError):
    """Raised when a report's filename or company symbol is not acceptable."""


@dataclass(frozen=True)
class ReportFile:
    company: str          # NSE symbol, e.g. "RELIANCE"
    fiscal_year: str      # e.g. "FY2026" (= FY2025-26)
    company_name: str     # legal name, e.g. "Reliance Industries Limited"
    filename: str

    @property
    def fy_label(self) -> str:
        """Human label, e.g. 'FY2025-26'."""
        end = int(self.fiscal_year[2:])
        return f"FY{end - 1}-{str(end)[-2:]}"


@lru_cache
def company_lookup() -> dict[str, str]:
    """Map NSE symbol -> legal company name."""
    ref = get_settings().reference_dir
    path = ref / "EQUITY_L.csv" if (ref / "EQUITY_L.csv").exists() else ref / "company_names.csv"
    names: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip().upper(): (v or "").strip() for k, v in row.items() if k}
            if row.get("SYMBOL") and row.get("NAME OF COMPANY"):
                names[row["SYMBOL"].upper()] = row["NAME OF COMPANY"]
    return names


def parse_report_filename(filename: str) -> ReportFile:
    """Validate a filename like 'RELIANCE_FY2026.pdf' and resolve the company name."""
    name = Path(filename).name
    match = FILENAME_PATTERN.match(name)
    if not match:
        raise InvalidReportFile(
            f"'{name}' does not match <NSE_SYMBOL>_FY<year>.pdf, e.g. RELIANCE_FY2026.pdf"
        )
    symbol = match["symbol"].upper()
    year = int(match["year"])
    if not 2000 <= year <= 2100:
        raise InvalidReportFile(f"Unexpected financial year in '{name}'")
    company_name = company_lookup().get(symbol)
    if not company_name:
        raise InvalidReportFile(
            f"Unknown NSE symbol '{symbol}'. Add NSE's EQUITY_L.csv to data/reference/ "
            "or add the company to data/reference/company_names.csv."
        )
    return ReportFile(
        company=symbol,
        fiscal_year=f"FY{year}",
        company_name=company_name,
        filename=f"{symbol}_FY{year}.pdf",
    )
