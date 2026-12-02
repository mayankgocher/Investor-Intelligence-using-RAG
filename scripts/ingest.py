"""Ingest reports from the command line (stop the web app first: Qdrant local mode is single-process).

Usage:
    python -m scripts.ingest                       # every PDF in data/reports/
    python -m scripts.ingest data/reports/INFY_FY2026.pdf
    python -m scripts.ingest --no-kpis             # parse + index only (no Groq calls)
    python -m scripts.ingest --kpis-only           # re-run KPI extraction on already-ingested reports
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from investor_rag.config import get_settings
from investor_rag.pipeline import build_services, extract_report_kpis, ingest_report
from investor_rag.storage import get_session, Report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdfs", nargs="*", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-kpis", action="store_true", help="skip KPI extraction (no LLM calls)")
    mode.add_argument("--kpis-only", action="store_true",
                      help="only re-run KPI extraction (reports must already be ingested)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    pdfs = args.pdfs or sorted(get_settings().reports_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found. Put reports in {get_settings().reports_dir}")
        return 1

    services = build_services()
    failed = 0
    for pdf in pdfs:
        t = time.perf_counter()
        if args.kpis_only:
            try:
                report = extract_report_kpis(pdf, services)
            except ValueError as err:
                print(f"{pdf.name}: skipped - {err}")
                failed += 1
                continue
        else:
            report = ingest_report(pdf, services, extract_kpis=not args.no_kpis)
        with get_session() as session:
            r = session.get(Report, report.id)
            print(f"{pdf.name}: {r.status} in {time.perf_counter() - t:.0f}s "
                  f"({r.page_count} pages, {r.chunk_count} chunks){' - ' + r.error if r.error else ''}")
            if r.status == "done":
                for k in r.kpis:
                    mark = "OK " if k.verified else ("-- " if not k.found else "?? ")
                    print(f"   {mark}{k.label:<36} {k.value_as_printed or '':>14} {k.unit_as_printed or '':<10} "
                          f"p{k.page_number or '-'} {', '.join(k.flags or [])}")
            failed += r.status != "done"
    services.index.client.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
