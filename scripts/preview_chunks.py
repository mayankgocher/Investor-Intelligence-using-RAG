"""Check parsing, page tags and chunks for one report, without indexing or LLM calls.

Use it on every new report before ingesting: if a section boundary or statement is tagged
wrong, extend the keyword lists in investor_rag/ingestion/tagger.py.

Usage:
    python -m scripts.preview_chunks data/reports/RELIANCE_FY2026.pdf
Writes data/preview/<report>.json with every chunk and its metadata.
"""

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from investor_rag.config import get_settings
from investor_rag.ingestion.chunker import FinancialReportChunker
from investor_rag.ingestion.loader import load_report_pages
from investor_rag.ingestion.report_file import parse_report_filename
from investor_rag.ingestion.tagger import ReportTagger
from investor_rag.ingestion.tokens import count_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()

    info = parse_report_filename(args.pdf.name)
    pages = ReportTagger().transform_documents(load_report_pages(args.pdf, info))
    chunks = FinancialReportChunker().transform_documents(pages)

    print(f"{info.company_name} {info.fy_label}: {len(pages)} pages, {len(chunks)} chunks\n")
    print("Sections (page ranges):")
    for (section, basis), group in groupby(pages, key=lambda p: (p.metadata["section"], p.metadata["basis"])):
        nums = [p.metadata["page_number"] for p in group]
        print(f"  {section:<17} {basis or '':<13} p{nums[0]}-{nums[-1]}")
    print("\nMain statements found:")
    for p in pages:
        m = p.metadata
        if m["statement"] in ("balance_sheet", "profit_and_loss", "cash_flow") or m["entity"] != [info.company_name]:
            print(f"  p{m['page_number']:<4} {m['basis'] or '':<13} {m['statement'] or '':<16} {', '.join(m['entity'])}")

    sizes = [count_tokens(c.page_content) for c in chunks]
    print(f"\nChunk tokens: max {max(sizes)}, over 400: {sum(s > 400 for s in sizes)}, "
          f"over 512: {sum(s > 512 for s in sizes)}, under 50: {sum(s < 50 for s in sizes)}")
    print("Chunks per section:", dict(Counter(c.metadata["section"] for c in chunks)))

    out_dir = get_settings().data_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.pdf.stem}.json"
    out.write_text(json.dumps([{"text": c.page_content, "metadata": c.metadata} for c in chunks],
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
