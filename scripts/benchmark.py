"""Measure the real speed of each stage on this machine (no LLM calls, no index changes).

Usage:
    python -m scripts.benchmark data/reports/INFY_FY2026.pdf
"""

import argparse
import time
from pathlib import Path

from investor_rag.ingestion.chunker import FinancialReportChunker
from investor_rag.ingestion.loader import load_report_pages
from investor_rag.ingestion.report_file import parse_report_filename
from investor_rag.ingestion.tagger import ReportTagger
from investor_rag.retrieval.embeddings import FastEmbedDense, sparse_embeddings
from investor_rag.retrieval.reranker import Reranker


def timed(label: str, fn):
    t = time.perf_counter()
    result = fn()
    print(f"{label:<34} {time.perf_counter() - t:8.2f} s")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    info = parse_report_filename(args.pdf.name)

    pages = timed("Parse PDF (pymupdf4llm)", lambda: load_report_pages(args.pdf, info))
    pages = timed("Tag pages", lambda: ReportTagger().transform_documents(pages))
    chunks = timed("Chunk", lambda: FinancialReportChunker().transform_documents(pages))
    texts = [c.page_content for c in chunks]
    print(f"  -> {len(pages)} pages, {len(chunks)} chunks")

    dense = timed("Load bge-small", FastEmbedDense)
    timed(f"Embed {len(texts)} chunks (dense)", lambda: dense.embed_documents(texts))
    sparse = timed("Load BM25", sparse_embeddings)
    timed(f"Embed {len(texts)} chunks (BM25)", lambda: sparse.embed_documents(texts))

    reranker = timed("Load reranker", Reranker)
    query = "Revenue from operations consolidated statement of profit and loss"
    sample = chunks[:20]
    timed("Rerank 20 candidates (1 query)", lambda: reranker.rerank(query, sample, top_k=5))


if __name__ == "__main__":
    main()
