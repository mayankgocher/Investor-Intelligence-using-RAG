"""End-to-end ingestion: PDF -> pages -> tags -> chunks -> Qdrant -> KPIs -> SQLite.

`build_services()` loads the models once (embeddings, BM25, reranker, Groq) and wires the
components together; the web app and the CLI scripts both use it.
"""

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from investor_rag.chat import ChatService
from investor_rag.config import get_settings
from investor_rag.ingestion.chunker import FinancialReportChunker
from investor_rag.ingestion.loader import load_report_pages
from investor_rag.ingestion.report_file import parse_report_filename
from investor_rag.ingestion.tagger import ReportTagger
from investor_rag.kpi.extractor import KPIExtractor
from investor_rag.retrieval.retriever import ReportRetriever
from investor_rag.retrieval.vector_index import VectorIndex
from investor_rag.storage import Report, get_session, save_kpis, start_report

log = logging.getLogger("investor_rag")

# Qdrant local mode is single-process; one ingestion at a time inside the app.
INGEST_LOCK = threading.Lock()


@dataclass
class Services:
    index: VectorIndex
    retriever: ReportRetriever
    extractor: KPIExtractor
    chat: ChatService


def build_services(use_reranker: bool = True) -> Services:
    from investor_rag.models import ensure_models
    from investor_rag.retrieval.embeddings import dense_embeddings, sparse_embeddings

    ensure_models(use_reranker)  # downloads any missing model, one file at a time with retries
    from investor_rag.retrieval.reranker import default_reranker

    index = VectorIndex(dense=dense_embeddings(), sparse=sparse_embeddings())
    retriever = ReportRetriever(index, default_reranker() if use_reranker else None)
    return Services(index=index, retriever=retriever, extractor=KPIExtractor(retriever),
                    chat=ChatService(retriever))


def extract_report_kpis(pdf_path: str | Path, services: Services) -> Report:
    """Re-run only KPI extraction for a report that is already ingested (chunks in Qdrant).

    Skips parsing, chunking and embedding. The report's previous KPI values are replaced.
    """
    info = parse_report_filename(Path(pdf_path).name)
    session = get_session()
    try:
        report = session.scalar(select(Report).where(Report.filename == info.filename))
        if report is None or report.status != "done" or not report.chunk_count:
            raise ValueError(f"{info.filename} is not ingested yet: run the full ingest first")
        with INGEST_LOCK:
            t = time.perf_counter()
            results = services.extractor.extract(info.company, info.company_name, info.fiscal_year)
            save_kpis(session, report, results, model=get_settings().groq_model)
        log.info("Re-extracted KPIs for %s in %.1fs", info.filename, time.perf_counter() - t)
        return report
    finally:
        session.close()


def ingest_report(pdf_path: str | Path, services: Services, extract_kpis: bool = True) -> Report:
    """Ingest one report. The report row's status ends as 'done' or 'failed'."""
    pdf_path = Path(pdf_path)
    info = parse_report_filename(pdf_path.name)
    session = get_session()
    report = start_report(session, info.company, info.company_name, info.fiscal_year, info.filename)
    timings: dict[str, float] = {}
    try:
        with INGEST_LOCK:
            t = time.perf_counter()
            pages = load_report_pages(pdf_path, info)
            timings["parse"] = time.perf_counter() - t

            t = time.perf_counter()
            pages = ReportTagger().transform_documents(pages)
            chunks = FinancialReportChunker().transform_documents(pages)
            timings["tag+chunk"] = time.perf_counter() - t

            t = time.perf_counter()
            services.index.delete_report(info.company, info.fiscal_year)
            services.index.add_chunks(chunks)
            timings["index"] = time.perf_counter() - t

            if extract_kpis:
                t = time.perf_counter()
                results = services.extractor.extract(info.company, info.company_name, info.fiscal_year)
                save_kpis(session, report, results, model=get_settings().groq_model)
                timings["kpis"] = time.perf_counter() - t

        report.page_count, report.chunk_count, report.status = len(pages), len(chunks), "done"
        session.commit()
        log.info("Ingested %s: %d pages, %d chunks, timings %s", info.filename, len(pages), len(chunks),
                 {k: round(v, 1) for k, v in timings.items()})
    except Exception as exc:  # keep the failure visible in the UI
        session.rollback()
        report.status, report.error = "failed", f"{type(exc).__name__}: {exc}"
        session.commit()
        log.exception("Ingestion failed for %s", info.filename)
    finally:
        session.close()
    return report
