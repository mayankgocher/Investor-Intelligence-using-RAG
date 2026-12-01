"""FastAPI app: upload reports, view verified KPIs, chat with cited answers.

Run:  uvicorn app.main:app --reload
Then open http://127.0.0.1:8000
"""

import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy import select

from investor_rag.config import get_settings
from investor_rag.ingestion.report_file import InvalidReportFile, parse_report_filename
from investor_rag.pipeline import Services, build_services, ingest_report
from investor_rag.storage import Report, get_session, list_reports, start_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=APP_DIR / "templates")
services: Services | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global services
    settings = get_settings()
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    services = build_services()          # loads embedding, BM25 and reranker models once
    yield
    services.index.client.close()


app = FastAPI(title="Investor Intelligence RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


def _report_dict(r: Report, with_kpis: bool = False) -> dict:
    data = {
        "id": r.id, "company": r.company, "company_name": r.company_name, "fiscal_year": r.fiscal_year,
        "filename": r.filename, "status": r.status, "error": r.error, "page_count": r.page_count,
        "chunk_count": r.chunk_count, "ingested_at": r.ingested_at.isoformat() if r.ingested_at else None,
    }
    if with_kpis:
        data["kpis"] = [{
            "kpi": k.kpi, "label": k.label, "found": k.found, "value_as_printed": k.value_as_printed,
            "unit_as_printed": k.unit_as_printed, "value_normalized": k.value_normalized,
            "unit_normalized": k.unit_normalized, "year_column": k.year_column, "page_number": k.page_number,
            "basis": k.basis, "entity": k.entity, "statement": k.statement, "evidence": k.evidence,
            "verified": k.verified, "flags": k.flags or [],
        } for k in r.kpis]
    return data


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/reports")
def get_reports():
    with get_session() as session:
        return [_report_dict(r) for r in list_reports(session)]


@app.get("/api/reports/{report_id}")
def get_report(report_id: int):
    with get_session() as session:
        report = session.get(Report, report_id)
        if report is None:
            raise HTTPException(404, "Report not found")
        return _report_dict(report, with_kpis=True)


@app.post("/api/reports", status_code=202)
def upload_report(background: BackgroundTasks, file: UploadFile = File(...)):
    """Save the PDF and ingest it in the background. Poll /api/reports for status."""
    try:
        info = parse_report_filename(file.filename or "")
    except InvalidReportFile as exc:
        raise HTTPException(400, str(exc)) from exc
    if (file.content_type or "").lower() not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(400, "Only PDF files are accepted.")

    target = get_settings().reports_dir / info.filename        # name rebuilt from parsed parts
    with open(target, "wb") as out:
        shutil.copyfileobj(file.file, out)
    with open(target, "rb") as f:
        if f.read(5) != b"%PDF-":
            target.unlink(missing_ok=True)
            raise HTTPException(400, "The file is not a valid PDF.")

    with get_session() as session:
        report = start_report(session, info.company, info.company_name, info.fiscal_year, info.filename)
        report_id = report.id
    background.add_task(ingest_report, target, services)
    return {"id": report_id, "status": "processing", "filename": info.filename}


class ChatRequest(BaseModel):
    report_id: int
    question: str = Field(min_length=2, max_length=1000)
    session_id: str | None = None


@app.post("/api/chat")
def chat(req: ChatRequest):
    with get_session() as session:
        report = session.get(Report, req.report_id)
        if report is None or report.status != "done":
            raise HTTPException(400, "Report not found or not ready yet.")
        company, name, fy = report.company, report.company_name, report.fiscal_year
    session_id = req.session_id or uuid.uuid4().hex
    answer = services.chat.ask(session_id, req.question, company, name, fy)
    return {"session_id": session_id, "answer": answer.answer, "search_query": answer.search_query,
            "sources": answer.sources}


@app.post("/api/chat/reset")
def chat_reset(session_id: str):
    services.chat.reset(session_id)
    return {"ok": True}


@app.get("/pdfs/{filename}")
def get_pdf(filename: str):
    """Serve a stored report so citations can open it at a page (#page=N)."""
    try:
        info = parse_report_filename(filename)
    except InvalidReportFile as exc:
        raise HTTPException(404, "Not found") from exc
    path = get_settings().reports_dir / info.filename
    if not path.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type="application/pdf")


@app.get("/api/companies")
def companies():
    """Reports ready for chat, for the company/year picker."""
    with get_session() as session:
        rows = session.scalars(select(Report).where(Report.status == "done").order_by(Report.company))
        return [{"id": r.id, "label": f"{r.company_name} · {r.fiscal_year}"} for r in rows]
