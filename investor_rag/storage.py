"""SQLite storage (SQLAlchemy 2.0). Swap to Postgres by changing DATABASE_URL.

Tables:
- reports:      one row per uploaded report, with processing status
- kpi_values:   one row per KPI per report, with evidence and verification flags
- golden_kpis:  hand-checked correct values, for the evaluation (filled later)
"""

from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from investor_rag.config import get_settings


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company: Mapped[str] = mapped_column(String(32), index=True)
    company_name: Mapped[str] = mapped_column(String(200))
    fiscal_year: Mapped[str] = mapped_column(String(8), index=True)
    filename: Mapped[str] = mapped_column(String(200), unique=True)
    page_count: Mapped[int | None] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="processing")  # processing / done / failed
    error: Mapped[str | None] = mapped_column(Text)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    kpis: Mapped[list["KPIValue"]] = relationship(back_populates="report", cascade="all, delete-orphan")


class KPIValue(Base):
    __tablename__ = "kpi_values"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id"), index=True)
    kpi: Mapped[str] = mapped_column(String(40))
    label: Mapped[str] = mapped_column(String(100))
    found: Mapped[bool] = mapped_column(Boolean)
    value_as_printed: Mapped[str | None] = mapped_column(String(64))
    unit_as_printed: Mapped[str | None] = mapped_column(String(64))
    value_normalized: Mapped[float | None] = mapped_column(Float)
    unit_normalized: Mapped[str | None] = mapped_column(String(32))
    year_column: Mapped[str | None] = mapped_column(String(64))
    page_number: Mapped[int | None] = mapped_column(Integer)
    chunk_id: Mapped[str | None] = mapped_column(String(80))
    section: Mapped[str | None] = mapped_column(String(32))
    statement: Mapped[str | None] = mapped_column(String(32))
    basis: Mapped[str | None] = mapped_column(String(16))
    entity: Mapped[list | None] = mapped_column(JSON)
    evidence: Mapped[str | None] = mapped_column(Text)
    verified: Mapped[bool] = mapped_column(Boolean, default=False)
    flags: Mapped[list | None] = mapped_column(JSON)
    model: Mapped[str | None] = mapped_column(String(64))
    extracted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    report: Mapped[Report] = relationship(back_populates="kpis")


class GoldenKPI(Base):
    __tablename__ = "golden_kpis"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company: Mapped[str] = mapped_column(String(32))
    fiscal_year: Mapped[str] = mapped_column(String(8))
    kpi: Mapped[str] = mapped_column(String(40))
    value_normalized: Mapped[float] = mapped_column(Float)
    page_number: Mapped[int | None] = mapped_column(Integer)


@lru_cache
def _session_factory(url: str) -> sessionmaker:
    if url.startswith("sqlite:///"):
        get_settings().data_dir.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def get_session(url: str | None = None) -> Session:
    return _session_factory(url or get_settings().database_url)()


# -- small repository helpers ------------------------------------------------------------

def start_report(session: Session, company: str, company_name: str, fiscal_year: str, filename: str) -> Report:
    """Create the report row, or reset an existing one for re-ingestion."""
    report = session.scalar(select(Report).where(Report.filename == filename))
    if report is None:
        report = Report(company=company, company_name=company_name, fiscal_year=fiscal_year, filename=filename)
        session.add(report)
    report.status, report.error, report.ingested_at = "processing", None, _now()
    report.kpis.clear()
    session.commit()
    return report


def save_kpis(session: Session, report: Report, results: dict, model: str) -> None:
    report.kpis.clear()
    for r in results.values():
        report.kpis.append(KPIValue(
            kpi=r.kpi, label=r.label, found=r.found, value_as_printed=r.value_as_printed,
            unit_as_printed=r.unit_as_printed, value_normalized=r.value_normalized,
            unit_normalized=r.unit_normalized, year_column=r.year_column, page_number=r.page_number,
            chunk_id=r.chunk_id, section=r.section, statement=r.statement, basis=r.basis,
            entity=r.entity, evidence=r.evidence, verified=r.verified, flags=r.flags, model=model,
        ))
    session.commit()


def list_reports(session: Session) -> list[Report]:
    return list(session.scalars(select(Report).order_by(Report.company, Report.fiscal_year)))
