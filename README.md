# Investor Intelligence RAG

**Verified KPI extraction and cited Q&A over Indian annual reports.**

LLMs get numbers in annual reports wrong in quiet ways: they take last year's column, quote standalone
instead of consolidated figures, pick a subsidiary's statement that looks identical to the parent's, or
invent a number. This project extracts 8 headline KPIs from 300+ page Indian annual reports with the
page, the evidence row and deterministic verification for every value, and answers questions with
page citations.

Stack: LangChain · pymupdf4llm · Qdrant (hybrid dense + BM25, RRF) · FastEmbed (bge-small, MiniLM
reranker) · Groq (llama-3.3-70b) · SQLite · FastAPI. Runs locally on a CPU laptop; the only paid
component is the Groq API.

## How it works

```
PDF ─► pymupdf4llm (Markdown per page) ─► page tagger ─► table-aware chunker ─► Qdrant (dense + BM25)
                                            │ section, statement,                    │
                                            │ basis, entity                          ▼
                                                              query ─► hybrid search (RRF, 20) ─► reranker (top 5)
                                                                                     │
                                       ┌─────────────────────────────────────────────┴──────────────┐
                                       ▼                                                            ▼
                         KPI extraction (Groq, 1 call per KPI)                          Chat (Groq): cited answers,
                         value as printed → code parses Indian numbers,                 follow-up rewriting
                         converts to ₹ crore, verifies → SQLite
```

**Key design decisions**

| Stage | Decision | Why |
|---|---|---|
| Parsing | pymupdf4llm 2.1 called directly, wrapped into LangChain Documents | 50/50 arithmetic checks passed on the main statements of Infosys and Reliance. The `langchain-pymupdf4llm` loader pins 1.28.0, which merges two-page spreads into one table and turns "Profit" into "Proft". |
| Page tagging | Rule-based: section, statement, standalone/consolidated, entity from each page's first 4 lines | "Revenue from operations" appears on 15 pages of Reliance's report; only one is the parent's consolidated P&L. Tags are sent to the LLM (not used as filters). ~5–8 ms per report. |
| Chunking | Heading split → merge pieces < 50 tokens → 400-token limit; tables never split if they fit; big tables split by rows with unit and year-column rows repeated; heading repeated on later pieces | LangChain's standard splitters left ~half of table chunks without their unit row or year columns, or produced chunks over bge-small's 512-token limit. |
| Retrieval | Qdrant local, hybrid bge-small + BM25 with RRF, filtered by company and year; MiniLM cross-encoder 20 → 5 | Embeddings are weak on numbers and exact line-item names; BM25 matches them. |
| KPI extraction | One structured-output call per KPI; LLM copies the value as printed; code parses and converts | LLMs are unreliable at arithmetic and Indian digit grouping (10,75,675). |
| Verification | Value must appear in the cited chunk; year column must be the current year; cross-KPI checks (revenue ≤ total income, PBT ≤ total income, equity ≤ assets) | Values that fail are shown as "Needs review", not hidden. |

Design write-ups: *Chunking Strategy* and *KPI Definitions* docs (see the project notes).

## Setup (Windows, macOS or Linux)

Requires Python 3.11+ and a Groq API key.

```bash
cd "D:\Projects\GenAI\Investor Intelligence using Rag"
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
# edit .env and set GROQ_API_KEY
```

The first run downloads the local models from Hugging Face (bge-small ~70 MB, BM25 vocabulary,
MiniLM reranker ~90 MB, tokenizer) into `data/models/` (git-ignored). It fetches one file at a
time and retries on connection resets, since some networks cut parallel downloads. Later runs
load from that folder and make no model downloads.

### Add reports

Put annual report PDFs in `data/reports/`, named `<NSE_SYMBOL>_FY<year the FY ends>.pdf`:

| Company | File |
|---|---|
| Reliance Industries, FY2025-26 | `RELIANCE_FY2026.pdf` |
| Infosys, FY2025-26 | `INFY_FY2026.pdf` |

The 10 project companies are in `data/reference/company_names.csv`. For any other NSE company, download
NSE's `EQUITY_L.csv` (list of listed securities) into `data/reference/`.

### Check a report before ingesting (no API calls)

```bash
python -m scripts.preview_chunks data/reports/RELIANCE_FY2026.pdf
```

Prints the detected sections and page ranges, where the main statements are, subsidiary pages, and
chunk statistics. If a section is mis-tagged, add its wording to the keyword lists in
`investor_rag/ingestion/tagger.py`.

### Ingest

Either upload through the web app, or batch from the command line (stop the web app first: Qdrant
local mode allows one process at a time):

```bash
python -m scripts.ingest                 # all PDFs in data/reports/
python -m scripts.ingest --no-kpis       # parse + index only, no Groq calls
python -m scripts.ingest --kpis-only     # re-run KPI extraction only (already ingested)
```

A ~380-page report takes a few minutes on a laptop CPU (mostly PDF parsing and embedding).

### Run the app

```bash
uvicorn app.main:app
```

Open http://127.0.0.1:8000: upload reports, see the 8 KPIs with page links, evidence and
verification badges, and ask questions with cited answers.

### Measure speed on your machine

```bash
python -m scripts.benchmark data/reports/INFY_FY2026.pdf
```

### Tests

```bash
pytest
```

52 tests, fully offline (stand-in embeddings and fake LLMs).

## Project structure

```
investor_rag/
  config.py                 settings (.env)
  ingestion/
    report_file.py          filename rules, NSE symbol -> company name
    loader.py               pymupdf4llm -> one LangChain Document per page, light clean-up
    tagger.py               ReportTagger: section / statement / basis / entity
    chunker.py              FinancialReportChunker: table-aware chunking
    tokens.py               bge-small token counting
  retrieval/
    embeddings.py           bge-small (dense) + BM25 (sparse) via FastEmbed
    vector_index.py         Qdrant hybrid store, RRF, company/year filter
    reranker.py             MiniLM cross-encoder
    retriever.py            20 candidates -> rerank -> top 5
  kpi/
    definitions.py          the 8 KPIs, queries, extraction guidance
    extractor.py            Groq structured output, verification, cross-checks
    numbers.py              Indian number parsing, unit conversion
  chat.py                   follow-up rewriting, cited answers
  storage.py                SQLite: reports, kpi_values, golden_kpis
  pipeline.py               end-to-end ingestion
app/                        FastAPI + dashboard
scripts/                    ingest, preview_chunks, benchmark
tests/                      offline test suite
```

## Known limitations (version 1)

- Words glued together inside table cells by the parser ("Profit for theyear") weaken keyword matching.
- Tables whose header block is over 150 tokens (very wide subsidiary lists) don't repeat their header on
  later pieces.
- Verification confirms the value is in the cited chunk and in the current-year column; it does not
  yet check that the chunk is the parent's consolidated statement.
- Chat history is in memory (lost on restart). Banks, NBFCs and insurers use different statement
  formats and are out of scope.

## Roadmap

- Evaluation: golden set of hand-checked KPIs, retrieval recall@k / MRR ablation (BM25, dense, hybrid,
  + reranker), extraction accuracy and error types, chat faithfulness and citation accuracy.
- Risk factors and growth drivers as cited bullet points.
- Agentic comparison questions across companies.
