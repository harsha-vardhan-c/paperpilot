# PaperPilot — Research Intelligence with RAG

PaperPilot is a Retrieval-Augmented Generation (RAG) application for exploring research papers. It turns uploaded PDFs into a searchable research library, retrieves relevant passages, and generates answers with traceable, page-level source references.

[![Live demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://paperpilot-vnofiwppftazu79yndqpqc.streamlit.app/) ![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white) [![Core tests](https://github.com/harsha-vardhan-c/paperpilot/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/harsha-vardhan-c/paperpilot/actions/workflows/tests.yml)

**Live application:** [Launch PaperPilot](https://paperpilot-vnofiwppftazu79yndqpqc.streamlit.app/)  
**Status:** Deployed portfolio project. Use public, text-based research PDFs only. The hosted demo may require access/sign-in.

## Problem statement

Reading multiple research papers to find specific methods, datasets or results is time-consuming. General-purpose LLMs can also generate unsupported answers. PaperPilot addresses this by retrieving evidence directly from the selected papers before generating a response and exposing the supporting passages for inspection.

## Key features

| Workspace | Capabilities |
| --- | --- |
| **Research library** | Upload, index, view and remove PDF papers in a browser-session workspace. |
| **Evidence explorer** | Ask questions across selected papers using vector or hybrid retrieval; inspect cited excerpts and PDF page numbers. |
| **Paper brief** | Generate structured summaries covering the problem, method, data, results and limitations; flag unsupported findings. |
| **Compare papers** | Compare 2–5 papers side by side, validate references against the appropriate paper and flag unavailable or invalid findings. |
| **Retrieval evaluation** | Inspect ranked evidence independently of the LLM; run a reviewed benchmark locally using the evaluation scripts. |

Additional capabilities include optional follow-up query rewriting, structured JSON generation, citation ID validation, partial-result warnings, insufficient-evidence responses and Markdown result export.

## Architecture

```mermaid
flowchart TD
    A[Research PDFs] --> B[PyMuPDF text extraction]
    B --> C[Page and section-aware chunking]
    C --> D[BGE embeddings]
    D --> E[(ChromaDB)]
    Q[Research question or selected papers] --> R[Retrieval]
    E --> R
    R --> V[Vector similarity]
    R --> H[BM25 + vector search + RRF]
    V --> X[Selected evidence]
    H --> X
    X --> L[Groq LLM - structured JSON]
    L --> K[Source ID and evidence checks]
    K --> U[Streamlit research workspace]
```

The ingestion pipeline extracts PDF text and stores chunks with paper IDs, detected sections and page numbers. By default, chunks contain up to 220 words with 40-word overlap. Hybrid search combines lexical BM25 and vector rankings using Reciprocal Rank Fusion (RRF). Generation receives the retrieved excerpts rather than the full library. The application validates source IDs, checks paper ownership in comparisons and conservatively filters ambiguous numerical scores in briefs and comparison results.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Language | Python |
| User interface & hosting | Streamlit, Streamlit Community Cloud |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers, BAAI/bge-small-en-v1.5 (CPU) |
| Vector database | ChromaDB |
| Retrieval | Cosine similarity, BM25, Reciprocal Rank Fusion |
| LLM | Groq API, openai/gpt-oss-20b by default (configurable) |
| Optional local API | FastAPI, Uvicorn |
| Quality checks | pytest, GitHub Actions, Streamlit AppTest |
| Packaging | Docker / Docker Compose (optional) |

## Try the live demo

1. Open [PaperPilot](https://paperpilot-vnofiwppftazu79yndqpqc.streamlit.app/).
2. Download public PDFs such as [BERT](https://arxiv.org/abs/1810.04805) and [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
3. Upload and index the PDFs under **Library**.
4. Open **Evidence explorer**, select the papers, and choose vector or hybrid retrieval.
5. Try: **What are the two pre-training tasks used in BERT, and how do they work?**
6. Inspect the answer's source passages, or explore Paper brief and Compare papers.

Example refusal test: *What is the current population of Bengaluru, according to these research papers?* An unrelated question should receive an insufficient-evidence response, not an invented answer.

## Run locally

Requirements: Python 3.11 or 3.12, internet access for the initial embedding model download, and a [Groq API key](https://console.groq.com/keys) for generation. Indexing and retrieval inspection do not require a Groq key.

### Windows (PowerShell)

```powershell
git clone https://github.com/harsha-vardhan-c/paperpilot.git
cd paperpilot
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Set your own `GROQ_API_KEY` in `.env` before starting the app. If using Python 3.12, replace `py -3.11` with `py -3.12`. Open http://localhost:8501.

### Linux / macOS

```bash
git clone https://github.com/harsha-vardhan-c/paperpilot.git
cd paperpilot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Set GROQ_API_KEY in .env
python -m streamlit run streamlit_app.py
```

Use a supported Python version. See [environment configuration](.env.example) for the model, retrieval mode, chunking and index settings. Never commit API keys. For Streamlit deployment, configure `GROQ_API_KEY` in Streamlit Secrets.

### Optional local API and Docker

The local FastAPI service can be started with `python -m uvicorn api:app --host 127.0.0.1 --port 8000`; its API documentation is at http://127.0.0.1:8000/docs. It uses a shared local library and has no built-in authentication. Do not expose it publicly.

Docker configuration is included for optional local use: configure `.env`, then run `docker compose up --build`. The Docker runtime has not been independently verified in this release.

## Project structure

```text
paperpilot/
├── paperpilot/
│   ├── config.py           # Environment and model settings
│   ├── ingest.py           # PDF extraction and chunking
│   ├── store.py            # Embeddings, ChromaDB, hybrid retrieval
│   ├── llm.py              # Groq client
│   ├── prompts.py          # Structured output and source validation
│   └── service.py          # Research workflows
├── streamlit_app.py        # Main application
├── api.py                  # Optional local REST API
├── eval/                   # Benchmark tools and instructions
├── tests/                  # Unit tests and startup smoke test
├── .github/workflows/      # Continuous integration
├── .streamlit/             # Streamlit settings
├── .env.example            # Configuration template
├── requirements.txt        # Python dependencies
├── Dockerfile
└── docker-compose.yml
```

## Testing and evaluation

The application was manually exercised with the BERT and Transformer papers. Seven of nine functionality checks passed, and paper briefs and cross-paper comparisons were partial passes. Both Q&A retrieval modes worked in the final regression tests. The latest application-code CI run before the documentation update passed **26 core tests** plus a real Streamlit/ChromaDB startup, rerun and separate-session constructor smoke test. See [CI history](https://github.com/harsha-vardhan-c/paperpilot/actions).

```bash
python -m pytest -q
python tests/cloud_startup.py
```

Core tests use generated PDFs and test doubles; the startup check does not call the cloud LLM. A formal benchmark on a reviewed research question set has not yet been completed. The evaluation runner supports hit rate at k, MRR, latency and optional LLM-judged answer quality. Follow [the evaluation guide](eval/README.md) to prepare and index a benchmark corpus before running:

```bash
python -m eval.run_eval --golden eval/golden.jsonl --mode vector
python -m eval.run_eval --golden eval/golden.jsonl --mode hybrid
```

Add `--answers` for optional cloud-LLM generation and judging (provider costs may apply). For a synthetic pipeline smoke check, use `python -m eval.make_smoke_corpus`, index the generated PDFs in the local shared library via the optional API, and run the evaluator with `--golden eval/smoke.jsonl`. Synthetic smoke checks are not accuracy benchmarks.

## Known limitations

- Citation validation checks reference structure and ownership, not whether every claim is semantically entailed by the source.
- PDF extraction does not reliably reconstruct tables, equations or scanned pages. Numerical results may be omitted when evidence is ambiguous. Paper briefs and comparisons may be incomplete or misinterpret passages; title and section detection are heuristic.
- Retrieval may miss relevant evidence. A successful refusal on an unrelated question does not establish universal hallucination prevention.
- Embeddings run locally on the application server; retrieved passages are sent to Groq. Browser sessions use separate collections and PDF directories, but this is not a production security boundary. Uploaded data can persist on the server after a session ends.
- No production-grade authentication within the app, retention cleanup, durable rate limiting or spending limits. Use public PDFs only; do not upload sensitive material.

This is a portfolio implementation of evidence-grounded RAG, not a production research service or an autonomous AI agent. Review dependency licensing (including PyMuPDF's AGPL/commercial terms) before redistribution or commercial deployment. No project license has been specified.

---

**Author:** [Harshavardhan C](https://github.com/harsha-vardhan-c)
