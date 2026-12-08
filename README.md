# PaperPilot
A research intelligence workspace for cited question answering, structured paper briefs, and multi-paper comparison. Inspired by the supplied PaperPilot Build Guide, with page-safe chunking and a single generation call for a brief or comparison.

## Start (Windows PowerShell)
Requires Python 3.11 or 3.12, internet access for the first embedding model download, and a Groq key from https://console.groq.com/keys. The default model is configurable; verify access at https://console.groq.com/docs/models. No API key is needed for indexing or retrieval-only inspection.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```
Paste your own key into `.env`, then save. On Linux/macOS use `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, `cp .env.example .env`, and `python -m streamlit run streamlit_app.py`.

## Architecture
PDF -> PyMuPDF -> page/section chunks -> local BGE embeddings -> persistent ChromaDB.
Question -> optional single rewrite -> vector or BM25+vector RRF -> selected evidence -> Groq -> source-number validation -> research workspace.

## Demo papers (download manually; not bundled)
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- BERT: https://arxiv.org/abs/1810.04805
- LoRA: https://arxiv.org/abs/2106.09685
- Retrieval-Augmented Generation: https://arxiv.org/abs/2005.11401
- Lost in the Middle: https://arxiv.org/abs/2307.03172
Respect each paper's usage terms. Use text-based PDFs. Index first in Library, then try Paper brief, Evidence explorer, or Compare papers. The PDF download link in each source accompanies a page number; automatic in-browser page jumping is not included.

## API (optional)
`python -m uvicorn api:app --host 127.0.0.1 --port 8000` then open http://127.0.0.1:8000/docs. Use one local process at a time for writes to the shared library. API is unauthenticated; never expose it publicly as-is.

## Tests and evaluation
`python -m pytest -q`. Core tests use a generated PDF and fake LLM/store. Live Chroma/embedding/Groq/Streamlit integration is not covered by these tests. See `eval/README.md` to create your reviewed benchmark. Run `python -m eval.run_eval --mode vector` and again with `--mode hybrid`. Add `--answers` to measure LLM-judged supported and correct answers and refusal rates. Do not invent performance figures. Results saved to reports/.

## Design and tradeoffs
- Strict 220-word chunk cap and 40-word overlap, constrained to a PDF page and detected section. No cross-page citation ambiguity, but evidence spanning pages can be missed.
- Hybrid search uses BM25 + RRF; low-cosine vector candidates are filtered, while lexical candidates may still enter through BM25. The threshold and front-matter penalty are provisional and should be calibrated.
- One generation call for each summary or comparison rather than multiple sequential LLM calls. Per-paper retrieval helps balance evidence. Missing information may still be missed by retrieval.
- Internal S-prefixed source IDs avoid confusion with paper bibliography references. Groq JSON Object Mode returns structured claims and comparison cells. The app validates source IDs and per-paper citation ownership, renders the result, and omits invalid claims or cells with a partial-result warning. Rejected output is available only as explicitly unverified debug text in the session. Comparison uses explicit cell IDs and per-cell allowed sources. A conservative numeric-score guard in briefs and comparison results requires verbatim prose evidence; ambiguous table-only scores may be omitted. These checks do not establish semantic entailment or factual correctness. Robust table extraction remains unsupported.
- Query rewriting only for likely follow-ups. No autonomous multi-step agent.
- Local embeddings, remote generation: selected document passages are sent to Groq. Do not upload confidential data without permission.
- No OCR or robust table/equation extraction; title and section detection are heuristics. Streamlit uses a random session-specific collection and PDF directory; reopening a session can require reuploading, and server files can remain after a session ends. The optional local API still uses the default shared library. Keep cloud testing private with public PDFs: no durable rate limiting, authentication in the app itself, retention cleanup or spend cap. Before public deployment review these limits and licenses, including PyMuPDF's AGPL/commercial terms. No claim of production readiness.
- Docker configuration and CI provided but not executed here. First model download and cloud access are required for full integration.

## Project structure
`paperpilot/` core modules, `streamlit_app.py` UI, `api.py` API, `eval/` evaluation runner and instructions, `tests/` offline checks, `.github/workflows/` CI, Docker files. No credentials or copyrighted paper PDFs are included.

### Optional synthetic smoke corpus
Run `python -m eval.make_smoke_corpus`, upload the three generated PDFs from `data/synthetic/`, and run `python -m eval.run_eval --golden eval/smoke.jsonl`. These fictional documents and nine questions are for pipeline smoke checks only, not portfolio quality metrics. For real results, use the five genuine papers and a manually reviewed golden set. Running this generator again creates a new PDF hash and new IDs; upload the newly generated files.

## Private cloud testing
Deploy `streamlit_app.py` with Python 3.11 and set `GROQ_API_KEY` in Streamlit Secrets. Use only public research PDFs; do not upload personal or confidential documents. The app server embeds locally and sends retrieved excerpts to Groq. The session library is separate from the terminal benchmark library. No live accuracy benchmark has been published.
