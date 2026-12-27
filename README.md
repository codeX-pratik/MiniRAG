# MiniRAG — Transparent Retrieval-Augmented Generation Engine

A lightweight, CPU-first, full-stack Retrieval-Augmented Generation (RAG) engine built **from scratch** without LangChain, LlamaIndex, ChromaDB, or FAISS. Every core stage — document validation, text cleaning, word-based chunking, batch embeddings, NumPy cosine similarity, pure-Python Okapi BM25 + Reciprocal Rank Fusion (RRF), SQLite vector persistence, prompt construction, citation validation, and evaluation — is implemented directly in small, typed, tested modules.

## Stack & Design Choices

- **Backend:** Python (`3.14.11` verified locally; `>=3.11`), FastAPI, Pydantic, PyMuPDF, NumPy, SQLite (`WAL` + `float32` BLOBs + in-memory matrix cache)
- **Embeddings:**
  - Production / cloud deploy: **Gemini REST API** (`gemini-embedding-001`, 768-d — zero PyTorch, ~68 MB idle RAM on Render Free)
  - Optional offline benchmark mode: `sentence-transformers` (`all-MiniLM-L6-v2`, 384-d)
- **LLM Generation:** **Groq REST API** (`qwen/qwen3.8-27b`, bounded retries on `429`/`5xx`/timeout, fail-fast on `401`/`403`; key stays strictly on backend)
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4 — editorial Light & Dark themes, landing page with animated pipeline diagram, interactive demo, filterable benchmark dashboard, and responsive 3-panel research workspace
- **Key Guardrails:**
  - Default chunking is **160 words / 32-word overlap** (aligned to `all-MiniLM-L6-v2`'s 256-token limit).
  - Cross-page chunks track `page_start` and `page_end`; SHA-256 hashes deduplicate both files and chunks.
  - Threshold short-circuiting refuses out-of-domain queries **with 0 LLM calls**.
  - Citation validation verifies `[C#]` tags against actually retrieved chunks (source-reference integrity, **not** factual entailment).
  - v1 scope is single-turn grounded QA; OCR for scanned PDFs is explicitly rejected.

## Project Structure

```text
MiniRAG/
├── backend/
│   ├── config.py                  # Env-driven Pydantic settings
│   ├── logging_config.py          # Standard-library logging
│   ├── exceptions.py              # Typed domain exceptions
│   ├── models.py                  # Shared domain & API schemas
│   ├── main.py                    # FastAPI app factory & CORS
│   ├── core/
│   │   ├── document_processor.py  # Validation, %PDF- magic, PyMuPDF/TXT, scanned detection
│   │   ├── text_cleaner.py        # De-hyphenation, repeated header/footer & page-num stripping
│   │   ├── chunker.py             # Word-based chunker, cross-page metadata, dedupe
│   │   ├── embeddings.py          # EmbeddingProvider, L2 norm, .npy save/load
│   │   ├── similarity.py          # Manual NumPy cosine similarity & Top-K ranking
│   │   ├── storage.py             # SQLite WAL + float32 BLOBs + matrix cache
│   │   ├── bm25.py                # Pure-Python Okapi BM25 & RRF
│   │   ├── retriever.py           # Dense, BM25, and Hybrid retrieval engine
│   │   ├── llm_provider.py        # Groq REST provider (retries + auth fail-fast)
│   │   ├── prompt_builder.py      # [C1]/[C2] tagged grounded prompts
│   │   ├── citations.py           # Citation extraction, validation, refusal detection
│   │   ├── eval_store.py          # SQLite eval questions, runs & failure traces
│   │   ├── eval_generator.py      # Stage 1 draft question generator (human review)
│   │   ├── eval_runner.py         # Isolated Stage 2 retrieval & Stage 3 E2E runners
│   │   └── service.py             # Ingestion & single-turn QA orchestration
│   ├── api/                       # workspaces, documents, chat, eval, health routers
│   └── scripts/debug_retrieval.py # CLI retrieval inspector (no LLM required)
├── evaluation/
│   ├── sample_docs/               # Corpus for reproducible experiments
│   ├── dataset.json               # 12 questions (9 answerable, 3 unanswerable)
│   ├── metrics.py                 # P@K, R@K, MRR, citation & refusal helpers, P50/P95
│   ├── run_eval.py                # Runs experiments -> JSON & CSV
│   └── results/                   # Saved real all-MiniLM-L6-v2 benchmark run
├── frontend/                      # React + TypeScript + Vite + Tailwind v4 UI
├── tests/                         # 77 offline pytest unit, API, security & concurrency tests
├── requirements-local.txt
├── requirements-deploy.txt
└── render.yaml
```

## Quick Start (Local)

Run commands from the **project root** (`MiniRAG/`):

### 1. Backend
```powershell
Copy-Item .env.example .env
python -m pip install -r requirements-local.txt
python -m uvicorn backend.main:app --reload --port 8000
```

Add `GEMINI_API_KEY` (embeddings) and `GROQ_API_KEY` (LLM) in `.env`.

### 2. Frontend
```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` requests to `http://127.0.0.1:8000`.

### 3. Tests, Debug CLI & Evaluation
```powershell
# Run full offline test suite (unit + real PyMuPDF + FastAPI TestClient)
python -m pytest

# Inspect retrieval without calling an LLM
python -m backend.scripts.debug_retrieval "cosine similarity" --mode hybrid --top-k 3

# Reproduce real all-MiniLM-L6-v2 evaluation experiments
python evaluation/run_eval.py
```

## How the Test Suite Works (`tests/`)

MiniRAG runs **77 offline automated tests** (`python -m pytest`) in ~5 seconds with **zero API keys or network calls**. It uses real PyMuPDF, real SQLite, and FastAPI `TestClient` paired with a `DeterministicHashEmbedder` and scripted LLM doubles so code behavior is verified deterministically before hitting live Gemini/Groq APIs.

| Test File | What It Verifies |
| --- | --- |
| `test_document_processor.py` | Config defaults, filename sanitization, `%PDF-` signature check, TXT/PDF page preservation, blank & scanned-PDF detection |
| `test_chunker.py` | Text cleaning, repeated header/footer stripping, chunk size/overlap, cross-page metadata, deduplication, token-limit warning |
| `test_embeddings_similarity.py` | Vector normalization, zero/NaN guards, `.npy` roundtrip, manual NumPy cosine similarity, Top-K ordering & thresholds |
| `test_storage_retriever.py` | SQLite WAL persistence, cascade delete, model-mismatch guard, Okapi BM25, RRF fusion, dense/BM25/hybrid filtering |
| `test_llm_citations.py` | `[C#]` prompt tagging, fabricated citation rejection, refusal short-circuiting (0 LLM calls), `GroqProvider` secret safety |
| `test_api.py` | Upload/list/chunks/chat/delete flow, health secret-safety, HTTP `409`/`413`/`415`/`422` error codes |
| `test_eval_lab.py` | Eval SQLite CRUD, Stage 1 drafts, Stage 2 cross-page provenance, Stage 3 E2E, failure-bucket classification, export |
| `test_evaluation_metrics.py` | Precision@K, Recall@K, MRR, P50/P95 percentiles, citation accuracy, keyword overlap |
| `test_production_hardening.py` | Groq retries & `401` fail-fast, Gemini embeddings, hashed workspace tokens, cross-workspace isolation, `5`-doc quota, legacy DB migration, MIME & page-count guards, prompt-injection delimiters, rate limits (`429`), 8-thread concurrency |

## How Evaluation Works

MiniRAG evaluates retrieval and answer quality in two ways:

1. **CLI Benchmark (`evaluation/run_eval.py`)** — Compares chunk sizes (`80w`, `160w`, `500w`) and retrieval modes (`dense`, `bm25`, `hybrid`) against a labeled dataset (`evaluation/dataset.json`), saving raw results as JSON & CSV.
   - **Metrics measured:** `Precision@K` (fraction of retrieved chunks from relevant docs), `Recall@K` (fraction of relevant docs found), `MRR` (rank of first relevant hit), `Refusal accuracy` (unanswerable questions correctly rejected), `Citation validity` (`[C#]` tags matching retrieved chunks — *not* proof of factual entailment), plus separated `embedding_ms`, `retrieval_ms` (`P50`/`P95`), and `generation_ms`.
2. **In-App Evaluation Lab (`#eval`)** — Lets you test your own uploaded documents inside an isolated in-memory SQLite store (never mutating your live Workspace):
   - **Stage 1 (Questions):** Add verified questions (with expected doc, page, key phrase) or draft questions with AI for human review (saved as `draft` until approved).
   - **Stage 2 (Retrieval Comparison):** Compare presets side by side with 0 LLM calls and inspect rule-based failure buckets (`BELOW_THRESHOLD`, `WRONG_DOCUMENT`, `RIGHT_DOC_WRONG_PAGE`, `MISSING_EVIDENCE`, `FALSE_ANSWER_ON_UNANSWERABLE`, `INVALID_CITATION`).
   - **Stage 3 (End-to-End Check):** Run your active Groq LLM on one chosen configuration to measure citation validity, refusal precision/recall, lexical fact coverage, and generation latency, then export CSV or JSON.

### Evaluation Tracks

MiniRAG separates fast engineering sanity checks from real-world benchmarking:

1. **Track 1 — Synthetic Development Benchmark (`evaluation/dataset.json`)** *(current baseline)*
   - 2 small controlled `.txt` documents, 12 questions (9 answerable, 3 unanswerable).
   - Fast regression baseline for debugging chunking, ranking, and thresholds.
2. **Track 2 — Real-World Benchmark (`evaluation/real_world/`)** *(scaffold ready)*
   - Add 5–10 genuine technical PDFs and 50–100 manually verified questions (with expected doc, page, difficulty, and unanswerables).
   - See [evaluation/real_world/README.md](evaluation/real_world/README.md).

### Track 1 Baseline Results (`all-MiniLM-L6-v2`, 384-d, CPU)

Real measured numbers saved in [evaluation/results/eval_20261226_205144.csv](evaluation/results/eval_20261226_205144.csv) on the **synthetic 12-question development benchmark**. Treat these as a controlled baseline, not real-world performance guarantees.

| Experiment | Chunks | P@3 | R@3 | MRR | Refusal | Ret P95 | Embed P50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_w160_o32` | 5 | 0.5556 | 1.0000 | 1.0000 | 0.6667 (2/3) | 0.304 ms | 7.89 ms |
| `bm25_w160_o32` | 5 | 0.5926 | 1.0000 | 1.0000 | 0.3333 (1/3) | 0.753 ms | 0.00 ms |
| `hybrid_w160_o32` | 5 | 0.6296 | 1.0000 | 1.0000 | 0.3333 (1/3) | 0.928 ms | 9.30 ms |
| `dense_w500_o100` | 2 | 0.2222 | 0.6667 | 0.6667 | 0.6667 (2/3) | 0.324 ms | 11.13 ms |
| `hybrid_w80_o16` | 10 | 0.8148 | 1.0000 | 1.0000 | 0.3333 (1/3) | 0.945 ms | 8.05 ms |

- **256-token truncation discovery:** `dense_w500_o100` dropped P@3 (`0.5556 → 0.2222`) and R@3 / MRR (`1.0000 → 0.6667`) because `all-MiniLM-L6-v2` silently truncates past 256 WordPiece tokens.
- **Latency scope:** `Ret P95` measures NumPy search over cached vectors only — excluding query embedding (`7.89 ms` P50) and local CPU LLM generation (`~16.2 s` warm / `~33.1 s` cold with `phi4-mini`).

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/workspaces` | Create an isolated anonymous workspace (`X-Workspace-Token`, SHA-256 hashed in SQLite) |
| `GET/DELETE` | `/api/workspaces/me` | Check workspace quota usage or cascade-delete workspace & files |
| `POST` | `/api/documents/upload` | Upload PDF/TXT (20 MB cap, `%PDF-` & MIME check, max 5 docs/workspace, duplicate → `409`, scanned → `422`) |
| `GET` | `/api/documents` | List indexed documents in caller's workspace |
| `GET` | `/api/documents/{document_id}` | Single document status & metadata |
| `GET` | `/api/documents/{document_id}/chunks` | Inspect chunks & page ranges |
| `GET` | `/api/documents/{document_id}/file` | Stream original uploaded PDF/TXT for cited page viewing |
| `DELETE` | `/api/documents/{document_id}` | Cascade-delete document, chunks, vectors & stored file |
| `POST` | `/api/chat` | Single-turn grounded QA (`query`, `top_k`, `similarity_threshold`, `document_ids`, `retrieval_mode`) |
| `GET/POST` | `/api/eval/questions` | List or create verified/draft eval questions |
| `POST` | `/api/eval/questions/generate` | Stage 1: draft questions from real chunks (`status="draft"`) |
| `PATCH/DELETE` | `/api/eval/questions/{question_id}` | Edit, approve, or delete eval questions |
| `POST` | `/api/eval/runs/retrieval` | Stage 2: isolated side-by-side retrieval config comparison |
| `POST` | `/api/eval/runs/end-to-end` | Stage 3: isolated single-config LLM answer eval |
| `GET/DELETE` | `/api/eval/runs/{run_id}` | Inspect or delete saved eval runs |
| `GET` | `/api/eval/runs/{run_id}/export` | Download run report as `?format=json` or `?format=csv` |
| `GET` | `/api/health` | Service status, active embedding & LLM models, index counts (no secrets) |
| `GET` | `/api/ready` | Readiness check verifying SQLite and upload storage access |

## Deployment (Vercel + Render, \$0/month)

- **Frontend (Vercel Free):** Root directory `frontend`, build command `npm run build`, output directory `dist`, env var `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`.
- **Backend (Render Free, 512 MB RAM):** Uses [render.yaml](render.yaml) with [requirements-deploy.txt](requirements-deploy.txt) (~68 MB idle, zero PyTorch), Gemini embeddings (`gemini-embedding-001`, 768-d, `GEMINI_API_KEY`), and Groq LLM (`qwen/qwen3.8-27b`, `GROQ_API_KEY`).
  - Keep both API keys solely in Render environment variables.
  - **Storage trade-off:** Render Free uses ephemeral `/tmp` (resets on sleep/redeploy). Upgrade to `plan: starter` with a 1 GB disk at `/var/data` whenever you want permanent persistence.
