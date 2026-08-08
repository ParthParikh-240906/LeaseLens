# LeaseLens

**Live demo:** https://leaselens-j2hz.onrender.com

LeaseLens is a **RAG (Retrieval-Augmented Generation) pipeline** for analyzing lease agreements. Upload a single lease (PDF or Word) and either:

- **📋 Key Points mode** — generate a structured summary of the document's most important clauses
- **❓ Ask Question mode** — ask a question about the lease and get an answer grounded in the document

## Architecture

```
LeaseLens/
├── main.py              # FastAPI server (upload + SSE streaming endpoints)
├── document_parser.py   # PDF/DOCX parsing + clause-aware text chunking
├── rag_pipeline.py      # Embeddings, hybrid retrieval, reranking, Groq LLM calls
├── requirements.txt
├── render.yaml          # Render blueprint for one-click deploy
└── frontend/
    └── index.html       # Single-file web UI (streaming responses)
```

**Flow:**

1. User uploads a lease PDF/DOCX and picks a mode
2. Backend extracts text (`pypdf` / `python-docx`) and splits it into **clause-aware chunks** (respects "1. Rent", "Section 5", "ARTICLE III" boundaries)
3. Chunks are embedded via **Cloudflare Workers AI** (`@cf/baai/bge-base-en-v1.5`) with an in-memory cache
4. - **Key Points:** chunks sampled across the whole document are sent to the LLM
   - **Question:** **hybrid retrieval** (BM25 keyword + vector cosine similarity, fused with Reciprocal Rank Fusion) finds top candidates, which are **reranked** by Cloudflare's free BGE reranker, then diversified with **MMR**
5. **openai/gpt-oss-120b** (Groq) generates the final key points or answer, **streamed** to the UI via Server-Sent Events

## Models

| Role | Model | Provider | Cost |
|---|---|---|---|
| Generation | `openai/gpt-oss-120b` (configurable via `LLM_MODEL`) | Groq | API (usage-based) |
| Embeddings | `@cf/baai/bge-base-en-v1.5` | Cloudflare Workers AI | Free tier (10k neurons/day) |
| Reranking | `@cf/baai/bge-reranker-base` | Cloudflare Workers AI | Free tier |

**Why gpt-oss-120b?** It's a Mixture-of-Experts model (only ~5B active params) hosted free on Groq. It's fast and generally outperforms Llama-3.3-70B on reasoning and instruction-following — both matter for dense legal text. You can switch models anytime by setting the `LLM_MODEL` env var (e.g. `openai/gpt-oss-20b` or `llama-3.3-70b-versatile`). Note the model ID on Groq is namespaced (`openai/gpt-oss-120b`), so the full prefix is required.

**Why Cloudflare embeddings instead of local?** The local `all-MiniLM-L6-v2` model requires the full PyTorch runtime (~1-2GB RAM), which exceeds Render's free tier limit of 512MB. Cloudflare's Workers AI embeddings are free (10k neurons/day), run server-side, and keep the backend lightweight enough for Render free.

## Setup

### 1. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> No model downloads needed — embeddings and reranking are served by Cloudflare Workers AI.

### 2. Set your API keys in `.env`

Create a `.env` file in the project root (next to `README.md`) with your keys:

```bash
GROQ_API_KEY="gsk_..."
CLOUDFLARE_ACCOUNT_ID="your_account_id"
CLOUDFLARE_API_TOKEN="your_api_token"
# Optional: override the default LLM model
# LLM_MODEL="llama-3.3-70b-versatile"
```

- **Groq key** — from console.groq.com → API Keys
- **Cloudflare Account ID** — dash.cloudflare.com → right sidebar of your account overview
- **Cloudflare API Token** — My Profile → API Tokens → Create Token → use the **Workers AI** template (or custom: Account → Workers AI → Edit)

The backend auto-loads `.env` on startup, so no `export` commands are needed. The `.env` file is git-ignored so your keys stay private.

### 3. Start the server

```bash
uvicorn main:app --reload --port 8000
```

### 4. Open the app

Open **http://localhost:8000** in your browser — the LeaseLens UI is served directly by the backend.

Interactive API docs are available at `http://localhost:8000/docs`.

## Usage

1. Toggle **Key Points** or **Ask Question** using the switch
2. Drag & drop (or click to browse) a lease PDF or Word document
3. If in question mode, type your question
4. Click **Analyze Lease** — the response streams in live

## API

**`POST /upload`** — multipart form data (non-streaming):

| Field | Type | Notes |
|---|---|---|
| `file` | file | PDF, .docx, or .doc (required) |
| `mode` | string | `keypoints` or `question` |
| `question` | string | Required when mode = `question` |

**`POST /upload/stream`** — same inputs, but returns a **Server-Sent Events (SSE)** stream. Each event is JSON:

```json
{"type": "token", "content": "..."}
{"type": "done", "chunks": 42}
{"type": "error", "detail": "..."}
```

**`GET /health`** — server health check.

## Deploy on Render

### One-click (Blueprint)

A `render.yaml` is included. On Render:

1. Push this repo to GitHub
2. In Render dashboard → **New** → **Blueprint**
3. Connect the GitHub repo — Render reads `render.yaml` automatically
4. Set the env vars (`GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`) when prompted
5. Deploy

### Manual (Web Service)

| Setting | Value |
|---|---|
| Root Directory | *(blank — repo root)* |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Env vars | `GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |

> **Important:** The Start Command must use `--host 0.0.0.0 --port $PORT` — Render needs the app listening on all interfaces, and provides the port via `$PORT`. A hardcoded port (e.g. `8000`) causes "No open ports detected".

The frontend's `API_URL` uses `window.location.origin`, so the UI works automatically on Render without any URL configuration.

> ⚠️ **Render free tier:** the service sleeps after ~15 min of inactivity and takes ~30-60s to wake on the next request.

## RAG Pipeline Details

- **Hybrid retrieval** — BM25 keyword search (via `rank-bm25`) is fused with vector cosine similarity using **Reciprocal Rank Fusion (RRF)**. This catches exact clause terms ("security deposit", "termination") that pure vector search can miss.
- **Reranking** — the top 15 candidates are reranked by Cloudflare's free `@cf/baai/bge-reranker-base` model, keeping only the 6 most relevant.
- **MMR diversity** — Maximal Marginal Relevance prevents near-duplicate chunks from crowding out distinct clauses (used as a fallback if reranking is unavailable).
- **Clause-aware chunking** — chunks respect lease structure ("1. Rent", "Section 5", "ARTICLE III") so clauses are never split across chunks.
- **Embedding cache** — embeddings are cached by text hash, so re-uploading the same document is instant and saves Cloudflare neurons.
- **Retry with backoff** — transient API errors (429/5xx) are retried with exponential backoff.
- **Streaming** — LLM output streams to the UI via SSE for a much better UX than a spinner.

## Notes & Limitations

- Documents are processed **one at a time**; the most recent upload is kept in memory
- Scanned/image-based PDFs won't extract text (no OCR) — you'll get a clear error message
- The index is rebuilt on every upload, so each re-upload takes a few seconds (unless the same document was uploaded before — then the embedding cache makes it instant)
- Answers are grounded in retrieved chunks; if the answer isn't in the document, the model will say so rather than inventing information
- Cloudflare free tier: 10,000 neurons/day (each embedding call uses ~1 neuron per 100 tokens). A typical lease (~10k tokens) uses ~100 neurons per upload — well within the daily limit
- No PyTorch/sentence-transformers dependency — the backend is lightweight and fits Render's 512MB free tier
- **No database needed** — this is a single-user, single-document tool. The in-memory index plus embedding cache covers the use case with zero infrastructure. A database would only add value if you add multi-user or multi-document features later.