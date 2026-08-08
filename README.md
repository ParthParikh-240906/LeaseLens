# LeaseLens

**Live demo:** https://leaselens-j2hz.onrender.com

LeaseLens is a **RAG (Retrieval-Augmented Generation) pipeline** for analyzing lease agreements. Upload a single lease (PDF or Word) and either:

- **📋 Key Points mode** — generate a structured summary of the document's most important clauses
- **❓ Ask Question mode** — ask a question about the lease and get an answer grounded in the document

## Architecture

```
LeaseLens/
├── main.py              # FastAPI server (upload endpoint + CORS)
├── document_parser.py   # PDF/DOCX parsing + text chunking
├── rag_pipeline.py      # Embeddings, retrieval, Groq LLM calls
├── requirements.txt
├── render.yaml          # Render blueprint for one-click deploy
└── frontend/
    └── index.html       # Single-file web UI
```

**Flow:**

1. User uploads a lease PDF/DOCX and picks a mode
2. Backend extracts text (`pypdf` / `python-docx`) and splits it into overlapping chunks
3. Chunks are embedded via **Cloudflare Workers AI** (`@cf/baai/bge-base-en-v1.5`)
4. - **Key Points:** chunks sampled across the whole document are sent to the LLM
   - **Question:** top-k most relevant chunks retrieved by cosine similarity are sent to the LLM
5. **Llama-3.3-70b-versatile** (Groq) generates the final key points or answer

## Models

| Role | Model | Provider | Cost |
|---|---|---|---|
| Generation | `llama-3.3-70b-versatile` | Groq | API (usage-based) |
| Embeddings | `@cf/baai/bge-base-en-v1.5` | Cloudflare Workers AI | Free tier (10k neurons/day) |

**Why llama-3.3-70b over llama-3.1-8b?** Lease documents are dense legal text. The 70B model produces significantly more accurate key points and grounded answers. Your usage pattern (one user, one document at a time) stays well within the 1k requests/day and 12k tokens/min limits.

**Why Cloudflare embeddings instead of local?** The local `all-MiniLM-L6-v2` model requires the full PyTorch runtime (~1-2GB RAM), which exceeds Render's free tier limit of 512MB. Cloudflare's Workers AI embeddings are free (10k neurons/day), run server-side, and keep the backend lightweight enough for Render free.

## Setup

### 1. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> No model downloads needed — embeddings are served by Cloudflare Workers AI.

### 2. Set your API keys in `.env`

Create a `.env` file in the project root (next to `README.md`) with your keys:

```bash
GROQ_API_KEY="gsk_..."
CLOUDFLARE_ACCOUNT_ID="your_account_id"
CLOUDFLARE_API_TOKEN="your_api_token"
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
4. Click **Analyze Lease**

## API

**`POST /upload`** — multipart form data:

| Field | Type | Notes |
|---|---|---|
| `file` | file | PDF, .docx, or .doc (required) |
| `mode` | string | `keypoints` or `question` |
| `question` | string | Required when mode = `question` |

**`GET /health`** — server health check.

## Deploy on Render

### One-click (Blueprint)

A `render.yaml` is included. On Render:

1. Push this repo to GitHub
2. In Render dashboard → **New** → **Blueprint**
3. Connect the GitHub repo — Render reads `render.yaml` automatically
4. Set the three env vars (`GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`) when prompted
5. Deploy

### Manual (Web Service)

If you prefer manual setup:

| Setting | Value |
|---|---|
| Root Directory | *(blank — repo root)* |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Env vars | `GROQ_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |

> **Important:** The Start Command must use `--host 0.0.0.0 --port $PORT` — Render needs the app listening on all interfaces, and provides the port via `$PORT`. A hardcoded port (e.g. `8000`) causes "No open ports detected".

The frontend's `API_URL` uses `window.location.origin`, so the UI works automatically on Render without any URL configuration.

> ⚠️ **Render free tier:** the service sleeps after ~15 min of inactivity and takes ~30-60s to wake on the next request.

## Notes & Limitations

- Documents are processed **one at a time**; the most recent upload is kept in memory
- Scanned/image-based PDFs won't extract text (no OCR) — you'll get a clear error message
- The index is rebuilt on every upload, so each re-upload takes a few seconds
- Answers are grounded in retrieved chunks; if the answer isn't in the document, the model will say so rather than inventing information
- Cloudflare free tier: 10,000 neurons/day (each embedding call uses ~1 neuron per 100 tokens). A typical lease (~10k tokens) uses ~100 neurons per upload — well within the daily limit
- No PyTorch/sentence-transformers dependency — the backend is lightweight and fits Render's 512MB free tier
