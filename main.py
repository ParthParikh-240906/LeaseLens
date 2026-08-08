"""FastAPI backend for LeaseLens RAG pipeline."""
import json
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from document_parser import parse_document
from rag_pipeline import (
    LeaseIndex,
    answer_question,
    generate_key_points,
    stream_answer,
    stream_key_points,
)

# Load API keys from .env file in the project root
load_dotenv(Path(__file__).resolve().parent / ".env")

# Path to the frontend HTML file
FRONTEND_INDEX = Path(__file__).resolve().parent / "frontend" / "index.html"

app = FastAPI(title="LeaseLens", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory index for the currently loaded lease
_current_index: Optional[LeaseIndex] = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the LeaseLens web UI at the root URL."""
    return FileResponse(FRONTEND_INDEX)


async def _build_index(file: UploadFile) -> LeaseIndex:
    """Parse the uploaded file and build a LeaseIndex, raising HTTPException on failure."""
    content = await file.read()
    try:
        text = parse_document(file.filename or "", content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return LeaseIndex(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to build document index: {e}")


@app.post("/upload")
async def upload_lease(
    file: UploadFile = File(...),
    mode: str = Form("keypoints"),  # "keypoints" or "question"
    question: Optional[str] = Form(None),
) -> dict:
    """Upload a lease PDF/DOCX and process it in the selected mode.

    Mode "keypoints": generates key points from the document.
    Mode "question":  answers the provided question using RAG.
    """
    global _current_index

    if mode not in ("keypoints", "question"):
        raise HTTPException(status_code=400, detail="Mode must be 'keypoints' or 'question'.")
    if mode == "question" and not (question and question.strip()):
        raise HTTPException(status_code=400, detail="A question is required when mode is 'question'.")

    _current_index = await _build_index(file)

    try:
        if mode == "keypoints":
            result = generate_key_points(_current_index)
            response_type = "keypoints"
        else:
            result = answer_question(_current_index, question.strip())
            response_type = "answer"
    except RuntimeError as e:
        # e.g. missing GROQ_API_KEY
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    return {
        "type": response_type,
        "filename": file.filename,
        "result": result,
        "chunks": len(_current_index.chunks),
    }


@app.post("/upload/stream")
async def upload_lease_stream(
    file: UploadFile = File(...),
    mode: str = Form("keypoints"),  # "keypoints" or "question"
    question: Optional[str] = Form(None),
) -> StreamingResponse:
    """Upload a lease and stream the LLM response as Server-Sent Events (SSE).

    Each event is a JSON object: {"type": "token", "content": "..."}
    The final event is: {"type": "done", "chunks": N}
    """
    global _current_index

    if mode not in ("keypoints", "question"):
        raise HTTPException(status_code=400, detail="Mode must be 'keypoints' or 'question'.")
    if mode == "question" and not (question and question.strip()):
        raise HTTPException(status_code=400, detail="A question is required when mode is 'question'.")

    _current_index = await _build_index(file)

    def event_stream():
        try:
            if mode == "keypoints":
                gen = stream_key_points(_current_index)
            else:
                gen = stream_answer(_current_index, question.strip())

            for token in gen:
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            yield f"data: {json.dumps({'type': 'done', 'chunks': len(_current_index.chunks)})}\n\n"
        except RuntimeError as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'LLM call failed: {e}'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering
        },
    )