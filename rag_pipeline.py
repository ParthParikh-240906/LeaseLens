"""RAG pipeline: embedding (Cloudflare Workers AI), retrieval, and LLM generation via Groq."""
import os
from typing import List

import httpx
import numpy as np
from groq import Groq

from document_parser import chunk_text

# Model configuration
EMBEDDING_MODEL = "@cf/baai/bge-base-en-v1.5"
EMBEDDING_DIM = 768
LLM_MODEL = "llama-3.3-70b-versatile"
MAX_CONTEXT_CHUNKS = 6

# Cloudflare Workers AI endpoint
CF_EMBED_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"

# Lazy-loaded singletons
_groq_client: Groq | None = None


def get_groq_client() -> Groq:
    """Return a lazily-initialized Groq client."""
    global _groq_client
    if _groq_client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY environment variable is not set. "
                "Set it before starting the server, e.g. "
                "export GROQ_API_KEY=your_key_here"
            )
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def _get_cloudflare_credentials() -> tuple[str, str]:
    """Return (account_id, api_token) from environment, raising if missing."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        raise RuntimeError(
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN environment variables "
            "must be set. Get them from your Cloudflare dashboard (Workers AI)."
        )
    return account_id, api_token


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of texts via Cloudflare Workers AI.

    Returns a normalized (n, EMBEDDING_DIM) float32 array.
    """
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    account_id, api_token = _get_cloudflare_credentials()
    url = CF_EMBED_URL.format(account_id=account_id, model=EMBEDDING_MODEL)
    headers = {"Authorization": f"Bearer {api_token}"}
    payload = {"text": texts}

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    # Cloudflare returns {"result": {"data": [[...], [...]]}}
    vectors = data["result"]["data"]
    arr = np.asarray(vectors, dtype=np.float32)

    # Normalize for cosine similarity via dot product
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


class LeaseIndex:
    """In-memory vector index for a single lease document."""

    def __init__(self, text: str):
        self.text = text
        self.chunks: List[str] = chunk_text(text)
        self.embeddings: np.ndarray = embed_texts(self.chunks)

    def retrieve(self, query: str, top_k: int = MAX_CONTEXT_CHUNKS) -> List[str]:
        """Return the most relevant chunks for a query using cosine similarity."""
        if not self.chunks:
            return []
        query_vec = embed_texts([query])[0]
        scores = self.embeddings @ query_vec  # cosine sim since normalized
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[i] for i in top_indices]


def generate_key_points(index: LeaseIndex) -> str:
    """Generate a structured summary of key points from the lease."""
    # For key points, sample chunks across the whole document for coverage
    n = len(index.chunks)
    if n == 0:
        return "No text found in the document."
    sample_size = min(MAX_CONTEXT_CHUNKS, n)
    step = max(1, n // sample_size)
    sampled = [index.chunks[i] for i in range(0, n, step)][:sample_size]
    context = "\n\n---\n\n".join(sampled)

    system_prompt = (
        "You are a legal document analyst specializing in lease agreements. "
        "Extract the key points of the lease using the document's OWN headings "
        "and EXACT original wording wherever possible. Do NOT rephrase or "
        "paraphrase the lease's language.\n\n"
        "For each key point:\n"
        "- Use the original heading from the lease (e.g. 'RENT', 'TERM', "
        "'SECURITY DEPOSIT').\n"
        "- Quote the relevant text VERBATIM, word-for-word as it appears in "
        "the document. If a clause is long, quote only the most important "
        "sentence(s) — but keep the quoted wording 100% exact.\n"
        "- Only where the document has no heading, use a short descriptive "
        "label and still quote the original text word-for-word.\n"
        "- Cover: parties involved, lease term and dates, rent and payment "
        "terms, security deposit, maintenance responsibilities, "
        "termination/notice clauses, renewal options, and any unusual or "
        "high-risk clauses.\n\n"
        "If a section is not present in the excerpts, note it as "
        "'Not specified in the document'. Do not invent or reword content."
    )

    return _call_llm(system_prompt, context)


def answer_question(index: LeaseIndex, question: str) -> str:
    """Answer a question about the lease using retrieved context."""
    relevant = index.retrieve(question)
    if not relevant:
        return "No relevant content found in the document to answer this question."
    context = "\n\n---\n\n".join(relevant)

    system_prompt = (
        "You are a legal document analyst specializing in lease agreements. "
        "Answer the user's question based ONLY on the provided lease document "
        "excerpts. If the answer is not in the excerpts, say 'This is not "
        "specified in the document.' Do not invent information. Quote specific "
        "clauses or figures where relevant, and cite which part of the document "
        "the answer comes from."
    )

    user_prompt = f"Question: {question}\n\nDocument excerpts:\n{context}"
    return _call_llm(system_prompt, user_prompt)


def _call_llm(system_prompt: str, user_content: str) -> str:
    """Call the Groq LLM with the given prompts."""
    client = get_groq_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()