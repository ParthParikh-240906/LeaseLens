"""RAG pipeline: embedding (Cloudflare Workers AI), hybrid retrieval, reranking, and LLM generation via Groq."""
import hashlib
import os
import time
from typing import Dict, Iterator, List, Optional, Tuple

import httpx
import numpy as np
from groq import Groq
from rank_bm25 import BM25Okapi

from document_parser import chunk_text

# Model configuration (configurable via env vars; read lazily so .env is loaded first)
EMBEDDING_DIM = 768
MAX_CONTEXT_CHUNKS = 6
RERANK_CANDIDATES = 15  # retrieve this many, rerank down to MAX_CONTEXT_CHUNKS
MMR_LAMBDA = 0.7  # balance between relevance and diversity
RRF_K = 60  # reciprocal rank fusion constant

# Cloudflare Workers AI endpoint
CF_AI_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"

# Lazy-loaded singletons
_groq_client: Optional[Groq] = None

# Embedding cache: text hash -> normalized embedding vector
_embedding_cache: Dict[str, np.ndarray] = {}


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


def _get_cloudflare_credentials() -> Tuple[str, str]:
    """Return (account_id, api_token) from environment, raising if missing."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        raise RuntimeError(
            "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN environment variables "
            "must be set. Get them from your Cloudflare dashboard (Workers AI)."
        )
    return account_id, api_token


def _post_with_retry(url: str, payload: dict, headers: dict, max_retries: int = 3) -> dict:
    """POST JSON with exponential backoff retry for transient errors (429/5xx)."""
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt  # 1s, 2s, 4s
            time.sleep(wait)
    raise RuntimeError("Unreachable: retry loop exhausted")


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of texts via Cloudflare Workers AI with caching.

    Returns a normalized (n, EMBEDDING_DIM) float32 array.
    """
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    # Check cache for each text
    hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    cached: List[Optional[np.ndarray]] = [_embedding_cache.get(h) for h in hashes]
    missing_indices = [i for i, v in enumerate(cached) if v is None]

    if missing_indices:
        model = os.environ.get("EMBEDDING_MODEL", "@cf/baai/bge-base-en-v1.5")
        missing_texts = [texts[i] for i in missing_indices]
        account_id, api_token = _get_cloudflare_credentials()
        url = CF_AI_URL.format(account_id=account_id, model=model)
        headers = {"Authorization": f"Bearer {api_token}"}
        payload = {"text": missing_texts}

        data = _post_with_retry(url, payload, headers)
        vectors = data["result"]["data"]
        arr = np.asarray(vectors, dtype=np.float32)

        # Normalize for cosine similarity via dot product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms

        for i, vec in zip(missing_indices, arr):
            cached[i] = vec
            _embedding_cache[hashes[i]] = vec

    return np.stack([cached[i] for i in range(len(texts))])


def rerank(query: str, texts: List[str], top_k: int) -> List[str]:
    """Rerank candidate texts using Cloudflare's free BGE reranker."""
    if not texts:
        return []
    if len(texts) <= top_k:
        return texts

    reranker_model = os.environ.get("RERANKER_MODEL", "@cf/baai/bge-reranker-base")
    account_id, api_token = _get_cloudflare_credentials()
    url = CF_AI_URL.format(account_id=account_id, model=reranker_model)
    headers = {"Authorization": f"Bearer {api_token}"}
    payload = {"query": query, "texts": texts}

    data = _post_with_retry(url, payload, headers)
    scores = data["result"]["scores"]
    order = np.argsort(scores)[::-1][:top_k]
    return [texts[i] for i in order]


def mmr_select(
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    top_k: int,
    lambda_: float = MMR_LAMBDA,
) -> List[int]:
    """Select diverse, relevant indices using Maximal Marginal Relevance."""
    n = len(embeddings)
    if n == 0:
        return []
    if n <= top_k:
        return list(range(n))

    sim_to_query = embeddings @ query_vec  # (n,)
    selected: List[int] = []
    remaining = set(range(n))

    for _ in range(top_k):
        best_score = -float("inf")
        best_idx = -1
        for i in remaining:
            sim_to_selected = max(
                (float(embeddings[i] @ embeddings[j]) for j in selected), default=0.0
            )
            score = lambda_ * sim_to_query[i] - (1 - lambda_) * sim_to_selected
            if score > best_score:
                best_score = score
                best_idx = i
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


class LeaseIndex:
    """In-memory hybrid vector + keyword index for a single lease document."""

    def __init__(self, text: str):
        self.text = text
        self.chunks: List[str] = chunk_text(text)
        self.embeddings: np.ndarray = embed_texts(self.chunks)
        # BM25 keyword index for hybrid retrieval
        tokenized = [self._tokenize(c) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple lowercase tokenizer for BM25."""
        return [t for t in text.lower().split() if t.isalnum()]

    def retrieve(self, query: str, top_k: int = MAX_CONTEXT_CHUNKS) -> List[str]:
        """Hybrid retrieval: fuse BM25 keyword scores and vector cosine similarity via RRF."""
        if not self.chunks:
            return []

        query_vec = embed_texts([query])[0]
        vector_scores = self.embeddings @ query_vec  # cosine sim since normalized

        # BM25 scores (if available)
        bm25_scores = None
        if self.bm25 is not None:
            bm25_scores = np.asarray(
                self.bm25.get_scores(self._tokenize(query)), dtype=np.float64
            )

        # Reciprocal Rank Fusion
        n = len(self.chunks)
        fused = np.zeros(n, dtype=np.float64)
        for rank, idx in enumerate(np.argsort(vector_scores)[::-1]):
            fused[idx] += 1.0 / (RRF_K + rank + 1)
        if bm25_scores is not None:
            for rank, idx in enumerate(np.argsort(bm25_scores)[::-1]):
                fused[idx] += 1.0 / (RRF_K + rank + 1)

        # Take top candidates for reranking
        candidate_indices = np.argsort(fused)[::-1][:RERANK_CANDIDATES]
        candidates = [self.chunks[i] for i in candidate_indices]

        # Rerank with Cloudflare BGE reranker
        try:
            reranked = rerank(query, candidates, top_k)
            if reranked:
                return reranked
        except Exception:
            pass  # fall back to MMR below

        # Fallback: MMR on vector scores for diversity
        selected = mmr_select(self.embeddings, query_vec, top_k)
        return [self.chunks[i] for i in selected]


def generate_key_points(index: LeaseIndex) -> str:
    """Generate a structured summary of key points from the lease."""
    n = len(index.chunks)
    if n == 0:
        return "No text found in the document."
    sample_size = min(MAX_CONTEXT_CHUNKS, n)
    step = max(1, n // sample_size)
    sampled = [index.chunks[i] for i in range(0, n, step)][:sample_size]
    context = "\n\n---\n\n".join(sampled)

    system_prompt = (
        "You are a legal document analyst specializing in lease agreements. "
        "Given excerpts from a lease document, produce a clear, well-organized "
        "list of the most important key points. Cover: parties involved, lease "
        "term and dates, rent and payment terms, security deposit, maintenance "
        "responsibilities, termination/notice clauses, renewal options, and any "
        "unusual or high-risk clauses. Use bullet points with bold section "
        "headers. Be concise and factual. If a section is not present in the "
        "excerpts, note it as 'Not specified in the document'."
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


def _get_llm_model() -> str:
    """Return the configured LLM model, defaulting to openai/gpt-oss-120b."""
    return os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")


def _call_llm(system_prompt: str, user_content: str) -> str:
    """Call the Groq LLM with the given prompts."""
    client = get_groq_client()
    response = client.chat.completions.create(
        model=_get_llm_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
        max_tokens=2048,
    )
    return response.choices[0].message.content.strip()


def stream_llm(system_prompt: str, user_content: str) -> Iterator[str]:
    """Stream the Groq LLM response token-by-token."""
    client = get_groq_client()
    stream = client.chat.completions.create(
        model=_get_llm_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
        max_tokens=2048,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def stream_key_points(index: LeaseIndex) -> Iterator[str]:
    """Stream key points generation."""
    n = len(index.chunks)
    if n == 0:
        yield "No text found in the document."
        return
    sample_size = min(MAX_CONTEXT_CHUNKS, n)
    step = max(1, n // sample_size)
    sampled = [index.chunks[i] for i in range(0, n, step)][:sample_size]
    context = "\n\n---\n\n".join(sampled)

    system_prompt = (
        "You are a legal document analyst specializing in lease agreements. "
        "Given excerpts from a lease document, produce a clear, well-organized "
        "list of the most important key points. Cover: parties involved, lease "
        "term and dates, rent and payment terms, security deposit, maintenance "
        "responsibilities, termination/notice clauses, renewal options, and any "
        "unusual or high-risk clauses. Use bullet points with bold section "
        "headers. Be concise and factual. If a section is not present in the "
        "excerpts, note it as 'Not specified in the document'."
    )
    yield from stream_llm(system_prompt, context)


def stream_answer(index: LeaseIndex, question: str) -> Iterator[str]:
    """Stream an answer to a question about the lease."""
    relevant = index.retrieve(question)
    if not relevant:
        yield "No relevant content found in the document to answer this question."
        return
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
    yield from stream_llm(system_prompt, user_prompt)