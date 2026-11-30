import hashlib
import math
import re
import httpx

from app.config import settings


def _local_hash_embedding(text: str, dim: int) -> list[float]:
    """Deterministic local embedding using hashed n-grams + L2 normalization."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        return vec

    for i, tok in enumerate(tokens):
        h = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] % 2 == 0) else -1.0
        vec[idx] += sign * 1.0

        if i + 1 < len(tokens):
            bigram = f"{tok}_{tokens[i + 1]}"
            hb = hashlib.sha256(bigram.encode("utf-8")).digest()
            b_idx = int.from_bytes(hb[:4], "little") % dim
            b_sign = 1.0 if (hb[4] % 2 == 0) else -1.0
            vec[b_idx] += b_sign * 0.6

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [round(x / norm, 6) for x in vec]
    return vec


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Computes embeddings for a list of strings via configured provider with fallback."""
    if not texts:
        return []

    provider = settings.embedding_provider
    if provider == "ollama":
        try:
            vectors: list[list[float]] = []
            with httpx.Client(base_url=settings.ollama_base_url, timeout=20.0) as client:
                for t in texts:
                    resp = client.post("/api/embeddings", json={"model": settings.embedding_model, "prompt": t})
                    resp.raise_for_status()
                    vectors.append(resp.json()["embedding"])
            return vectors
        except Exception:
            return [_local_hash_embedding(t, settings.embedding_dim) for t in texts]

    if provider == "openai" and settings.openai_api_key:
        try:
            with httpx.Client(base_url=settings.openai_base_url, timeout=20.0) as client:
                resp = client.post(
                    "/embeddings",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={"model": settings.embedding_model, "input": texts},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                return [item["embedding"] for item in data]
        except Exception:
            return [_local_hash_embedding(t, settings.embedding_dim) for t in texts]

    if provider == "gemini" and settings.gemini_api_key:
        try:
            vectors = []
            with httpx.Client(timeout=20.0) as client:
                for t in texts:
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"text-embedding-004:embedContent?key={settings.gemini_api_key}"
                    )
                    resp = client.post(url, json={"content": {"parts": [{"text": t}]}})
                    resp.raise_for_status()
                    vectors.append(resp.json()["embedding"]["values"])
            return vectors
        except Exception:
            return [_local_hash_embedding(t, settings.embedding_dim) for t in texts]

    return [_local_hash_embedding(t, settings.embedding_dim) for t in texts]


def embed_query(query: str) -> list[float]:
    vecs = embed_texts([query])
    return vecs[0] if vecs else _local_hash_embedding(query, settings.embedding_dim)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))
