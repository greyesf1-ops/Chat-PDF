from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential


def _batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


@retry(wait=wait_exponential(min=1, max=20), stop=stop_after_attempt(5))
def _embed_batch(client, model: str, texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=model, input=texts)
    vectors = np.array([d.embedding for d in resp.data], dtype=np.float32)
    return vectors


def embed_texts(
    client,
    model: str,
    texts: list[str],
    batch_size: int = 64,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    batch_size = max(1, min(int(batch_size), 256))
    vectors: list[np.ndarray] = []
    for batch in _batched(texts, batch_size=batch_size):
        vectors.append(_embed_batch(client, model=model, texts=batch))
    return np.vstack(vectors)


def embed_query(client, model: str, text: str) -> np.ndarray:
    vectors = embed_texts(client, model=model, texts=[text], batch_size=1)
    return vectors[0]


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if vectors.size == 0:
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return vectors / norms


def l2_normalize_1d(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if math.isfinite(norm) and norm > eps:
        return vector / norm
    return vector

