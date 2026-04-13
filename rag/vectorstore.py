from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embeddings import l2_normalize


@dataclass(frozen=True)
class SearchResult:
    idx: int
    score: float


class VectorStore:
    """
    Vector store local con cosine similarity.
    - Usa FAISS si está disponible.
    - Si no, usa búsqueda exacta con NumPy (compatibilidad total).
    """

    def __init__(self, dim: int):
        self.dim = int(dim)
        self._backend = None
        self._faiss = None
        self._vectors: np.ndarray | None = None

        try:
            import faiss  # type: ignore

            self._faiss = faiss
            self._backend = "faiss"
            self._index = faiss.IndexFlatIP(self.dim)
        except Exception:
            self._backend = "numpy"
            self._index = None

    @property
    def backend(self) -> str:
        return str(self._backend)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Vectors deben ser (n, {self.dim})")

        vectors = l2_normalize(vectors)

        if self._backend == "faiss":
            self._index.add(vectors)
            return

        if self._vectors is None or self._vectors.size == 0:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchResult]:
        k = max(1, int(k))
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dim:
            raise ValueError(f"Query debe tener dim {self.dim}")

        query = l2_normalize(query)

        if self._backend == "faiss":
            scores, indices = self._index.search(query, k)
            results: list[SearchResult] = []
            for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
                if idx == -1:
                    continue
                results.append(SearchResult(idx=int(idx), score=float(score)))
            return results

        if self._vectors is None or self._vectors.size == 0:
            return []

        sims = (query @ self._vectors.T).ravel()  # cosine similarity
        k_eff = min(k, int(sims.shape[0]))
        top_idx = np.argpartition(-sims, kth=k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [SearchResult(idx=int(i), score=float(sims[i])) for i in top_idx.tolist()]
