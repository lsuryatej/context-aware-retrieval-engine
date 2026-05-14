from __future__ import annotations

import faiss
import numpy as np

from src.models import Chunk, SearchResult


class FAISSVectorStore:

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return self._index.ntotal

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Number of chunks ({len(chunks)}) must match "
                f"number of embeddings ({embeddings.shape[0]})"
            )
        normalized = self._normalize(embeddings)
        self._index.add(normalized)
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        if self.size == 0:
            return []

        query = self._normalize(query_embedding.reshape(1, -1))
        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)

        results: list[SearchResult] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:
                continue
            results.append(
                SearchResult(
                    chunk=self._chunks[idx],
                    score=float(score),
                    rank=rank + 1,
                )
            )
        return results

    def clear(self) -> None:
        self._index.reset()
        self._chunks.clear()

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = vectors.astype(np.float32)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms
