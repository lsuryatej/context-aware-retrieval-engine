from __future__ import annotations

from typing import Protocol

import numpy as np

from src.models import Chunk, SearchResult


class VectorStore(Protocol):

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchResult]: ...

    def clear(self) -> None: ...

    @property
    def size(self) -> int: ...
