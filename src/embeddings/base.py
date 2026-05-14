from __future__ import annotations

from typing import Protocol

import numpy as np


class EmbeddingProvider(Protocol):

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...
