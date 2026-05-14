from __future__ import annotations

from typing import Protocol

from src.models import QueryResult


class RetrieverStrategy(Protocol):

    @property
    def strategy_name(self) -> str: ...

    def retrieve(self, query: str, top_k: int = 3) -> QueryResult: ...
