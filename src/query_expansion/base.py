from __future__ import annotations

from typing import Protocol


class QueryExpander(Protocol):

    def expand(self, query: str) -> str: ...
