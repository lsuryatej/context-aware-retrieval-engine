from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Document:
    text: str
    doc_id: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    text: str
    chunk_id: str
    doc_id: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    embedding: np.ndarray


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    rank: int


@dataclass
class QueryResult:
    query: str
    expanded_query: str | None
    strategy: str
    results: list[SearchResult]


@dataclass
class BenchmarkComparison:
    query: str
    strategy_a: QueryResult
    strategy_b: QueryResult
    overlap_at_k: int
