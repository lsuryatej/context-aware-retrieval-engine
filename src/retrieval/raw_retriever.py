from __future__ import annotations

from src.embeddings.base import EmbeddingProvider
from src.models import QueryResult
from src.vectorstore.base import VectorStore


class RawRetriever:

    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore) -> None:
        self._embedder = embedding_provider
        self._store = vector_store

    @property
    def strategy_name(self) -> str:
        return "raw_vector_search"

    def retrieve(self, query: str, top_k: int = 3) -> QueryResult:
        query_embedding = self._embedder.embed_query(query)
        results = self._store.search(query_embedding, top_k=top_k)
        return QueryResult(
            query=query,
            expanded_query=None,
            strategy=self.strategy_name,
            results=results,
        )
