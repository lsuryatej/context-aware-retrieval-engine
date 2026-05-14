from __future__ import annotations

from src.embeddings.base import EmbeddingProvider
from src.models import QueryResult
from src.query_expansion.base import QueryExpander
from src.vectorstore.base import VectorStore


class EnhancedRetriever:

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        query_expander: QueryExpander,
    ) -> None:
        self._embedder = embedding_provider
        self._store = vector_store
        self._expander = query_expander

    @property
    def strategy_name(self) -> str:
        return "ai_enhanced_retrieval"

    def retrieve(self, query: str, top_k: int = 3) -> QueryResult:
        expanded = self._expander.expand(query)
        query_embedding = self._embedder.embed_query(expanded)
        results = self._store.search(query_embedding, top_k=top_k)
        return QueryResult(
            query=query,
            expanded_query=expanded,
            strategy=self.strategy_name,
            results=results,
        )
