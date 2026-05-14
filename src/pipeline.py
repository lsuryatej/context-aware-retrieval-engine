from __future__ import annotations

from src.chunking.text_chunker import TextChunker
from src.embeddings.base import EmbeddingProvider
from src.models import Chunk, Document, SearchResult
from src.vectorstore.base import VectorStore


class RetrievalPipeline:

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        chunker: TextChunker | None = None,
    ) -> None:
        self._embedder = embedding_provider
        self._store = vector_store
        self._chunker = chunker or TextChunker()
        self._chunks: list[Chunk] = []

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def ingest(self, documents: list[Document]) -> list[Chunk]:
        chunks = self._chunker.chunk_documents(documents)
        if not chunks:
            return []

        texts = [c.text for c in chunks]
        embeddings = self._embedder.embed_texts(texts)
        self._store.add(chunks, embeddings)
        self._chunks.extend(chunks)
        return chunks

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        query_embedding = self._embedder.embed_query(query)
        return self._store.search(query_embedding, top_k=top_k)
