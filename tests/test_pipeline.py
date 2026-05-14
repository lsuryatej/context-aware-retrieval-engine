"""Tests for src/pipeline.py (RetrievalPipeline)."""
from __future__ import annotations

import pytest

from src.chunking.text_chunker import TextChunker
from src.embeddings.local import SentenceTransformerProvider
from src.models import Chunk, Document, SearchResult
from src.pipeline import RetrievalPipeline
from src.vectorstore.faiss_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def provider() -> SentenceTransformerProvider:
    return SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")


@pytest.fixture
def empty_pipeline(provider: SentenceTransformerProvider) -> RetrievalPipeline:
    store = FAISSVectorStore(dimension=provider.dimension)
    return RetrievalPipeline(embedding_provider=provider, vector_store=store)


@pytest.fixture(scope="module")
def sample_docs() -> list[Document]:
    return [
        Document(
            doc_id="doc_consensus",
            text=(
                "Consensus algorithms enable distributed systems to agree on a single value "
                "even when some nodes fail. Raft simplifies this by electing a leader that "
                "manages log replication across followers."
            ),
            metadata={"topic": "consensus"},
        ),
        Document(
            doc_id="doc_caching",
            text=(
                "Caching stores frequently accessed data in fast storage layers to reduce "
                "database load and improve response times. Cache invalidation remains one "
                "of the hardest problems in computer science."
            ),
            metadata={"topic": "caching"},
        ),
        Document(
            doc_id="doc_fault_tolerance",
            text=(
                "Fault tolerance ensures a system continues operating when components fail. "
                "Circuit breakers prevent cascading failures by stopping requests to unhealthy "
                "services after a threshold of errors is reached."
            ),
            metadata={"topic": "reliability"},
        ),
    ]


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------

class TestIngest:
    def test_ingest_returns_chunks(
        self, empty_pipeline: RetrievalPipeline, sample_docs: list[Document]
    ):
        result = empty_pipeline.ingest(sample_docs)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_ingest_returns_chunk_instances(
        self, empty_pipeline: RetrievalPipeline, sample_docs: list[Document]
    ):
        chunks = empty_pipeline.ingest(sample_docs)
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_ingest_populates_chunks_property(
        self, empty_pipeline: RetrievalPipeline, sample_docs: list[Document]
    ):
        empty_pipeline.ingest(sample_docs)
        assert len(empty_pipeline.chunks) > 0

    def test_chunks_property_matches_ingest_return(
        self, empty_pipeline: RetrievalPipeline, sample_docs: list[Document]
    ):
        ingested = empty_pipeline.ingest(sample_docs)
        assert len(empty_pipeline.chunks) == len(ingested)

    def test_ingest_empty_list_returns_empty(self, empty_pipeline: RetrievalPipeline):
        result = empty_pipeline.ingest([])
        assert result == []

    def test_ingest_empty_doc_produces_no_chunks(self, empty_pipeline: RetrievalPipeline):
        doc = Document(doc_id="empty", text="", metadata={})
        result = empty_pipeline.ingest([doc])
        assert result == []

    def test_ingest_multiple_times_accumulates_chunks(
        self, provider: SentenceTransformerProvider, sample_docs: list[Document]
    ):
        store = FAISSVectorStore(dimension=provider.dimension)
        pipeline = RetrievalPipeline(embedding_provider=provider, vector_store=store)

        chunks_first = pipeline.ingest([sample_docs[0]])
        chunks_second = pipeline.ingest([sample_docs[1]])

        total = len(pipeline.chunks)
        assert total == len(chunks_first) + len(chunks_second)

    def test_ingest_chunks_have_correct_doc_ids(
        self, empty_pipeline: RetrievalPipeline, sample_docs: list[Document]
    ):
        chunks = empty_pipeline.ingest(sample_docs)
        doc_ids_in_chunks = {c.doc_id for c in chunks}
        expected_doc_ids = {d.doc_id for d in sample_docs}
        assert doc_ids_in_chunks == expected_doc_ids


# ---------------------------------------------------------------------------
# chunks property
# ---------------------------------------------------------------------------

class TestChunksProperty:
    def test_chunks_property_empty_before_ingest(self, empty_pipeline: RetrievalPipeline):
        assert empty_pipeline.chunks == []

    def test_chunks_property_returns_list(self, empty_pipeline: RetrievalPipeline):
        assert isinstance(empty_pipeline.chunks, list)

    def test_chunks_property_returns_copy(
        self, empty_pipeline: RetrievalPipeline, sample_docs: list[Document]
    ):
        """Mutating the returned list should not affect the pipeline's internal state."""
        empty_pipeline.ingest(sample_docs)
        chunks_copy = empty_pipeline.chunks
        original_len = len(chunks_copy)
        chunks_copy.clear()
        assert len(empty_pipeline.chunks) == original_len


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

class TestSearch:
    @pytest.fixture
    def ingested_pipeline(
        self, provider: SentenceTransformerProvider, sample_docs: list[Document]
    ) -> RetrievalPipeline:
        store = FAISSVectorStore(dimension=provider.dimension)
        pipeline = RetrievalPipeline(embedding_provider=provider, vector_store=store)
        pipeline.ingest(sample_docs)
        return pipeline

    def test_search_returns_list(self, ingested_pipeline: RetrievalPipeline):
        results = ingested_pipeline.search("consensus algorithm")
        assert isinstance(results, list)

    def test_search_returns_search_result_instances(self, ingested_pipeline: RetrievalPipeline):
        results = ingested_pipeline.search("consensus algorithm", top_k=2)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_respects_top_k(self, ingested_pipeline: RetrievalPipeline):
        for k in [1, 2, 3]:
            results = ingested_pipeline.search("caching", top_k=k)
            assert len(results) == k

    def test_search_results_have_scores(self, ingested_pipeline: RetrievalPipeline):
        results = ingested_pipeline.search("fault tolerance", top_k=2)
        for r in results:
            assert isinstance(r.score, float)

    def test_search_results_have_ascending_ranks(self, ingested_pipeline: RetrievalPipeline):
        results = ingested_pipeline.search("leader election", top_k=3)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_search_scores_descending(self, ingested_pipeline: RetrievalPipeline):
        results = ingested_pipeline.search("node failure recovery", top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_on_empty_store_returns_empty(self, empty_pipeline: RetrievalPipeline):
        results = empty_pipeline.search("anything", top_k=3)
        assert results == []


# ---------------------------------------------------------------------------
# Custom chunker
# ---------------------------------------------------------------------------

class TestCustomChunker:
    def test_pipeline_uses_provided_chunker(
        self, provider: SentenceTransformerProvider, sample_docs: list[Document]
    ):
        store = FAISSVectorStore(dimension=provider.dimension)
        chunker = TextChunker(chunk_size=150, overlap=15)
        pipeline = RetrievalPipeline(
            embedding_provider=provider, vector_store=store, chunker=chunker
        )
        chunks = pipeline.ingest(sample_docs)
        assert len(chunks) > 0

    def test_pipeline_uses_default_chunker_when_none(
        self, provider: SentenceTransformerProvider
    ):
        store = FAISSVectorStore(dimension=provider.dimension)
        pipeline = RetrievalPipeline(embedding_provider=provider, vector_store=store)
        doc = Document(
            doc_id="simple",
            text="Short but valid document text for testing the default chunker.",
            metadata={},
        )
        chunks = pipeline.ingest([doc])
        assert len(chunks) >= 1


# ---------------------------------------------------------------------------
# End-to-end: ingest then search
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_relevant_query_retrieves_related_chunk(
        self, provider: SentenceTransformerProvider
    ):
        store = FAISSVectorStore(dimension=provider.dimension)
        pipeline = RetrievalPipeline(embedding_provider=provider, vector_store=store)

        docs = [
            Document(
                doc_id="doc_consensus",
                text=(
                    "Consensus algorithms enable distributed systems to agree on a single "
                    "value even when some nodes fail. Raft and Paxos are common protocols."
                ),
                metadata={"topic": "consensus"},
            ),
            Document(
                doc_id="doc_caching",
                text=(
                    "Caching stores frequently accessed data in fast storage to reduce "
                    "database load. Redis and Memcached are popular caching solutions."
                ),
                metadata={"topic": "caching"},
            ),
        ]
        pipeline.ingest(docs)

        results = pipeline.search("Raft leader election consensus", top_k=1)
        assert len(results) == 1
        # The top result should be from the consensus document
        assert results[0].chunk.doc_id == "doc_consensus"

    def test_full_cycle_pipeline(self, provider: SentenceTransformerProvider):
        """Smoke test: ingest several docs and verify search returns non-empty results."""
        from data.corpus import DOCUMENTS

        store = FAISSVectorStore(dimension=provider.dimension)
        pipeline = RetrievalPipeline(embedding_provider=provider, vector_store=store)
        pipeline.ingest(DOCUMENTS)

        assert len(pipeline.chunks) > 0

        results = pipeline.search("how do distributed systems handle failures", top_k=3)
        assert len(results) == 3
        assert all(r.score > 0 for r in results)
