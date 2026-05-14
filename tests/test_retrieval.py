"""Tests for src/retrieval/raw_retriever.py and src/retrieval/enhanced_retriever.py."""
from __future__ import annotations

import pytest

from src.embeddings.local import SentenceTransformerProvider
from src.models import QueryResult, SearchResult
from src.query_expansion.local_expander import LocalQueryExpander
from src.retrieval.enhanced_retriever import EnhancedRetriever
from src.retrieval.raw_retriever import RawRetriever
from src.vectorstore.faiss_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def provider() -> SentenceTransformerProvider:
    return SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")


@pytest.fixture(scope="module")
def populated_store(provider: SentenceTransformerProvider) -> FAISSVectorStore:
    """A FAISS store pre-loaded with a handful of chunks from corpus texts."""
    from src.chunking.text_chunker import TextChunker
    from src.models import Document

    docs = [
        Document(
            doc_id="doc_consensus",
            text=(
                "Consensus algorithms enable distributed systems to agree on a single "
                "value even when some nodes fail. Raft simplifies leader election."
            ),
            metadata={"topic": "consensus"},
        ),
        Document(
            doc_id="doc_caching",
            text=(
                "Caching stores frequently accessed data in fast storage layers. "
                "Cache invalidation is one of the hardest problems in computer science."
            ),
            metadata={"topic": "caching"},
        ),
        Document(
            doc_id="doc_fault",
            text=(
                "Fault tolerance ensures a system continues operating when components fail. "
                "Circuit breakers prevent cascading failures."
            ),
            metadata={"topic": "reliability"},
        ),
    ]
    chunker = TextChunker(chunk_size=300, overlap=30)
    chunks = chunker.chunk_documents(docs)
    embeddings = provider.embed_texts([c.text for c in chunks])
    store = FAISSVectorStore(dimension=provider.dimension)
    store.add(chunks, embeddings)
    return store


@pytest.fixture(scope="module")
def raw_retriever(
    provider: SentenceTransformerProvider,
    populated_store: FAISSVectorStore,
) -> RawRetriever:
    return RawRetriever(embedding_provider=provider, vector_store=populated_store)


@pytest.fixture(scope="module")
def enhanced_retriever(
    provider: SentenceTransformerProvider,
    populated_store: FAISSVectorStore,
) -> EnhancedRetriever:
    expander = LocalQueryExpander()
    return EnhancedRetriever(
        embedding_provider=provider,
        vector_store=populated_store,
        query_expander=expander,
    )


# ---------------------------------------------------------------------------
# Strategy names
# ---------------------------------------------------------------------------

class TestStrategyNames:
    def test_raw_retriever_strategy_name(self, raw_retriever: RawRetriever):
        assert raw_retriever.strategy_name == "raw_vector_search"

    def test_enhanced_retriever_strategy_name(self, enhanced_retriever: EnhancedRetriever):
        assert enhanced_retriever.strategy_name == "ai_enhanced_retrieval"


# ---------------------------------------------------------------------------
# RawRetriever.retrieve
# ---------------------------------------------------------------------------

class TestRawRetriever:
    def test_returns_query_result(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("consensus algorithm")
        assert isinstance(result, QueryResult)

    def test_query_field_matches_input(self, raw_retriever: RawRetriever):
        query = "fault tolerance patterns"
        result = raw_retriever.retrieve(query)
        assert result.query == query

    def test_expanded_query_is_none(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("caching and eviction")
        assert result.expanded_query is None

    def test_strategy_is_raw_vector_search(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("leader election")
        assert result.strategy == "raw_vector_search"

    def test_results_is_list_of_search_results(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("distributed consensus")
        assert isinstance(result.results, list)
        assert all(isinstance(r, SearchResult) for r in result.results)

    def test_results_count_respects_top_k(self, raw_retriever: RawRetriever):
        for k in [1, 2, 3]:
            result = raw_retriever.retrieve("consensus", top_k=k)
            assert len(result.results) == k

    def test_result_ranks_start_at_one(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("caching", top_k=3)
        assert result.results[0].rank == 1

    def test_result_scores_are_in_descending_order(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("fault tolerance", top_k=3)
        scores = [r.score for r in result.results]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# EnhancedRetriever.retrieve
# ---------------------------------------------------------------------------

class TestEnhancedRetriever:
    def test_returns_query_result(self, enhanced_retriever: EnhancedRetriever):
        result = enhanced_retriever.retrieve("cache invalidation")
        assert isinstance(result, QueryResult)

    def test_query_field_matches_input(self, enhanced_retriever: EnhancedRetriever):
        query = "how does replication work"
        result = enhanced_retriever.retrieve(query)
        assert result.query == query

    def test_expanded_query_is_not_none(self, enhanced_retriever: EnhancedRetriever):
        # "cache" is in KEYWORD_MAP so expansion will add related terms
        result = enhanced_retriever.retrieve("cache invalidation strategy")
        assert result.expanded_query is not None

    def test_expanded_query_is_string(self, enhanced_retriever: EnhancedRetriever):
        result = enhanced_retriever.retrieve("cache eviction policy")
        assert isinstance(result.expanded_query, str)

    def test_expanded_query_contains_original_query(self, enhanced_retriever: EnhancedRetriever):
        query = "cache eviction"
        result = enhanced_retriever.retrieve(query)
        assert query in result.expanded_query

    def test_strategy_is_ai_enhanced_retrieval(self, enhanced_retriever: EnhancedRetriever):
        result = enhanced_retriever.retrieve("node failure")
        assert result.strategy == "ai_enhanced_retrieval"

    def test_results_is_list_of_search_results(self, enhanced_retriever: EnhancedRetriever):
        result = enhanced_retriever.retrieve("consensus leader election")
        assert isinstance(result.results, list)
        assert all(isinstance(r, SearchResult) for r in result.results)

    def test_results_count_respects_top_k(self, enhanced_retriever: EnhancedRetriever):
        for k in [1, 2, 3]:
            result = enhanced_retriever.retrieve("failure handling", top_k=k)
            assert len(result.results) == k

    def test_expanded_query_contains_related_terms_for_keyword(
        self, enhanced_retriever: EnhancedRetriever
    ):
        # "cache" maps to ["eviction", "TTL", "cache invalidation"]
        result = enhanced_retriever.retrieve("cache miss behaviour")
        assert "Related:" in result.expanded_query

    def test_query_without_keywords_has_unchanged_expanded_query(
        self, enhanced_retriever: EnhancedRetriever
    ):
        # "xyzzy" is not in KEYWORD_MAP; expanded_query should equal the original
        query = "xyzzy magic spell"
        result = enhanced_retriever.retrieve(query)
        assert result.expanded_query == query


# ---------------------------------------------------------------------------
# Comparison between strategies
# ---------------------------------------------------------------------------

class TestStrategyComparison:
    def test_both_strategies_return_results_for_same_query(
        self,
        raw_retriever: RawRetriever,
        enhanced_retriever: EnhancedRetriever,
    ):
        query = "consensus algorithms distributed"
        raw_result = raw_retriever.retrieve(query, top_k=3)
        enhanced_result = enhanced_retriever.retrieve(query, top_k=3)
        assert len(raw_result.results) == 3
        assert len(enhanced_result.results) == 3

    def test_raw_has_none_expanded_query_enhanced_has_string(
        self,
        raw_retriever: RawRetriever,
        enhanced_retriever: EnhancedRetriever,
    ):
        query = "cache eviction policy"
        raw_result = raw_retriever.retrieve(query)
        enhanced_result = enhanced_retriever.retrieve(query)
        assert raw_result.expanded_query is None
        assert isinstance(enhanced_result.expanded_query, str)
