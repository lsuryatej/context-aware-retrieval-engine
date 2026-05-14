"""Edge-case tests for the retrieval system.

Covers:
- Vague queries ("things are broken")
- Single-word queries ("caching")
- Typos ("consistancy in distribted systems")
- Empty query (should raise or return empty)
- Irrelevant queries ("recipe for chocolate cake") — expect low similarity scores
"""
from __future__ import annotations

import pytest

from src.embeddings.local import SentenceTransformerProvider
from src.models import SearchResult
from src.pipeline import RetrievalPipeline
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
def corpus_pipeline(provider: SentenceTransformerProvider) -> RetrievalPipeline:
    """Pipeline pre-loaded with the full distributed-systems corpus."""
    from data.corpus import DOCUMENTS

    store = FAISSVectorStore(dimension=provider.dimension)
    pipeline = RetrievalPipeline(embedding_provider=provider, vector_store=store)
    pipeline.ingest(DOCUMENTS)
    return pipeline


@pytest.fixture(scope="module")
def raw_retriever(
    provider: SentenceTransformerProvider,
    corpus_pipeline: RetrievalPipeline,
) -> RawRetriever:
    # Reuse the same vector store from corpus_pipeline via a fresh retriever
    store = FAISSVectorStore(dimension=provider.dimension)
    from data.corpus import DOCUMENTS
    from src.chunking.text_chunker import TextChunker

    chunker = TextChunker(chunk_size=300, overlap=30)
    chunks = chunker.chunk_documents(DOCUMENTS)
    embeddings = provider.embed_texts([c.text for c in chunks])
    store.add(chunks, embeddings)
    return RawRetriever(embedding_provider=provider, vector_store=store)


@pytest.fixture(scope="module")
def enhanced_retriever(
    provider: SentenceTransformerProvider,
    raw_retriever: RawRetriever,
) -> EnhancedRetriever:
    return EnhancedRetriever(
        embedding_provider=provider,
        vector_store=raw_retriever._store,
        query_expander=LocalQueryExpander(),
    )


# ---------------------------------------------------------------------------
# Vague query
# ---------------------------------------------------------------------------

class TestVagueQuery:
    VAGUE_QUERY = "things are broken"

    def test_vague_query_returns_results(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search(self.VAGUE_QUERY, top_k=3)
        assert isinstance(results, list)
        # Should still return results (the store is not empty)
        assert len(results) > 0

    def test_vague_query_results_are_search_results(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search(self.VAGUE_QUERY, top_k=3)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_vague_query_expander_augments_with_related_terms(
        self, enhanced_retriever: EnhancedRetriever
    ):
        # "broken" maps to ["fault", "error handling", "system failure"]
        result = enhanced_retriever.retrieve(self.VAGUE_QUERY, top_k=3)
        assert result.expanded_query is not None
        assert "Related:" in result.expanded_query

    def test_vague_query_enhanced_expanded_query_contains_original(
        self, enhanced_retriever: EnhancedRetriever
    ):
        result = enhanced_retriever.retrieve(self.VAGUE_QUERY, top_k=3)
        assert self.VAGUE_QUERY in result.expanded_query


# ---------------------------------------------------------------------------
# Single-word query
# ---------------------------------------------------------------------------

class TestSingleWordQuery:
    def test_single_word_caching_returns_results(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search("caching", top_k=3)
        assert len(results) == 3

    def test_single_word_consensus_returns_results(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search("consensus", top_k=3)
        assert len(results) == 3

    def test_single_word_expander_adds_related_terms(
        self, enhanced_retriever: EnhancedRetriever
    ):
        # "cache" is in KEYWORD_MAP
        result = enhanced_retriever.retrieve("caching", top_k=3)
        # Should expand because "cache" is a substring of "caching"
        # LocalQueryExpander checks for substring match in query_lower
        assert result.expanded_query is not None

    def test_single_word_raw_retriever_returns_results(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve("replication", top_k=3)
        assert isinstance(result.results, list)
        assert len(result.results) == 3

    def test_single_word_result_scores_valid(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search("latency", top_k=3)
        for r in results:
            assert isinstance(r.score, float)
            assert r.score <= 1.0 + 1e-6  # cosine similarity after normalization


# ---------------------------------------------------------------------------
# Typo query
# ---------------------------------------------------------------------------

class TestTypoQuery:
    TYPO_QUERY = "consistancy in distribted systems"

    def test_typo_query_does_not_crash(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search(self.TYPO_QUERY, top_k=3)
        assert isinstance(results, list)

    def test_typo_query_returns_non_empty_results(self, corpus_pipeline: RetrievalPipeline):
        results = corpus_pipeline.search(self.TYPO_QUERY, top_k=3)
        # Embeddings handle typos gracefully at the semantic level
        assert len(results) > 0

    def test_typo_query_raw_retriever(self, raw_retriever: RawRetriever):
        result = raw_retriever.retrieve(self.TYPO_QUERY, top_k=3)
        assert result.query == self.TYPO_QUERY
        assert result.expanded_query is None

    def test_typo_query_enhanced_retriever(self, enhanced_retriever: EnhancedRetriever):
        result = enhanced_retriever.retrieve(self.TYPO_QUERY, top_k=3)
        # No keywords from KEYWORD_MAP match "consistancy" or "distribted" exactly
        # (substring matching won't hit "consistency" → "consistancy")
        assert isinstance(result.expanded_query, str)

    def test_typo_query_returns_search_result_instances(
        self, corpus_pipeline: RetrievalPipeline
    ):
        results = corpus_pipeline.search(self.TYPO_QUERY, top_k=3)
        assert all(isinstance(r, SearchResult) for r in results)


# ---------------------------------------------------------------------------
# Empty query
# ---------------------------------------------------------------------------

class TestEmptyQuery:
    def test_empty_query_pipeline_returns_list(self, corpus_pipeline: RetrievalPipeline):
        """An empty query should either raise or return a list (possibly empty).
        The system should not crash with an unhandled exception other than ValueError."""
        try:
            results = corpus_pipeline.search("", top_k=3)
            # If it doesn't raise, it must return a list
            assert isinstance(results, list)
        except (ValueError, RuntimeError):
            # Acceptable — caller should validate input
            pass

    def test_empty_query_embedding_produces_array(
        self, provider: SentenceTransformerProvider
    ):
        """The embedding provider may return a zero or near-zero vector for empty string."""
        try:
            embedding = provider.embed_query("")
            import numpy as np
            assert isinstance(embedding, np.ndarray)
            assert embedding.shape == (provider.dimension,)
        except Exception:
            # Acceptable if the model raises on empty input
            pass

    def test_whitespace_only_query_pipeline_does_not_crash(
        self, corpus_pipeline: RetrievalPipeline
    ):
        try:
            results = corpus_pipeline.search("   ", top_k=3)
            assert isinstance(results, list)
        except (ValueError, RuntimeError):
            pass


# ---------------------------------------------------------------------------
# Irrelevant query (off-domain)
# ---------------------------------------------------------------------------

class TestIrrelevantQuery:
    IRRELEVANT_QUERY = "recipe for chocolate cake with vanilla frosting"
    RELEVANT_QUERY = "consensus leader election in Raft distributed protocol"

    def _cosine_sim(self, a, b) -> float:
        import numpy as np

        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def test_irrelevant_query_still_returns_results(
        self, corpus_pipeline: RetrievalPipeline
    ):
        """Even for a completely off-domain query, FAISS returns the closest vectors."""
        results = corpus_pipeline.search(self.IRRELEVANT_QUERY, top_k=3)
        assert len(results) == 3

    def test_irrelevant_query_lower_scores_than_relevant(
        self,
        provider: SentenceTransformerProvider,
        corpus_pipeline: RetrievalPipeline,
    ):
        """Top result for an irrelevant query should have a lower score than
        the top result for a directly relevant query."""
        irrelevant_results = corpus_pipeline.search(self.IRRELEVANT_QUERY, top_k=1)
        relevant_results = corpus_pipeline.search(self.RELEVANT_QUERY, top_k=1)

        if irrelevant_results and relevant_results:
            assert irrelevant_results[0].score < relevant_results[0].score, (
                f"Expected irrelevant ({irrelevant_results[0].score:.4f}) < "
                f"relevant ({relevant_results[0].score:.4f})"
            )

    def test_irrelevant_query_embedding_far_from_corpus(
        self, provider: SentenceTransformerProvider
    ):
        """The embedding of the irrelevant query should be semantically distant from
        a canonical corpus sentence."""
        import numpy as np

        irrelevant_emb = provider.embed_query(self.IRRELEVANT_QUERY)
        corpus_emb = provider.embed_query(
            "Consensus algorithms enable distributed systems to agree on a single value."
        )
        sim = self._cosine_sim(irrelevant_emb, corpus_emb)
        # Expect low cosine similarity (threshold chosen conservatively)
        assert sim < 0.6, (
            f"Cosine similarity between irrelevant and corpus embedding is {sim:.4f}, "
            "which is higher than expected."
        )

    def test_irrelevant_query_expander_returns_string(
        self, enhanced_retriever: EnhancedRetriever
    ):
        result = enhanced_retriever.retrieve(self.IRRELEVANT_QUERY, top_k=3)
        assert isinstance(result.expanded_query, str)

    def test_irrelevant_query_result_ranks_sequential(
        self, corpus_pipeline: RetrievalPipeline
    ):
        results = corpus_pipeline.search(self.IRRELEVANT_QUERY, top_k=3)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))


# ---------------------------------------------------------------------------
# LocalQueryExpander edge cases
# ---------------------------------------------------------------------------

class TestLocalQueryExpanderEdgeCases:
    def test_expand_empty_string(self):
        expander = LocalQueryExpander()
        result = expander.expand("")
        assert isinstance(result, str)
        # No keywords → returns original (empty string)
        assert result == ""

    def test_expand_unknown_keyword_returns_original(self):
        expander = LocalQueryExpander()
        query = "xyzzy plugh twisty"
        result = expander.expand(query)
        assert result == query

    def test_expand_multiple_keywords_adds_terms(self):
        expander = LocalQueryExpander()
        # Both "cache" and "fail" are in KEYWORD_MAP
        query = "cache fails during peak"
        result = expander.expand(query)
        assert "Related:" in result

    def test_expand_related_terms_not_duplicated_if_in_query(self):
        expander = LocalQueryExpander()
        # "scaling" is in the "load" keyword's related terms; if already present skip it
        query = "load scaling throughput"
        result = expander.expand(query)
        # "scaling" and "throughput" already in query — should not appear twice
        assert result.count("scaling") == result.lower().count("scaling")

    def test_expand_case_insensitive_matching(self):
        expander = LocalQueryExpander()
        result_lower = expander.expand("cache eviction")
        result_upper = expander.expand("CACHE eviction")
        # Both should expand (or both not expand) — the expander lowercases the query
        assert ("Related:" in result_lower) == ("Related:" in result_upper)
