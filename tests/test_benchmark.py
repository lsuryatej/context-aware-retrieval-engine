"""Tests for src/benchmark.py (BenchmarkRunner)."""
from __future__ import annotations

import json

import pytest

from src.benchmark import BenchmarkRunner
from src.embeddings.local import SentenceTransformerProvider
from src.models import BenchmarkComparison, QueryResult, SearchResult
from src.query_expansion.local_expander import LocalQueryExpander
from src.retrieval.enhanced_retriever import EnhancedRetriever
from src.retrieval.raw_retriever import RawRetriever
from src.vectorstore.faiss_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Module-level setup: shared provider + populated store
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def provider() -> SentenceTransformerProvider:
    return SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")


@pytest.fixture(scope="module")
def populated_store(provider: SentenceTransformerProvider) -> FAISSVectorStore:
    from data.corpus import DOCUMENTS
    from src.chunking.text_chunker import TextChunker

    chunker = TextChunker(chunk_size=300, overlap=30)
    chunks = chunker.chunk_documents(DOCUMENTS)
    embeddings = provider.embed_texts([c.text for c in chunks])
    store = FAISSVectorStore(dimension=provider.dimension)
    store.add(chunks, embeddings)
    return store


@pytest.fixture(scope="module")
def runner(
    provider: SentenceTransformerProvider,
    populated_store: FAISSVectorStore,
) -> BenchmarkRunner:
    raw = RawRetriever(embedding_provider=provider, vector_store=populated_store)
    enhanced = EnhancedRetriever(
        embedding_provider=provider,
        vector_store=populated_store,
        query_expander=LocalQueryExpander(),
    )
    return BenchmarkRunner(strategy_a=raw, strategy_b=enhanced)


QUERIES = [
    "how does consensus work in distributed systems",
    "cache eviction policies",
    "fault tolerance and circuit breakers",
]


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

class TestBenchmarkRunnerRun:
    def test_run_returns_list(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES, top_k=3)
        assert isinstance(result, list)

    def test_run_returns_benchmark_comparisons(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES, top_k=3)
        assert all(isinstance(c, BenchmarkComparison) for c in result)

    def test_run_length_matches_query_count(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES, top_k=3)
        assert len(result) == len(QUERIES)

    def test_comparison_query_fields(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES, top_k=3)
        for comp, query in zip(result, QUERIES):
            assert comp.query == query

    def test_strategy_a_is_query_result(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES[:1], top_k=3)
        assert isinstance(result[0].strategy_a, QueryResult)

    def test_strategy_b_is_query_result(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES[:1], top_k=3)
        assert isinstance(result[0].strategy_b, QueryResult)

    def test_overlap_at_k_is_int(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES, top_k=3)
        for comp in result:
            assert isinstance(comp.overlap_at_k, int)

    def test_overlap_at_k_bounded(self, runner: BenchmarkRunner):
        top_k = 3
        result = runner.run(QUERIES, top_k=top_k)
        for comp in result:
            assert 0 <= comp.overlap_at_k <= top_k

    def test_strategy_a_has_none_expanded_query(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES[:1], top_k=3)
        assert result[0].strategy_a.expanded_query is None

    def test_strategy_b_has_string_expanded_query_for_keyword_query(
        self, runner: BenchmarkRunner
    ):
        # "cache" is in KEYWORD_MAP
        result = runner.run(["cache eviction"], top_k=3)
        assert result[0].strategy_b.expanded_query is not None

    def test_strategy_a_strategy_name(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES[:1], top_k=3)
        assert result[0].strategy_a.strategy == "raw_vector_search"

    def test_strategy_b_strategy_name(self, runner: BenchmarkRunner):
        result = runner.run(QUERIES[:1], top_k=3)
        assert result[0].strategy_b.strategy == "ai_enhanced_retrieval"

    def test_empty_query_list_returns_empty(self, runner: BenchmarkRunner):
        result = runner.run([], top_k=3)
        assert result == []

    def test_top_k_propagated_to_results(self, runner: BenchmarkRunner):
        for k in [1, 2, 3]:
            result = runner.run(QUERIES[:1], top_k=k)
            assert len(result[0].strategy_a.results) == k
            assert len(result[0].strategy_b.results) == k


# ---------------------------------------------------------------------------
# Overlap computation
# ---------------------------------------------------------------------------

class TestOverlapComputation:
    def _make_query_result(
        self, chunk_ids: list[str], strategy: str = "raw_vector_search"
    ) -> QueryResult:
        from src.models import Chunk

        results = [
            SearchResult(
                chunk=Chunk(
                    text="text",
                    chunk_id=cid,
                    doc_id="doc",
                    metadata={},
                ),
                score=1.0 - i * 0.1,
                rank=i + 1,
            )
            for i, cid in enumerate(chunk_ids)
        ]
        return QueryResult(
            query="test", expanded_query=None, strategy=strategy, results=results
        )

    def test_full_overlap(self):
        from src.retrieval.raw_retriever import RawRetriever

        # Patch strategies using stub objects
        class _Stub:
            def retrieve(self, query, top_k=3):
                return self._result

        stub_a = _Stub()
        stub_b = _Stub()
        stub_a._result = self._make_query_result(["c1", "c2", "c3"])
        stub_b._result = self._make_query_result(["c1", "c2", "c3"])

        runner = BenchmarkRunner(strategy_a=stub_a, strategy_b=stub_b)
        result = runner.run(["q"], top_k=3)
        assert result[0].overlap_at_k == 3

    def test_zero_overlap(self):
        class _Stub:
            def retrieve(self, query, top_k=3):
                return self._result

        stub_a = _Stub()
        stub_b = _Stub()
        stub_a._result = self._make_query_result(["c1", "c2", "c3"])
        stub_b._result = self._make_query_result(["c4", "c5", "c6"])

        runner = BenchmarkRunner(strategy_a=stub_a, strategy_b=stub_b)
        result = runner.run(["q"], top_k=3)
        assert result[0].overlap_at_k == 0

    def test_partial_overlap(self):
        class _Stub:
            def retrieve(self, query, top_k=3):
                return self._result

        stub_a = _Stub()
        stub_b = _Stub()
        stub_a._result = self._make_query_result(["c1", "c2", "c3"])
        stub_b._result = self._make_query_result(["c2", "c3", "c4"])

        runner = BenchmarkRunner(strategy_a=stub_a, strategy_b=stub_b)
        result = runner.run(["q"], top_k=3)
        assert result[0].overlap_at_k == 2


# ---------------------------------------------------------------------------
# to_json
# ---------------------------------------------------------------------------

class TestToJson:
    def test_to_json_returns_string(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        output = runner.to_json(comparisons)
        assert isinstance(output, str)

    def test_to_json_is_valid_json(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:2], top_k=3)
        output = runner.to_json(comparisons)
        parsed = json.loads(output)
        assert isinstance(parsed, list)

    def test_to_json_length_matches_comparisons(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES, top_k=3)
        parsed = json.loads(runner.to_json(comparisons))
        assert len(parsed) == len(comparisons)

    def test_to_json_has_required_keys(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        parsed = json.loads(runner.to_json(comparisons))
        entry = parsed[0]
        assert "query" in entry
        assert "overlap_at_k" in entry
        assert "strategy_a" in entry
        assert "strategy_b" in entry

    def test_to_json_query_matches(self, runner: BenchmarkRunner):
        comparisons = runner.run([QUERIES[0]], top_k=3)
        parsed = json.loads(runner.to_json(comparisons))
        assert parsed[0]["query"] == QUERIES[0]

    def test_to_json_strategy_a_has_results(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        parsed = json.loads(runner.to_json(comparisons))
        strategy_a = parsed[0]["strategy_a"]
        assert "results" in strategy_a
        assert len(strategy_a["results"]) == 3

    def test_to_json_result_has_rank_and_score(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        parsed = json.loads(runner.to_json(comparisons))
        first_result = parsed[0]["strategy_a"]["results"][0]
        assert "rank" in first_result
        assert "score" in first_result

    def test_to_json_empty_comparisons(self, runner: BenchmarkRunner):
        output = runner.to_json([])
        parsed = json.loads(output)
        assert parsed == []


# ---------------------------------------------------------------------------
# to_table
# ---------------------------------------------------------------------------

class TestToTable:
    def test_to_table_returns_string(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        output = runner.to_table(comparisons)
        assert isinstance(output, str)

    def test_to_table_contains_query(self, runner: BenchmarkRunner):
        comparisons = runner.run([QUERIES[0]], top_k=3)
        output = runner.to_table(comparisons)
        assert QUERIES[0] in output

    def test_to_table_contains_strategy_headers(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        output = runner.to_table(comparisons)
        assert "Strategy A" in output
        assert "Strategy B" in output

    def test_to_table_contains_overlap_info(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        output = runner.to_table(comparisons)
        assert "Overlap" in output

    def test_to_table_contains_separator_lines(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES[:1], top_k=3)
        output = runner.to_table(comparisons)
        assert "=" in output

    def test_to_table_multiple_queries_joined(self, runner: BenchmarkRunner):
        comparisons = runner.run(QUERIES, top_k=3)
        output = runner.to_table(comparisons)
        for query in QUERIES:
            assert query in output

    def test_to_table_empty_comparisons_returns_empty_string(self, runner: BenchmarkRunner):
        output = runner.to_table([])
        assert output == ""
