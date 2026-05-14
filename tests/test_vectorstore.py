"""Tests for src/vectorstore/faiss_store.py (FAISSVectorStore)."""
from __future__ import annotations

import numpy as np
import pytest

from src.models import Chunk, SearchResult
from src.vectorstore.faiss_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIMENSION = 8  # small dimension for unit tests; no real embeddings needed


def random_embedding(dim: int = DIMENSION, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def make_chunk(chunk_id: str, doc_id: str = "doc_1", text: str = "sample text") -> Chunk:
    return Chunk(text=text, chunk_id=chunk_id, doc_id=doc_id, metadata={})


def make_chunks(n: int) -> list[Chunk]:
    return [make_chunk(f"chunk_{i}", doc_id=f"doc_{i}") for i in range(n)]


def make_embeddings(n: int, dim: int = DIMENSION) -> np.ndarray:
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestFAISSVectorStoreInit:
    def test_initial_size_zero(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        assert store.size == 0

    def test_size_property_type(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        assert isinstance(store.size, int)


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------

class TestAdd:
    def test_add_increases_size(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        chunks = make_chunks(3)
        embeddings = make_embeddings(3)
        store.add(chunks, embeddings)
        assert store.size == 3

    def test_add_multiple_batches_accumulates(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        store.add(make_chunks(2), make_embeddings(2))
        store.add(make_chunks(3), make_embeddings(3))
        assert store.size == 5

    def test_add_single_chunk(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        store.add([make_chunk("c0")], make_embeddings(1))
        assert store.size == 1

    def test_mismatched_chunks_and_embeddings_raises(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        with pytest.raises(ValueError):
            store.add(make_chunks(3), make_embeddings(2))

    def test_mismatched_more_embeddings_than_chunks_raises(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        with pytest.raises(ValueError):
            store.add(make_chunks(1), make_embeddings(5))


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

class TestSearch:
    def _populated_store(self, n: int = 5) -> tuple[FAISSVectorStore, list[Chunk], np.ndarray]:
        store = FAISSVectorStore(dimension=DIMENSION)
        chunks = make_chunks(n)
        embeddings = make_embeddings(n)
        store.add(chunks, embeddings)
        return store, chunks, embeddings

    def test_search_returns_list(self):
        store, _, embeddings = self._populated_store()
        results = store.search(embeddings[0], top_k=3)
        assert isinstance(results, list)

    def test_search_returns_search_results(self):
        store, _, embeddings = self._populated_store()
        results = store.search(embeddings[0], top_k=3)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_respects_top_k(self):
        store, _, embeddings = self._populated_store(10)
        for k in [1, 3, 5]:
            results = store.search(embeddings[0], top_k=k)
            assert len(results) == k

    def test_search_top_k_larger_than_store_returns_all(self):
        store, chunks, embeddings = self._populated_store(3)
        results = store.search(embeddings[0], top_k=100)
        assert len(results) == 3

    def test_search_rank_starts_at_one(self):
        store, _, embeddings = self._populated_store()
        results = store.search(embeddings[0], top_k=3)
        assert results[0].rank == 1

    def test_search_ranks_are_sequential(self):
        store, _, embeddings = self._populated_store()
        results = store.search(embeddings[0], top_k=3)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))

    def test_search_scores_descending_order(self):
        store, _, embeddings = self._populated_store()
        results = store.search(embeddings[0], top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_scores_are_floats(self):
        store, _, embeddings = self._populated_store()
        results = store.search(embeddings[0], top_k=3)
        assert all(isinstance(r.score, float) for r in results)

    def test_query_matches_itself_as_top_result(self):
        """A query vector should be most similar to itself."""
        store = FAISSVectorStore(dimension=DIMENSION)
        chunks = [make_chunk("target"), make_chunk("other_a"), make_chunk("other_b")]
        embeddings = make_embeddings(3)
        store.add(chunks, embeddings)

        # Search with the embedding of the first chunk
        results = store.search(embeddings[0], top_k=3)
        assert results[0].chunk.chunk_id == "target"

    def test_search_results_contain_original_chunks(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        chunks = make_chunks(4)
        embeddings = make_embeddings(4)
        store.add(chunks, embeddings)
        results = store.search(embeddings[0], top_k=4)
        returned_ids = {r.chunk.chunk_id for r in results}
        all_ids = {c.chunk_id for c in chunks}
        assert returned_ids.issubset(all_ids)


# ---------------------------------------------------------------------------
# empty store search
# ---------------------------------------------------------------------------

class TestEmptyStoreSearch:
    def test_search_empty_store_returns_empty_list(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        query = random_embedding()
        results = store.search(query, top_k=5)
        assert results == []

    def test_empty_store_size_is_zero(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        assert store.size == 0


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------

class TestClear:
    def test_clear_resets_size_to_zero(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        store.add(make_chunks(4), make_embeddings(4))
        store.clear()
        assert store.size == 0

    def test_clear_then_search_returns_empty(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        store.add(make_chunks(3), make_embeddings(3))
        store.clear()
        results = store.search(random_embedding(), top_k=3)
        assert results == []

    def test_can_add_after_clear(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        store.add(make_chunks(2), make_embeddings(2))
        store.clear()
        store.add(make_chunks(5), make_embeddings(5))
        assert store.size == 5

    def test_clear_multiple_times_is_safe(self):
        store = FAISSVectorStore(dimension=DIMENSION)
        store.clear()
        store.clear()
        assert store.size == 0
