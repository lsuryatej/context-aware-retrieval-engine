"""Tests for src/embeddings/local.py (SentenceTransformerProvider)."""
from __future__ import annotations

import numpy as np
import pytest

from src.embeddings.local import SentenceTransformerProvider


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def provider() -> SentenceTransformerProvider:
    return SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")


# ---------------------------------------------------------------------------
# dimension property
# ---------------------------------------------------------------------------

class TestDimension:
    def test_dimension_is_positive_integer(self, provider: SentenceTransformerProvider):
        assert isinstance(provider.dimension, int)
        assert provider.dimension > 0

    def test_dimension_matches_all_minilm(self, provider: SentenceTransformerProvider):
        # all-MiniLM-L6-v2 produces 384-dim embeddings
        assert provider.dimension == 384


# ---------------------------------------------------------------------------
# embed_texts
# ---------------------------------------------------------------------------

class TestEmbedTexts:
    def test_returns_ndarray(self, provider: SentenceTransformerProvider):
        result = provider.embed_texts(["hello world"])
        assert isinstance(result, np.ndarray)

    def test_shape_single_text(self, provider: SentenceTransformerProvider):
        result = provider.embed_texts(["one sentence"])
        assert result.shape == (1, provider.dimension)

    def test_shape_multiple_texts(self, provider: SentenceTransformerProvider):
        texts = ["first", "second", "third"]
        result = provider.embed_texts(texts)
        assert result.shape == (3, provider.dimension)

    def test_dtype_is_float32(self, provider: SentenceTransformerProvider):
        result = provider.embed_texts(["test"])
        assert result.dtype == np.float32

    def test_embeddings_are_non_zero(self, provider: SentenceTransformerProvider):
        result = provider.embed_texts(["distributed systems"])
        assert not np.allclose(result, 0)

    def test_different_texts_produce_different_embeddings(self, provider: SentenceTransformerProvider):
        emb_a = provider.embed_texts(["consensus algorithm"])
        emb_b = provider.embed_texts(["chocolate cake recipe"])
        assert not np.allclose(emb_a, emb_b)

    def test_identical_texts_produce_identical_embeddings(self, provider: SentenceTransformerProvider):
        text = "caching improves performance"
        emb_a = provider.embed_texts([text])
        emb_b = provider.embed_texts([text])
        np.testing.assert_array_almost_equal(emb_a, emb_b)

    def test_batch_consistency(self, provider: SentenceTransformerProvider):
        """Embedding two texts together should match embedding them one-by-one."""
        texts = ["fault tolerance", "network partition"]
        batch = provider.embed_texts(texts)
        single_0 = provider.embed_texts([texts[0]])
        single_1 = provider.embed_texts([texts[1]])
        np.testing.assert_array_almost_equal(batch[0], single_0[0], decimal=5)
        np.testing.assert_array_almost_equal(batch[1], single_1[0], decimal=5)


# ---------------------------------------------------------------------------
# embed_query
# ---------------------------------------------------------------------------

class TestEmbedQuery:
    def test_returns_1d_ndarray(self, provider: SentenceTransformerProvider):
        result = provider.embed_query("what is consensus?")
        assert isinstance(result, np.ndarray)
        assert result.ndim == 1

    def test_shape_matches_dimension(self, provider: SentenceTransformerProvider):
        result = provider.embed_query("load balancing strategies")
        assert result.shape == (provider.dimension,)

    def test_dtype_is_float32(self, provider: SentenceTransformerProvider):
        result = provider.embed_query("test query")
        assert result.dtype == np.float32

    def test_embed_query_matches_embed_texts(self, provider: SentenceTransformerProvider):
        """embed_query should return the same vector as embed_texts for the same text."""
        query = "replication and consistency"
        from_query = provider.embed_query(query)
        from_texts = provider.embed_texts([query])[0]
        np.testing.assert_array_almost_equal(from_query, from_texts, decimal=5)


# ---------------------------------------------------------------------------
# Semantic similarity
# ---------------------------------------------------------------------------

class TestSemanticSimilarity:
    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def test_similar_texts_higher_similarity_than_dissimilar(
        self, provider: SentenceTransformerProvider
    ):
        query = provider.embed_query("consensus algorithm for distributed systems")
        similar = provider.embed_query("Raft leader election in distributed databases")
        dissimilar = provider.embed_query("chocolate cake baking recipe with flour")

        sim_similar = self.cosine_similarity(query, similar)
        sim_dissimilar = self.cosine_similarity(query, dissimilar)

        assert sim_similar > sim_dissimilar, (
            f"Expected similar text ({sim_similar:.4f}) to score higher than "
            f"dissimilar text ({sim_dissimilar:.4f})"
        )

    def test_caching_query_close_to_caching_doc(
        self, provider: SentenceTransformerProvider
    ):
        query = provider.embed_query("how does caching work")
        caching_text = provider.embed_query(
            "Caching stores frequently accessed data in fast storage layers to reduce "
            "database load and improve response times."
        )
        unrelated_text = provider.embed_query(
            "Consensus algorithms enable distributed systems to agree on a single value."
        )

        sim_cache = self.cosine_similarity(query, caching_text)
        sim_unrelated = self.cosine_similarity(query, unrelated_text)

        assert sim_cache > sim_unrelated

    def test_cosine_similarity_bounded(self, provider: SentenceTransformerProvider):
        """Cosine similarity must be in [-1, 1]."""
        texts = ["replication", "partitioning", "fault tolerance", "load balancing"]
        embeddings = provider.embed_texts(texts)
        for i in range(len(embeddings)):
            for j in range(len(embeddings)):
                sim = self.cosine_similarity(embeddings[i], embeddings[j])
                assert -1.0 <= sim <= 1.0 + 1e-6
