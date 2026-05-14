"""Tests for Vertex AI wrappers using mocked vertexai SDK.

Both VertexAIEmbeddingProvider and VertexQueryExpander import vertexai lazily
inside __init__.  Since vertexai is not installed, we inject fake modules into
sys.modules before each test so the lazy import finds the mock instead.
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers to build a minimal fake vertexai package tree
# ---------------------------------------------------------------------------

def _install_fake_vertexai() -> dict[str, MagicMock]:
    """Inject stub modules for vertexai.language_models and
    vertexai.generative_models into sys.modules.  Returns references to the
    mock TextEmbeddingModel and GenerativeModel classes so callers can
    configure their return values.
    """
    # Top-level package
    vertexai_mod = types.ModuleType("vertexai")

    # language_models sub-module
    lang_mod = types.ModuleType("vertexai.language_models")
    mock_text_embedding_cls = MagicMock()
    lang_mod.TextEmbeddingModel = mock_text_embedding_cls

    # generative_models sub-module
    gen_mod = types.ModuleType("vertexai.generative_models")
    mock_generative_cls = MagicMock()
    gen_mod.GenerativeModel = mock_generative_cls

    # Wire the sub-modules onto the top-level package
    vertexai_mod.language_models = lang_mod
    vertexai_mod.generative_models = gen_mod

    sys.modules["vertexai"] = vertexai_mod
    sys.modules["vertexai.language_models"] = lang_mod
    sys.modules["vertexai.generative_models"] = gen_mod

    return {
        "TextEmbeddingModel": mock_text_embedding_cls,
        "GenerativeModel": mock_generative_cls,
    }


def _remove_fake_vertexai() -> None:
    for key in ["vertexai", "vertexai.language_models", "vertexai.generative_models"]:
        sys.modules.pop(key, None)

    # Also remove the provider/expander modules so they re-import cleanly
    for key in list(sys.modules.keys()):
        if "vertex" in key.lower() and "src" in key:
            sys.modules.pop(key, None)


# ---------------------------------------------------------------------------
# VertexAIEmbeddingProvider
# ---------------------------------------------------------------------------

class TestVertexAIEmbeddingProvider:
    """Verify VertexAIEmbeddingProvider wraps the SDK correctly."""

    def setup_method(self):
        _remove_fake_vertexai()
        self.mocks = _install_fake_vertexai()
        self.MockTextEmbeddingModel = self.mocks["TextEmbeddingModel"]

    def teardown_method(self):
        _remove_fake_vertexai()

    def _make_embedding_object(self, values: list[float]) -> MagicMock:
        obj = MagicMock()
        obj.values = values
        return obj

    def _build_mock_model(self, embedding_values: list[list[float]]) -> MagicMock:
        mock_model = MagicMock()
        mock_model.get_embeddings.return_value = [
            self._make_embedding_object(v) for v in embedding_values
        ]
        self.MockTextEmbeddingModel.from_pretrained.return_value = mock_model
        return mock_model

    def _get_provider(self, model_name: str = "textembedding-gecko@003"):
        # Re-import each time so the lazy import triggers fresh
        if "src.embeddings.vertex" in sys.modules:
            del sys.modules["src.embeddings.vertex"]
        from src.embeddings.vertex import VertexAIEmbeddingProvider
        return VertexAIEmbeddingProvider(model_name=model_name)

    def test_instantiation_calls_from_pretrained(self):
        self.MockTextEmbeddingModel.from_pretrained.return_value = MagicMock()
        self._get_provider("textembedding-gecko@003")
        self.MockTextEmbeddingModel.from_pretrained.assert_called_once_with(
            "textembedding-gecko@003"
        )

    def test_dimension_is_768(self):
        self.MockTextEmbeddingModel.from_pretrained.return_value = MagicMock()
        provider = self._get_provider()
        assert provider.dimension == 768

    def test_embed_texts_calls_get_embeddings(self):
        mock_model = self._build_mock_model([[0.1] * 768, [0.2] * 768])
        provider = self._get_provider()
        texts = ["hello", "world"]
        provider.embed_texts(texts)
        mock_model.get_embeddings.assert_called_once_with(texts)

    def test_embed_texts_returns_ndarray(self):
        self._build_mock_model([[0.1] * 768])
        provider = self._get_provider()
        result = provider.embed_texts(["text"])
        assert isinstance(result, np.ndarray)

    def test_embed_texts_shape(self):
        n = 3
        self._build_mock_model([[float(i)] * 768 for i in range(n)])
        provider = self._get_provider()
        result = provider.embed_texts([f"text {i}" for i in range(n)])
        assert result.shape == (n, 768)

    def test_embed_texts_dtype_float32(self):
        self._build_mock_model([[0.5] * 768])
        provider = self._get_provider()
        result = provider.embed_texts(["text"])
        assert result.dtype == np.float32

    def test_embed_texts_values_match_mock(self):
        values = [0.1, 0.2, 0.3] + [0.0] * 765
        self._build_mock_model([values])
        provider = self._get_provider()
        result = provider.embed_texts(["text"])
        np.testing.assert_array_almost_equal(result[0], values, decimal=5)

    def test_embed_query_returns_1d_array(self):
        self._build_mock_model([[0.3] * 768])
        provider = self._get_provider()
        result = provider.embed_query("single query")
        assert result.ndim == 1
        assert result.shape == (768,)

    def test_embed_query_calls_get_embeddings_with_single_item(self):
        """embed_query delegates to embed_texts with a list of one text."""
        mock_model = self._build_mock_model([[0.3] * 768])
        provider = self._get_provider()
        query = "test query string"
        provider.embed_query(query)
        mock_model.get_embeddings.assert_called_once_with([query])

    def test_parses_values_attribute_from_response(self):
        """Verify the wrapper reads .values from each embedding object."""
        expected = [float(i) / 768 for i in range(768)]
        mock_emb = MagicMock()
        mock_emb.values = expected
        mock_model = MagicMock()
        mock_model.get_embeddings.return_value = [mock_emb]
        self.MockTextEmbeddingModel.from_pretrained.return_value = mock_model

        provider = self._get_provider()
        result = provider.embed_texts(["test"])
        np.testing.assert_array_almost_equal(result[0], expected, decimal=5)


# ---------------------------------------------------------------------------
# VertexQueryExpander
# ---------------------------------------------------------------------------

class TestVertexQueryExpander:
    """Verify VertexQueryExpander wraps the SDK correctly."""

    def setup_method(self):
        _remove_fake_vertexai()
        self.mocks = _install_fake_vertexai()
        self.MockGenerativeModel = self.mocks["GenerativeModel"]

    def teardown_method(self):
        _remove_fake_vertexai()

    def _make_response(self, text: str) -> MagicMock:
        response = MagicMock()
        response.text = text
        return response

    def _get_expander(self, model_name: str = "gemini-1.5-flash"):
        if "src.query_expansion.vertex_expander" in sys.modules:
            del sys.modules["src.query_expansion.vertex_expander"]
        from src.query_expansion.vertex_expander import VertexQueryExpander
        return VertexQueryExpander(model_name=model_name)

    def _configure_model(self, response_text: str) -> MagicMock:
        mock_model = MagicMock()
        mock_model.generate_content.return_value = self._make_response(response_text)
        self.MockGenerativeModel.return_value = mock_model
        return mock_model

    def test_instantiation_calls_generative_model_constructor(self):
        self.MockGenerativeModel.return_value = MagicMock()
        self._get_expander("gemini-1.5-flash")
        self.MockGenerativeModel.assert_called_once_with("gemini-1.5-flash")

    def test_default_model_name(self):
        self.MockGenerativeModel.return_value = MagicMock()
        self._get_expander()
        self.MockGenerativeModel.assert_called_once_with("gemini-1.5-flash")

    def test_expand_calls_generate_content(self):
        mock_model = self._configure_model("expanded query")
        expander = self._get_expander()
        expander.expand("consensus algorithm")
        mock_model.generate_content.assert_called_once()

    def test_expand_passes_prompt_containing_query(self):
        mock_model = self._configure_model("expanded")
        expander = self._get_expander()
        query = "cache invalidation strategies"
        expander.expand(query)
        call_args = mock_model.generate_content.call_args[0][0]
        assert query in call_args

    def test_expand_returns_string(self):
        self._configure_model("  expanded text  ")
        expander = self._get_expander()
        result = expander.expand("some query")
        assert isinstance(result, str)

    def test_expand_strips_whitespace_from_response(self):
        self._configure_model("  expanded text with spaces  ")
        expander = self._get_expander()
        result = expander.expand("query")
        assert result == "expanded text with spaces"

    def test_expand_reads_text_attribute_from_response(self):
        """Verify the expander reads .text from the generate_content response."""
        expected_text = "rewritten query with extra terms"
        self._configure_model(expected_text)
        expander = self._get_expander()
        result = expander.expand("original")
        assert result == expected_text

    def test_expansion_prompt_template_used(self):
        """The EXPANSION_PROMPT template should be used to construct the prompt."""
        mock_model = self._configure_model("expanded")
        expander = self._get_expander()
        query = "fault tolerance"
        expander.expand(query)
        call_args = mock_model.generate_content.call_args[0][0]
        # The prompt contains the template text and the query
        assert query in call_args
        assert "Rewrite" in call_args or "rewrite" in call_args.lower()

    def test_expand_prompt_contains_template_preamble(self):
        """The EXPANSION_PROMPT preamble references 'semantic retrieval'."""
        mock_model = self._configure_model("expanded")
        expander = self._get_expander()
        expander.expand("load balancing")
        call_args = mock_model.generate_content.call_args[0][0]
        assert "semantic" in call_args.lower() or "retrieval" in call_args.lower()
