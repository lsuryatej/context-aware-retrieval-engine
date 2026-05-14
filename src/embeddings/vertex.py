from __future__ import annotations

import numpy as np


class VertexAIEmbeddingProvider:
    """Wraps Vertex AI textembedding-gecko behind the EmbeddingProvider protocol.

    In production, this calls the real Vertex AI API. For this project,
    it is used only in tests with a mocked vertexai SDK.
    """

    def __init__(self, model_name: str = "textembedding-gecko@003") -> None:
        from vertexai.language_models import TextEmbeddingModel

        self._model = TextEmbeddingModel.from_pretrained(model_name)
        self._dimension = 768

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        embeddings_response = self._model.get_embeddings(texts)
        vectors = [e.values for e in embeddings_response]
        return np.array(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        result = self.embed_texts([query])
        return result[0]
