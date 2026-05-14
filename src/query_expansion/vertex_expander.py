from __future__ import annotations


class VertexQueryExpander:
    """Wraps Vertex AI GenerativeModel for query expansion.

    In production, this sends the query to a generative model that
    rewrites it for better embedding coverage. For this project,
    it is used only in tests with a mocked vertexai SDK.
    """

    EXPANSION_PROMPT = (
        "Rewrite the following search query to improve semantic retrieval. "
        "Add relevant technical terms and synonyms while preserving the original intent. "
        "Return only the expanded query, nothing else.\n\n"
        "Query: {query}"
    )

    def __init__(self, model_name: str = "gemini-1.5-flash") -> None:
        from vertexai.generative_models import GenerativeModel

        self._model = GenerativeModel(model_name)

    def expand(self, query: str) -> str:
        prompt = self.EXPANSION_PROMPT.format(query=query)
        response = self._model.generate_content(prompt)
        return response.text.strip()
