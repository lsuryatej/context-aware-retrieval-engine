from __future__ import annotations

import json
from dataclasses import asdict

from src.models import BenchmarkComparison, QueryResult, SearchResult
from src.retrieval.base import RetrieverStrategy


class BenchmarkRunner:

    def __init__(
        self,
        strategy_a: RetrieverStrategy,
        strategy_b: RetrieverStrategy,
    ) -> None:
        self._strategy_a = strategy_a
        self._strategy_b = strategy_b

    def run(self, queries: list[str], top_k: int = 3) -> list[BenchmarkComparison]:
        comparisons: list[BenchmarkComparison] = []
        for query in queries:
            result_a = self._strategy_a.retrieve(query, top_k=top_k)
            result_b = self._strategy_b.retrieve(query, top_k=top_k)
            overlap = self._compute_overlap(result_a, result_b)
            comparisons.append(
                BenchmarkComparison(
                    query=query,
                    strategy_a=result_a,
                    strategy_b=result_b,
                    overlap_at_k=overlap,
                )
            )
        return comparisons

    def to_json(self, comparisons: list[BenchmarkComparison]) -> str:
        data = []
        for comp in comparisons:
            data.append({
                "query": comp.query,
                "overlap_at_k": comp.overlap_at_k,
                "strategy_a": self._serialize_result(comp.strategy_a),
                "strategy_b": self._serialize_result(comp.strategy_b),
            })
        return json.dumps(data, indent=2)

    def to_table(self, comparisons: list[BenchmarkComparison]) -> str:
        lines: list[str] = []
        for comp in comparisons:
            lines.append(self._format_comparison(comp))
        return "\n\n".join(lines)

    @staticmethod
    def _compute_overlap(result_a: QueryResult, result_b: QueryResult) -> int:
        ids_a = {r.chunk.chunk_id for r in result_a.results}
        ids_b = {r.chunk.chunk_id for r in result_b.results}
        return len(ids_a & ids_b)

    @staticmethod
    def _serialize_result(result: QueryResult) -> dict:
        return {
            "query": result.query,
            "expanded_query": result.expanded_query,
            "strategy": result.strategy,
            "results": [
                {
                    "rank": r.rank,
                    "score": round(r.score, 4),
                    "chunk_id": r.chunk.chunk_id,
                    "doc_id": r.chunk.doc_id,
                    "text_preview": r.chunk.text[:120] + "..."
                    if len(r.chunk.text) > 120
                    else r.chunk.text,
                    "metadata": r.chunk.metadata,
                }
                for r in result.results
            ],
        }

    @staticmethod
    def _format_comparison(comp: BenchmarkComparison) -> str:
        width = 90
        sep = "=" * width

        lines = [
            sep,
            f"Query: \"{comp.query}\"",
        ]

        if comp.strategy_b.expanded_query:
            lines.append(f"Expanded: \"{comp.strategy_b.expanded_query}\"")

        lines.append(sep)
        lines.append(
            f"{'Strategy A (Raw Vector Search)':<45} | "
            f"{'Strategy B (AI-Enhanced Retrieval)'}"
        )
        lines.append("-" * width)

        max_results = max(
            len(comp.strategy_a.results), len(comp.strategy_b.results)
        )
        for i in range(max_results):
            left = _format_result_line(comp.strategy_a.results, i)
            right = _format_result_line(comp.strategy_b.results, i)
            lines.append(f"{left:<45} | {right}")

        lines.append("-" * width)
        lines.append(
            f"Overlap: {comp.overlap_at_k}/{max_results} chunks in common"
        )
        lines.append(sep)

        return "\n".join(lines)


def _format_result_line(results: list[SearchResult], index: int) -> str:
    if index >= len(results):
        return ""
    r = results[index]
    preview = r.chunk.text[:35].replace("\n", " ") + "..."
    return f"{r.rank}. [{r.score:.4f}] {preview}"
