#!/usr/bin/env python3
"""Entry point: runs both retrieval strategies and outputs comparison results."""

from data.corpus import DOCUMENTS
from src.benchmark import BenchmarkRunner
from src.chunking.text_chunker import TextChunker
from src.embeddings.local import SentenceTransformerProvider
from src.pipeline import RetrievalPipeline
from src.query_expansion.local_expander import LocalQueryExpander
from src.retrieval.enhanced_retriever import EnhancedRetriever
from src.retrieval.raw_retriever import RawRetriever
from src.vectorstore.faiss_store import FAISSVectorStore

BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What happens when a node fails during data replication?",
    "How is data consistency maintained across distributed nodes?",
    "why is everything so slow sometimes",
]


def main() -> None:
    print("Initializing embedding model...")
    embedder = SentenceTransformerProvider()

    print("Setting up vector store and pipeline...")
    store = FAISSVectorStore(dimension=embedder.dimension)
    chunker = TextChunker(chunk_size=500, overlap=50)
    pipeline = RetrievalPipeline(embedder, store, chunker)

    print(f"Ingesting {len(DOCUMENTS)} documents...")
    chunks = pipeline.ingest(DOCUMENTS)
    print(f"Created {len(chunks)} chunks from {len(DOCUMENTS)} documents")

    raw_retriever = RawRetriever(embedder, store)
    enhanced_retriever = EnhancedRetriever(embedder, store, LocalQueryExpander())

    runner = BenchmarkRunner(raw_retriever, enhanced_retriever)

    print(f"\nRunning benchmark with {len(BENCHMARK_QUERIES)} queries...\n")
    comparisons = runner.run(BENCHMARK_QUERIES, top_k=3)

    print(runner.to_table(comparisons))

    print("\n\n--- JSON Output ---\n")
    print(runner.to_json(comparisons))


if __name__ == "__main__":
    main()
