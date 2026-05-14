# Context-Aware Retrieval Engine

A local RAG pipeline that compares two semantic retrieval strategies on a distributed systems corpus.

## Architecture

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Raw Docs    │───>│  Chunker     │───>│  Embedder    │
│  (10 docs)   │    │  (sentence-  │    │  (MiniLM     │
│              │    │   aware,     │    │   L6-v2)     │
│              │    │   overlap)   │    │              │
└──────────────┘    └──────────────┘    └──────┬───────┘
                                               │
                                        ┌──────▼───────┐
                                        │  FAISS Store │
                                        │  (IndexFlatIP│
                                        │   cosine)    │
                                        └──────┬───────┘
                                               │
                    ┌──────────────────────────┤
                    │                          │
             ┌──────▼───────┐          ┌──────▼───────┐
             │ Strategy A   │          │ Strategy B   │
             │ Raw Vector   │          │ Query        │
             │ Search       │          │ Expansion    │
             │              │          │ → Search     │
             └──────┬───────┘          └──────┬───────┘
                    │                          │
                    └──────────┬───────────────┘
                        ┌──────▼───────┐
                        │  Benchmark   │
                        │  Runner      │
                        └──────────────┘
```

**Strategy A (Raw Vector Search):** Embeds the user query directly and searches FAISS for the top-K nearest chunks by cosine similarity.

**Strategy B (AI-Enhanced Retrieval):** Passes the query through a query expander that appends related technical terms, then embeds the augmented query and searches. In production, the expander would be a generative model (e.g., Gemini); here it's a deterministic keyword-based mock.

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run the benchmark
python run_benchmark.py

# Run tests
python -m pytest tests/ -v --cov=src
```

## Project Structure

```
src/
├── models.py              # Shared dataclasses (Document, Chunk, SearchResult, etc.)
├── chunking/
│   └── text_chunker.py    # Sentence-aware text splitting with overlap
├── embeddings/
│   ├── base.py            # EmbeddingProvider protocol
│   ├── local.py           # sentence-transformers implementation
│   └── vertex.py          # Vertex AI wrapper (used in tests with mocks)
├── vectorstore/
│   ├── base.py            # VectorStore protocol
│   └── faiss_store.py     # FAISS implementation (cosine via normalized inner product)
├── retrieval/
│   ├── base.py            # RetrieverStrategy protocol
│   ├── raw_retriever.py   # Strategy A
│   └── enhanced_retriever.py  # Strategy B
├── query_expansion/
│   ├── base.py            # QueryExpander protocol
│   ├── local_expander.py  # Deterministic keyword-based expansion
│   └── vertex_expander.py # GenerativeModel wrapper (used in tests with mocks)
├── pipeline.py            # Orchestrates: ingest (chunk → embed → store) + search
└── benchmark.py           # Runs both strategies, outputs JSON + formatted tables

data/corpus.py             # 10 documents on distributed systems topics
tests/                     # 189 tests across 9 files
```

## Design Decisions

### Similarity Metric: Cosine over Euclidean

Cosine similarity measures directional alignment between embedding vectors, ignoring magnitude. This is the correct metric for `all-MiniLM-L6-v2` because:

1. The model is trained with a cosine similarity objective — using Euclidean would misalign with its training signal.
2. Semantic similarity is about *what* text means, not *how much* text there is. Two paragraphs about caching should score similarly regardless of length.
3. Euclidean distance conflates magnitude and direction, penalizing embeddings that differ in norm even when they represent the same concept.

Implementation: FAISS `IndexFlatIP` (inner product) on L2-normalized vectors. Normalizing once at ingestion time makes every search an exact cosine similarity computation without per-query normalization overhead.

### Protocol-Based Interfaces

All core interfaces (`EmbeddingProvider`, `VectorStore`, `RetrieverStrategy`, `QueryExpander`) use Python `Protocol` classes instead of abstract base classes. This enables structural subtyping: any class with the right methods satisfies the protocol without inheriting from it. This keeps Vertex AI wrappers independent of the local implementations.

### Chunking

The `TextChunker` splits documents on sentence boundaries (`.`, `!`, `?`) with configurable chunk size (default 500 chars) and overlap (default 50 chars). Each chunk carries metadata tracing it back to its source document (`source_doc`, `chunk_index`, `total_chunks`).

## Migrating to Vertex AI Vector Search

The protocol-based architecture makes this a configuration change, not a code change:

| Local Component | Vertex AI Replacement |
|---|---|
| `SentenceTransformerProvider` | `VertexAIEmbeddingProvider` (textembedding-gecko) |
| `FAISSVectorStore` | Vertex AI Vector Search (Matching Engine) |
| `LocalQueryExpander` | `VertexQueryExpander` (Gemini) |

Steps:

1. `pip install google-cloud-aiplatform`
2. `vertexai.init(project="...", location="...")`
3. Swap provider instances in pipeline construction
4. Recreate the FAISS index with 768 dimensions (gecko output) instead of 384 (MiniLM output)

The `RetrievalPipeline`, retriever strategies, and `BenchmarkRunner` require zero modifications. See [retrieval_benchmark.md](retrieval_benchmark.md) for detailed migration notes.

## Test Coverage

```
189 tests across 9 test files:
- test_chunking.py       — splitting, overlap, metadata, edge cases
- test_embeddings.py     — shapes, types, semantic similarity verification
- test_vectorstore.py    — add/search/clear, ranking, score ordering
- test_retrieval.py      — both strategies, expanded query behavior
- test_pipeline.py       — end-to-end ingest and search
- test_benchmark.py      — output structure, overlap computation, JSON/table formatting
- test_vertex_mocks.py   — Vertex AI SDK mocking with unittest.mock
- test_edge_cases.py     — vague queries, typos, empty input, irrelevant queries
```

## Benchmark Results

See [retrieval_benchmark.md](retrieval_benchmark.md) for the full comparison. Summary:

| Query | Strategy A Top Score | Strategy B Top Score | Improvement |
|---|---|---|---|
| "How does the system handle peak load?" | 0.539 | 0.615 | +14.0% |
| "What happens when a node fails during data replication?" | 0.681 | 0.746 | +9.5% |
| "How is data consistency maintained across distributed nodes?" | 0.713 | 0.710 | -0.5% |
| "why is everything so slow sometimes" | 0.333 | 0.423 | +27.0% |

Strategy B shows the largest improvement on vague, informal queries where query expansion bridges the gap between colloquial language and technical documentation.
