# Retrieval Benchmark: Strategy A vs Strategy B

## Setup

- **Embedding Model:** `all-MiniLM-L6-v2` (384 dimensions) via sentence-transformers
- **Vector Store:** FAISS IndexFlatIP on L2-normalized vectors (cosine similarity)
- **Corpus:** 10 documents on distributed systems → 20 chunks (chunk_size=500, overlap=50)
- **Top-K:** 3 results per query

## Results

### Query 1: "How does the system handle peak load?"

| Rank | Strategy A (Raw Vector Search)       | Score  | Strategy B (AI-Enhanced Retrieval)      | Score  |
|------|--------------------------------------|--------|----------------------------------------|--------|
| 1    | Load Balancing Fundamentals (chunk 0)| 0.5390 | Autoscaling Systems (chunk 0)          | 0.6147 |
| 2    | Autoscaling Systems (chunk 1)        | 0.4576 | Load Balancing Fundamentals (chunk 0)  | 0.5660 |
| 3    | Autoscaling Systems (chunk 0)        | 0.4311 | Autoscaling Systems (chunk 1)          | 0.5595 |

**Expanded Query:** "How does the system handle peak load? Related: scaling, throughput, capacity planning, burst traffic, autoscaling"

**Overlap:** 3/3 chunks in common (reranked)

**Analysis:** Both strategies surface the same chunks, but Strategy B reranks them. The expanded query's inclusion of "autoscaling" and "scaling" pushes the Autoscaling Systems document to rank 1, which is arguably the more directly relevant result for "peak load." Strategy A ranked Load Balancing first because "peak traffic" appears in that document. Score improvement: +14% on top result.

---

### Query 2: "What happens when a node fails during data replication?"

| Rank | Strategy A (Raw Vector Search)         | Score  | Strategy B (AI-Enhanced Retrieval)           | Score  |
|------|----------------------------------------|--------|---------------------------------------------|--------|
| 1    | Replication Strategies (chunk 0)       | 0.6811 | Replication Strategies (chunk 0)             | 0.7460 |
| 2    | Replication Strategies (chunk 1)       | 0.5457 | Replication Strategies (chunk 1)             | 0.5707 |
| 3    | Consensus in Distributed Systems (ch 0)| 0.4559 | Consistency Models (chunk 0)                 | 0.4916 |

**Expanded Query:** "What happens when a node fails during data replication? Related: fault tolerance, recovery, redundancy, data copying, replica synchronization"

**Overlap:** 2/3 chunks in common (rank 3 differs)

**Analysis:** Strategy B replaces Consensus (rank 3 in A) with Consistency Models. This is a meaningful difference: the query asks about node failure *during replication*, and consistency models are more directly relevant to understanding data state after failures than consensus algorithms. The expansion terms "fault tolerance" and "recovery" shifted the embedding toward resilience-focused content. Top score improvement: +9.5%.

---

### Query 3: "How is data consistency maintained across distributed nodes?"

| Rank | Strategy A (Raw Vector Search)        | Score  | Strategy B (AI-Enhanced Retrieval)       | Score  |
|------|---------------------------------------|--------|------------------------------------------|--------|
| 1    | Consistency Models (chunk 0)          | 0.7128 | Consistency Models (chunk 0)             | 0.7095 |
| 2    | Replication Strategies (chunk 0)      | 0.5975 | CAP Theorem and Trade-offs (chunk 0)     | 0.6708 |
| 3    | CAP Theorem and Trade-offs (chunk 0)  | 0.5549 | Replication Strategies (chunk 0)         | 0.6435 |

**Expanded Query:** "How is data consistency maintained across distributed nodes? Related: replication, synchronization, CAP theorem, storage, persistence"

**Overlap:** 3/3 chunks in common (reranked)

**Analysis:** Same chunks, but Strategy B promotes CAP Theorem from rank 3 to rank 2 (score 0.55 → 0.67). Since "CAP theorem" was explicitly added to the expanded query, FAISS scores it higher. The top result (Consistency Models) is essentially tied between strategies. For lower-ranked results, Strategy B shows a notable score compression: the gap between ranks 1-3 narrows from 0.16 to 0.07, suggesting the expanded query created a more uniform semantic match across relevant content.

---

### Query 4: "why is everything so slow sometimes"

| Rank | Strategy A (Raw Vector Search)           | Score  | Strategy B (AI-Enhanced Retrieval)                  | Score  |
|------|------------------------------------------|--------|-----------------------------------------------------|--------|
| 1    | Caching Patterns (chunk 0)               | 0.3330 | Caching Patterns (chunk 0)                          | 0.4228 |
| 2    | Data Partitioning (chunk 1)              | 0.2654 | Data Partitioning (chunk 1)                         | 0.3648 |
| 3    | Fault Tolerance Patterns (chunk 1)       | 0.2325 | Distributed Systems Monitoring (chunk 0)            | 0.3574 |

**Expanded Query:** "why is everything so slow sometimes Related: latency, bottleneck, performance degradation"

**Overlap:** 2/3 chunks in common (rank 3 differs)

**Analysis:** This is the most interesting comparison. The vague, colloquial query produces low scores across the board with Strategy A (all below 0.34). Strategy B improves scores by 27-54% and replaces Fault Tolerance (rank 3 in A) with Monitoring. This swap is significant: when a user says "things are slow," monitoring is a more practical result than fault tolerance patterns. The expansion terms "latency" and "performance degradation" bridged the semantic gap between informal language and technical documentation. Strategy B's score uplift is strongest here precisely because the original query had the largest semantic gap to bridge.

---

## Summary

| Query | Strategy A Top Score | Strategy B Top Score | Score Change | Rank 3 Differs? |
|-------|---------------------|---------------------|--------------|------------------|
| Peak load | 0.5390 | 0.6147 | +14.0% | No (reranked) |
| Node failure + replication | 0.6811 | 0.7460 | +9.5% | Yes |
| Data consistency | 0.7128 | 0.7095 | -0.5% | No (reranked) |
| Vague "slow" query | 0.3330 | 0.4228 | +27.0% | Yes |

**Key findings:**

1. Strategy B consistently improves similarity scores, especially on vague queries (+27% on the informal query).
2. When the original query already closely matches document vocabulary (query 3), expansion provides minimal benefit (and can marginally decrease top-1 score by diluting the embedding).
3. Strategy B's most valuable contribution is at the margins — rank 3 results become more contextually relevant when expansion bridges semantic gaps.
4. The vague query demonstrates the practical value of query expansion: transforming informal language into technical search terms is exactly what a production LLM would do.

## Similarity Metric: Cosine vs Euclidean

**Choice: Cosine similarity** via FAISS `IndexFlatIP` on L2-normalized vectors.

**Rationale:**

- Sentence-transformer models are trained with a cosine similarity objective. Using a different metric would misalign with the model's training signal.
- Cosine similarity measures directional alignment between vectors, ignoring magnitude. Two documents about "data replication" should be similar regardless of whether one has a longer or shorter text representation.
- Euclidean distance conflates magnitude and direction — a long, detailed paragraph about caching would appear more "distant" from a short caching paragraph than it should, purely due to embedding norm differences.
- `IndexFlatIP` on normalized vectors is mathematically equivalent to cosine similarity but avoids per-query normalization overhead.

**When Euclidean might be preferred:** If embeddings encode magnitude as meaningful (e.g., confidence or specificity), Euclidean distance preserves that signal. Some specialized models use this, but `all-MiniLM-L6-v2` does not.

## Migration to Vertex AI Vector Search (Matching Engine)

**Current local stack → Production Vertex AI mapping:**

| Local Component | Vertex AI Equivalent |
|----------------|---------------------|
| `SentenceTransformerProvider` (all-MiniLM-L6-v2) | `TextEmbeddingModel` (textembedding-gecko@003) |
| `FAISSVectorStore` (IndexFlatIP) | Vertex AI Vector Search (Matching Engine) |
| `LocalQueryExpander` (keyword map) | `GenerativeModel` (gemini-1.5-flash) |

**Migration steps:**

1. **Embeddings:** Replace `SentenceTransformerProvider` with `VertexAIEmbeddingProvider` in pipeline construction. The `EmbeddingProvider` protocol ensures no code changes beyond the constructor. Note: textembedding-gecko produces 768-dimensional embeddings vs. 384 from MiniLM — the FAISS index must be recreated with the new dimension.

2. **Vector Store:** Deploy a Vertex AI Vector Search index. Replace `FAISSVectorStore` with a client wrapper that implements the `VectorStore` protocol (same `add`/`search`/`clear` interface). Key configuration: use `COSINE` distance measure, set `dimensions=768`, choose `shard_size` based on corpus size.

3. **Query Expansion:** Replace `LocalQueryExpander` with `VertexQueryExpander`. The `QueryExpander` protocol requires only an `expand(query) -> str` method.

4. **Infrastructure:** Add `google-cloud-aiplatform` to dependencies, configure `vertexai.init(project=..., location=...)`, set up service account credentials.

5. **No orchestration changes.** The `RetrievalPipeline`, `RawRetriever`, `EnhancedRetriever`, and `BenchmarkRunner` classes are provider-agnostic and require zero modifications.

**Key consideration:** Vertex AI Vector Search is a managed index that requires a GCS staging bucket for batch updates. Real-time upserts require a deployed index endpoint with streaming update enabled, which adds latency vs. FAISS's synchronous in-memory adds.
