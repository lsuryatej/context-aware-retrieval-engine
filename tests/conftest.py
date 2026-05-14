"""Shared fixtures for the Context-Aware Retrieval Engine test suite."""
from __future__ import annotations

import numpy as np
import pytest

from src.chunking.text_chunker import TextChunker
from src.embeddings.local import SentenceTransformerProvider
from src.models import Chunk, Document
from src.vectorstore.faiss_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Sample documents
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def sample_documents() -> list[Document]:
    """A small set of documents about distributed systems for use across tests."""
    return [
        Document(
            doc_id="doc_consensus",
            text=(
                "Consensus algorithms enable distributed systems to agree on a single value "
                "even when some nodes fail. Raft simplifies this by electing a leader that "
                "manages log replication across followers. If the leader crashes, a new "
                "election begins after a randomized timeout."
            ),
            metadata={"topic": "consensus"},
        ),
        Document(
            doc_id="doc_caching",
            text=(
                "Caching stores frequently accessed data in fast storage layers to reduce "
                "database load and improve response times. Cache invalidation remains one "
                "of the hardest problems in computer science. Time-to-live values help "
                "bound staleness, but thundering herd problems can occur when many cache "
                "entries expire simultaneously."
            ),
            metadata={"topic": "caching"},
        ),
        Document(
            doc_id="doc_replication",
            text=(
                "Data replication copies information across multiple nodes to improve "
                "availability and fault tolerance. Synchronous replication waits for all "
                "replicas to acknowledge a write before confirming to the client, providing "
                "strong consistency but higher latency."
            ),
            metadata={"topic": "replication"},
        ),
    ]


@pytest.fixture(scope="session")
def sample_chunks(sample_documents: list[Document]) -> list[Chunk]:
    """Pre-chunked versions of sample_documents."""
    chunker = TextChunker(chunk_size=300, overlap=30)
    return chunker.chunk_documents(sample_documents)


# ---------------------------------------------------------------------------
# Embedding provider  (real model, loaded once per test session)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def embedding_provider() -> SentenceTransformerProvider:
    """Real SentenceTransformer provider, shared across the session for speed."""
    return SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")


# ---------------------------------------------------------------------------
# FAISS vector store (fresh per test function so tests are isolated)
# ---------------------------------------------------------------------------

@pytest.fixture
def vector_store(embedding_provider: SentenceTransformerProvider) -> FAISSVectorStore:
    """Empty FAISS store sized to match the embedding provider's dimension."""
    return FAISSVectorStore(dimension=embedding_provider.dimension)


@pytest.fixture
def populated_vector_store(
    sample_chunks: list[Chunk],
    embedding_provider: SentenceTransformerProvider,
    vector_store: FAISSVectorStore,
) -> FAISSVectorStore:
    """FAISS store pre-loaded with embeddings of the sample chunks."""
    texts = [c.text for c in sample_chunks]
    embeddings = embedding_provider.embed_texts(texts)
    vector_store.add(sample_chunks, embeddings)
    return vector_store
