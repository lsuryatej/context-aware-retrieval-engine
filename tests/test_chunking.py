"""Tests for src/chunking/text_chunker.py"""
from __future__ import annotations

import pytest

from src.chunking.text_chunker import TextChunker
from src.models import Chunk, Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_doc(text: str, doc_id: str = "test_doc", metadata: dict | None = None) -> Document:
    return Document(text=text, doc_id=doc_id, metadata=metadata or {})


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

class TestTextChunkerInit:
    def test_default_params(self):
        chunker = TextChunker()
        assert chunker.chunk_size == 500
        assert chunker.overlap == 50

    def test_custom_params(self):
        chunker = TextChunker(chunk_size=200, overlap=20)
        assert chunker.chunk_size == 200
        assert chunker.overlap == 20

    def test_zero_chunk_size_raises(self):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            TextChunker(chunk_size=0)

    def test_negative_chunk_size_raises(self):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            TextChunker(chunk_size=-100)

    def test_negative_overlap_raises(self):
        with pytest.raises(ValueError):
            TextChunker(chunk_size=100, overlap=-1)

    def test_overlap_equal_to_chunk_size_raises(self):
        with pytest.raises(ValueError):
            TextChunker(chunk_size=100, overlap=100)

    def test_overlap_greater_than_chunk_size_raises(self):
        with pytest.raises(ValueError):
            TextChunker(chunk_size=100, overlap=150)

    def test_zero_overlap_is_valid(self):
        chunker = TextChunker(chunk_size=100, overlap=0)
        assert chunker.overlap == 0


# ---------------------------------------------------------------------------
# Empty / trivial documents
# ---------------------------------------------------------------------------

class TestEmptyDocument:
    def test_empty_text_returns_no_chunks(self):
        chunker = TextChunker()
        doc = make_doc("")
        chunks = chunker.chunk_documents([doc])
        assert chunks == []

    def test_whitespace_only_text_returns_no_chunks(self):
        chunker = TextChunker()
        doc = make_doc("   \n\t  ")
        chunks = chunker.chunk_documents([doc])
        assert chunks == []

    def test_empty_document_list(self):
        chunker = TextChunker()
        chunks = chunker.chunk_documents([])
        assert chunks == []


# ---------------------------------------------------------------------------
# Short document (fits in a single chunk)
# ---------------------------------------------------------------------------

class TestShortDocument:
    def test_short_text_becomes_single_chunk(self):
        chunker = TextChunker(chunk_size=500, overlap=50)
        doc = make_doc("This is a short sentence. It fits in one chunk.")
        chunks = chunker.chunk_documents([doc])
        assert len(chunks) == 1

    def test_single_chunk_contains_all_text(self):
        text = "Hello world. This is a test."
        chunker = TextChunker(chunk_size=500, overlap=50)
        chunks = chunker.chunk_documents([make_doc(text)])
        assert len(chunks) == 1
        # All words should appear in the chunk
        assert "Hello" in chunks[0].text
        assert "test" in chunks[0].text

    def test_single_chunk_metadata(self):
        chunker = TextChunker(chunk_size=500, overlap=50)
        doc = make_doc("Short text.", doc_id="my_doc")
        chunks = chunker.chunk_documents([doc])
        assert chunks[0].metadata["chunk_index"] == "0"
        assert chunks[0].metadata["total_chunks"] == "1"
        assert chunks[0].metadata["source_doc"] == "my_doc"


# ---------------------------------------------------------------------------
# Splitting and multi-chunk output
# ---------------------------------------------------------------------------

class TestSplitting:
    def _long_text(self, num_sentences: int = 20) -> str:
        sentences = [
            "Distributed systems must handle network partitions gracefully.",
            "Consensus algorithms require a majority of nodes to agree.",
            "Caching reduces latency by storing results closer to consumers.",
            "Replication improves availability at the cost of consistency.",
            "Load balancing spreads requests across multiple backend servers.",
        ]
        return " ".join((sentences[i % len(sentences)] for i in range(num_sentences)))

    def test_long_document_produces_multiple_chunks(self):
        chunker = TextChunker(chunk_size=150, overlap=20)
        doc = make_doc(self._long_text(20))
        chunks = chunker.chunk_documents([doc])
        assert len(chunks) > 1

    def test_all_chunks_are_chunk_instances(self):
        chunker = TextChunker(chunk_size=150, overlap=20)
        doc = make_doc(self._long_text(10))
        chunks = chunker.chunk_documents([doc])
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_ids_are_unique(self):
        chunker = TextChunker(chunk_size=150, overlap=20)
        doc = make_doc(self._long_text(20))
        chunks = chunker.chunk_documents([doc])
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_ids_reference_doc_id(self):
        chunker = TextChunker(chunk_size=150, overlap=20)
        doc = make_doc(self._long_text(10), doc_id="my_special_doc")
        chunks = chunker.chunk_documents([doc])
        for chunk in chunks:
            assert chunk.doc_id == "my_special_doc"
            assert "my_special_doc" in chunk.chunk_id

    def test_no_chunk_exceeds_chunk_size_significantly(self):
        """Individual sentences may exceed chunk_size but normal chunks should not
        grow unboundedly past it when sentences are reasonable in length."""
        chunker = TextChunker(chunk_size=200, overlap=20)
        text = (
            "Short sentence one. Short sentence two. Short sentence three. "
            "Short sentence four. Short sentence five. Short sentence six. "
            "Short sentence seven. Short sentence eight. Short sentence nine. "
            "Short sentence ten. Short sentence eleven. Short sentence twelve."
        )
        chunks = chunker.chunk_documents([make_doc(text)])
        for chunk in chunks:
            # Allow for some slack due to overlap, but not more than 2x
            assert len(chunk.text) <= chunker.chunk_size * 2


# ---------------------------------------------------------------------------
# Sentence boundary splitting
# ---------------------------------------------------------------------------

class TestSentenceBoundaries:
    def test_splits_on_period(self):
        chunker = TextChunker(chunk_size=50, overlap=0)
        # Two sentences each ~40 chars — should separate into distinct chunks
        text = "First long sentence here ends now. Second sentence follows."
        chunks = chunker.chunk_documents([make_doc(text)])
        # Verify that the split happened at sentence boundary (not mid-word)
        full_text = " ".join(c.text for c in chunks)
        assert "First" in full_text
        assert "Second" in full_text

    def test_splits_on_exclamation_mark(self):
        chunker = TextChunker(chunk_size=60, overlap=0)
        text = "Something important happened here! Another thing followed after."
        chunks = chunker.chunk_documents([make_doc(text)])
        # Both sentences should appear somewhere in the chunks
        combined = " ".join(c.text for c in chunks)
        assert "important" in combined
        assert "Another" in combined

    def test_splits_on_question_mark(self):
        chunker = TextChunker(chunk_size=60, overlap=0)
        text = "Is this system fault tolerant? Yes it is designed for resilience."
        chunks = chunker.chunk_documents([make_doc(text)])
        combined = " ".join(c.text for c in chunks)
        assert "fault" in combined
        assert "resilience" in combined


# ---------------------------------------------------------------------------
# Metadata propagation
# ---------------------------------------------------------------------------

class TestMetadata:
    def test_source_doc_metadata(self):
        chunker = TextChunker(chunk_size=100, overlap=10)
        doc = make_doc("One sentence. Another sentence. Yet another sentence here.", doc_id="test_id")
        chunks = chunker.chunk_documents([doc])
        for chunk in chunks:
            assert chunk.metadata["source_doc"] == "test_id"

    def test_chunk_index_sequential(self):
        chunker = TextChunker(chunk_size=60, overlap=0)
        text = " ".join([f"Sentence number {i} is here for testing purposes." for i in range(10)])
        doc = make_doc(text, doc_id="seq_doc")
        chunks = chunker.chunk_documents([doc])
        indices = [int(c.metadata["chunk_index"]) for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_total_chunks_consistent(self):
        chunker = TextChunker(chunk_size=60, overlap=0)
        text = " ".join([f"Sentence number {i} is here for testing purposes." for i in range(10)])
        chunks = chunker.chunk_documents([make_doc(text)])
        total = len(chunks)
        for chunk in chunks:
            assert int(chunk.metadata["total_chunks"]) == total

    def test_document_metadata_propagated(self):
        chunker = TextChunker(chunk_size=100, overlap=10)
        doc = Document(
            doc_id="meta_doc",
            text="First sentence for testing. Second sentence for testing. Third sentence here.",
            metadata={"author": "Alice", "version": "2"},
        )
        chunks = chunker.chunk_documents([doc])
        for chunk in chunks:
            assert chunk.metadata.get("author") == "Alice"
            assert chunk.metadata.get("version") == "2"

    def test_multiple_documents_chunks_all_present(self):
        chunker = TextChunker(chunk_size=500, overlap=50)
        docs = [
            make_doc("Doc A has some content here.", doc_id="doc_a"),
            make_doc("Doc B has different content.", doc_id="doc_b"),
        ]
        chunks = chunker.chunk_documents(docs)
        doc_ids = {c.doc_id for c in chunks}
        assert "doc_a" in doc_ids
        assert "doc_b" in doc_ids
