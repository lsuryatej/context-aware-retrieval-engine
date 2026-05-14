from __future__ import annotations

import re

from src.models import Chunk, Document


class TextChunker:

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in documents:
            doc_chunks = self._chunk_single(doc)
            chunks.extend(doc_chunks)
        return chunks

    def _chunk_single(self, document: Document) -> list[Chunk]:
        text = document.text.strip()
        if not text:
            return []

        sentences = self._split_sentences(text)
        raw_chunks = self._merge_sentences_into_chunks(sentences)

        chunks: list[Chunk] = []
        total = len(raw_chunks)
        for i, chunk_text in enumerate(raw_chunks):
            chunk = Chunk(
                text=chunk_text,
                chunk_id=f"{document.doc_id}_chunk_{i}",
                doc_id=document.doc_id,
                metadata={
                    **document.metadata,
                    "source_doc": document.doc_id,
                    "chunk_index": str(i),
                    "total_chunks": str(total),
                },
            )
            chunks.append(chunk)
        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in parts if s.strip()]

    def _merge_sentences_into_chunks(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []

        chunks: list[str] = []
        current = ""

        for sentence in sentences:
            candidate = f"{current} {sentence}".strip() if current else sentence

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(sentence) > self.chunk_size:
                    current = sentence
                else:
                    overlap_text = self._get_overlap(current) if current else ""
                    current = f"{overlap_text} {sentence}".strip() if overlap_text else sentence

        if current:
            chunks.append(current)

        return chunks

    def _get_overlap(self, text: str) -> str:
        if self.overlap == 0 or not text:
            return ""
        return text[-self.overlap :]
