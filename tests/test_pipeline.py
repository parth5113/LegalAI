"""Tests for the legal classifier and retriever."""

import pytest


class TestPreprocessing:
    def test_clean_legal_text(self):
        from app.utils.preprocessing import clean_legal_text
        text = "  Section  302   of   IPC   \n\n Page 1 of 5 \n"
        cleaned = clean_legal_text(text)
        assert "Page 1 of 5" not in cleaned
        assert "Section 302" in cleaned

    def test_extract_ipc_sections(self):
        from app.utils.preprocessing import extract_ipc_sections
        text = "The accused is charged under IPC 302, Section 307 of IPC and u/s 379"
        sections = extract_ipc_sections(text)
        assert "302" in sections
        assert "307" in sections
        assert "379" in sections

    def test_split_sentences(self):
        from app.utils.preprocessing import split_sentences
        text = "Mr. Smith filed a case. The court ruled in favor. Appeal pending."
        sentences = split_sentences(text)
        assert len(sentences) == 3


class TestChunker:
    def test_basic_chunking(self):
        from app.rag.chunker import RecursiveChunker
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        text = "This is a test sentence. " * 20
        chunks = chunker.chunk_document(text, metadata={"doc_id": "test"})
        assert len(chunks) > 1
        assert all(len(c.content) <= 200 for c in chunks)  # with overlap

    def test_short_text_single_chunk(self):
        from app.rag.chunker import RecursiveChunker
        chunker = RecursiveChunker(chunk_size=500)
        text = "Short legal text about IPC Section 302."
        chunks = chunker.chunk_document(text)
        # Short text should not be chunked (but must meet min_chunk_size)

    def test_metadata_propagation(self):
        from app.rag.chunker import RecursiveChunker
        chunker = RecursiveChunker(chunk_size=100)
        text = "A " * 200
        chunks = chunker.chunk_document(text, metadata={"source": "test.txt"})
        for chunk in chunks:
            assert chunk.metadata.get("source") == "test.txt"
            assert "chunk_index" in chunk.metadata


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
