"""
tests/unit/test_ingestion.py
Unit tests for the text cleaning and chunking modules.
These tests have zero external dependencies — no model loads, no disk I/O.
"""

import pytest
from ingestion.cleaner import clean_text, _fix_encoding_artefacts, _normalise_whitespace
from ingestion.chunker import RecursiveChunker
from ingestion.loader import RawDocument


class TestCleaner:

    def test_fixes_smart_quotes(self):
        text = "\u201cHello\u201d and \u2018world\u2019"
        result = clean_text(text)
        assert '"Hello"' in result
        assert "'world'" in result

    def test_collapses_blank_lines(self):
        text = "Line one.\n\n\n\n\nLine two."
        result = _normalise_whitespace(text)
        assert "\n\n\n" not in result

    def test_removes_page_numbers(self):
        text = "Some content\n42\nMore content"
        result = clean_text(text)
        assert "\n42\n" not in result

    def test_removes_nonbreaking_spaces(self):
        text = "word\u00a0word"
        result = _fix_encoding_artefacts(text)
        assert "\u00a0" not in result

    def test_removes_urls_when_flag_set(self):
        text = "Visit https://www.example.com/page for details."
        result = clean_text(text, remove_urls=True)
        assert "https://" not in result
        assert "[URL]" in result

    def test_preserves_urls_by_default(self):
        text = "Visit https://www.example.com for details."
        result = clean_text(text, remove_urls=False)
        assert "https://www.example.com" in result

    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_whitespace_only_returns_empty(self):
        assert clean_text("   \n\n\t  ") == ""


class TestChunker:

    def test_basic_split_produces_chunks(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        text = "word " * 200  # 1000 chars
        chunks = chunker.split_text(text)
        assert len(chunks) > 1

    def test_no_chunk_exceeds_max_size(self):
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        text = "A" * 2000
        chunks = chunker.split_text(text)
        for c in chunks:
            assert len(c) <= 200 + 1  # +1 tolerance for separator chars

    def test_overlap_propagated(self):
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=10)
        text = "The quick brown fox jumps over the lazy dog. " * 10
        chunks = chunker.split_text(text)
        if len(chunks) >= 2:
            # The end of chunk n should appear at the start of chunk n+1
            end_of_first = chunks[0][-10:]
            assert end_of_first in chunks[1]

    def test_chunk_overlap_validation(self):
        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=100, chunk_overlap=100)

    def test_chunk_document_returns_correct_ids(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        doc = RawDocument(
            source_path="/tmp/test.txt",
            file_type="txt",
            raw_text="Sentence one. " * 30,
            metadata={"file_name": "test.txt"},
        )
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
            assert chunk.source_path == "/tmp/test.txt"
            assert "test_txt" in chunk.chunk_id

    def test_short_text_produces_single_chunk(self):
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        doc = RawDocument(
            source_path="/tmp/short.txt",
            file_type="txt",
            raw_text="This is a very short document.",
            metadata={"file_name": "short.txt"},
        )
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 1

    def test_empty_document_produces_no_chunks(self):
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        doc = RawDocument(
            source_path="/tmp/empty.txt",
            file_type="txt",
            raw_text="",
            metadata={"file_name": "empty.txt"},
        )
        chunks = chunker.chunk_document(doc)
        assert len(chunks) == 0
