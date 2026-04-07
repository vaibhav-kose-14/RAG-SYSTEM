"""
ingestion/pipeline.py
Orchestrates the full ingestion flow:
  load → clean → chunk → return chunks

This is the single entry point for all document ingestion.
"""

from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from ingestion.chunker import DocumentChunk, chunk_documents
from ingestion.cleaner import clean_document
from ingestion.loader import RawDocument, load_directory, load_document

logger = get_logger(__name__)


class IngestionPipeline:
    """
    Stateless pipeline: given a file or directory, returns DocumentChunks.
    Inject chunk_size/overlap at construction time to keep it configurable.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        remove_urls: bool = False,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.remove_urls = remove_urls

    def ingest_file(self, path: Path) -> list[DocumentChunk]:
        """Ingest a single file. Returns empty list on failure."""
        logger.info(f"Ingesting file: {path}")
        doc = load_document(path)
        if doc is None:
            return []
        return self._process([doc])

    def ingest_directory(self, directory: Path) -> list[DocumentChunk]:
        """Recursively ingest all supported documents in a directory."""
        logger.info(f"Ingesting directory: {directory}")
        docs = load_directory(directory)
        return self._process(docs)

    def _process(self, docs: list[RawDocument]) -> list[DocumentChunk]:
        """Clean and chunk a list of RawDocuments."""
        cleaned = [clean_document(d, remove_urls=self.remove_urls) for d in docs]
        chunks = chunk_documents(cleaned, self.chunk_size, self.chunk_overlap)
        logger.info(f"Pipeline produced {len(chunks)} chunks from {len(docs)} documents")
        return chunks
