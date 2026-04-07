"""
ingestion/chunker.py
Splits cleaned documents into overlapping text chunks suitable for embedding.
Uses a recursive character-based strategy (same approach as LangChain's
RecursiveCharacterTextSplitter) but implemented directly to avoid heavy deps.
"""

from dataclasses import dataclass, field
from typing import Optional

from config.logging_config import get_logger
from config.settings import get_settings
from ingestion.loader import RawDocument

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class DocumentChunk:
    """A single chunk of text ready for embedding."""
    chunk_id: str            # Unique ID: "{source_stem}_{index:04d}"
    source_path: str
    file_type: str
    text: str
    chunk_index: int
    total_chunks: int
    metadata: dict = field(default_factory=dict)


class RecursiveChunker:
    """
    Split text using a hierarchy of separators.
    Tries paragraph breaks first, then sentence breaks, then word breaks.
    Ensures each chunk is within [min_size, chunk_size] characters,
    with `overlap` characters carried from the previous chunk.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: Optional[list[str]] = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.separators = separators or self.DEFAULT_SEPARATORS

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    def _split_by_separator(self, text: str, separator: str) -> list[str]:
        """Split text by separator, keeping the separator at the end of each part."""
        if not separator:
            return list(text)
        parts = text.split(separator)
        # Re-attach the separator to make chunks more self-contained
        return [p + separator for p in parts[:-1]] + [parts[-1]] if parts else []

    def _merge_splits(self, splits: list[str]) -> list[str]:
        """
        Greedily merge small splits into chunks of at most chunk_size chars.
        Adds overlap from the end of the previous chunk.
        """
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for split in splits:
            split_len = len(split)
            if current_len + split_len > self.chunk_size and current:
                # Flush current chunk
                chunk_text = "".join(current).strip()
                if chunk_text:
                    chunks.append(chunk_text)
                # Build overlap: take chars from the end of what we just flushed
                overlap_text = chunk_text[-self.chunk_overlap:] if self.chunk_overlap else ""
                current = [overlap_text] if overlap_text else []
                current_len = len(overlap_text)

            current.append(split)
            current_len += split_len

        # Flush remaining
        if current:
            chunk_text = "".join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    def split_text(self, text: str) -> list[str]:
        """Split a text string into a list of chunks."""
        # Walk down the separator hierarchy
        for sep in self.separators:
            splits = self._split_by_separator(text, sep)
            # Check if splits are small enough; if so, merge and return
            if all(len(s) <= self.chunk_size for s in splits):
                return self._merge_splits(splits)
        # Fallback: hard split at chunk_size
        return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

    def chunk_document(self, doc: RawDocument) -> list[DocumentChunk]:
        """
        Split a RawDocument into DocumentChunks, injecting source metadata
        into every chunk so retrieval results are self-describing.
        """
        raw_chunks = self.split_text(doc.raw_text)
        # Filter empty chunks
        raw_chunks = [c for c in raw_chunks if len(c.strip()) > 20]

        total = len(raw_chunks)
        source_stem = doc.metadata.get("file_name", "doc").replace(".", "_")

        chunks: list[DocumentChunk] = []
        for idx, text in enumerate(raw_chunks):
            chunk = DocumentChunk(
                chunk_id=f"{source_stem}_{idx:04d}",
                source_path=doc.source_path,
                file_type=doc.file_type,
                text=text,
                chunk_index=idx,
                total_chunks=total,
                metadata={
                    **doc.metadata,
                    "chunk_index": idx,
                    "total_chunks": total,
                    "chunk_size": len(text),
                },
            )
            chunks.append(chunk)

        logger.info(
            f"Chunked {doc.metadata.get('file_name', doc.source_path)} → "
            f"{total} chunks (avg {sum(len(c.text) for c in chunks)//max(total,1)} chars)"
        )
        return chunks


def chunk_documents(
    documents: list[RawDocument],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[DocumentChunk]:
    """Convenience function: chunk a list of documents using default settings."""
    chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        all_chunks.extend(chunker.chunk_document(doc))
    logger.info(f"Total chunks produced: {len(all_chunks)}")
    return all_chunks
