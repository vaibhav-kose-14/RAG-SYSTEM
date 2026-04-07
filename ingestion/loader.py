"""
ingestion/loader.py
Loads PDF, DOCX, and HTML documents into a unified RawDocument dataclass.
Each loader is isolated so new formats can be added without touching others.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RawDocument:
    """Minimal container for a loaded document before chunking."""
    source_path: str
    file_type: str           # "pdf" | "docx" | "html" | "txt"
    raw_text: str
    metadata: dict = field(default_factory=dict)


class PDFLoader:
    """Extract text from PDF files using PyMuPDF (fitz)."""

    def load(self, path: Path) -> RawDocument:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("Install PyMuPDF: pip install pymupdf")

        logger.info(f"Loading PDF: {path.name}")
        doc = fitz.open(str(path))
        pages_text = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            pages_text.append(text)

        full_text = "\n\n".join(pages_text)
        metadata = {
            "page_count": len(doc),
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
        }
        doc.close()

        logger.info(f"Loaded {len(pages_text)} pages from {path.name}")
        return RawDocument(
            source_path=str(path),
            file_type="pdf",
            raw_text=full_text,
            metadata=metadata,
        )


class DOCXLoader:
    """Extract text from DOCX files using python-docx."""

    def load(self, path: Path) -> RawDocument:
        try:
            import docx
        except ImportError:
            raise ImportError("Install python-docx: pip install python-docx")

        logger.info(f"Loading DOCX: {path.name}")
        doc = docx.Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)

        # Also extract tables
        table_texts = []
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    table_texts.append(row_text)
        if table_texts:
            full_text += "\n\n" + "\n".join(table_texts)

        metadata = {
            "paragraph_count": len(paragraphs),
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
        }

        logger.info(f"Loaded {len(paragraphs)} paragraphs from {path.name}")
        return RawDocument(
            source_path=str(path),
            file_type="docx",
            raw_text=full_text,
            metadata=metadata,
        )


class HTMLLoader:
    """Extract text from HTML files using BeautifulSoup."""

    def load(self, path: Path) -> RawDocument:
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("Install beautifulsoup4: pip install beautifulsoup4")

        logger.info(f"Loading HTML: {path.name}")
        html_content = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html_content, "html.parser")

        # Remove script and style elements
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        # Extract title
        title = soup.find("title")
        title_text = title.get_text(strip=True) if title else ""

        text = soup.get_text(separator="\n")
        # Collapse multiple blank lines
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        metadata = {
            "title": title_text,
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
        }

        logger.info(f"Loaded HTML: {path.name} (title={title_text!r})")
        return RawDocument(
            source_path=str(path),
            file_type="html",
            raw_text=text,
            metadata=metadata,
        )


class TextLoader:
    """Plain-text fallback loader."""

    def load(self, path: Path) -> RawDocument:
        logger.info(f"Loading text file: {path.name}")
        text = path.read_text(encoding="utf-8", errors="replace")
        metadata = {
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
        }
        return RawDocument(
            source_path=str(path),
            file_type="txt",
            raw_text=text,
            metadata=metadata,
        )


# ── Registry mapping extension → loader ──────────────────────────────────────

_LOADER_MAP: dict[str, type] = {
    ".pdf": PDFLoader,
    ".docx": DOCXLoader,
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}

SUPPORTED_EXTENSIONS = set(_LOADER_MAP.keys())


def load_document(path: Path) -> Optional[RawDocument]:
    """
    Route a file to the correct loader based on its extension.
    Returns None and logs a warning for unsupported file types.
    """
    ext = path.suffix.lower()
    loader_cls = _LOADER_MAP.get(ext)
    if loader_cls is None:
        logger.warning(f"Unsupported file type '{ext}' for file: {path.name}")
        return None

    loader = loader_cls()
    try:
        return loader.load(path)
    except Exception as exc:
        logger.error(f"Failed to load {path.name}: {exc}", exc_info=True)
        return None


def load_directory(directory: Path) -> list[RawDocument]:
    """
    Recursively load all supported documents from a directory.
    Skips hidden files and unsupported extensions.
    """
    documents: list[RawDocument] = []
    all_files = [f for f in directory.rglob("*") if f.is_file() and not f.name.startswith(".")]

    logger.info(f"Found {len(all_files)} files in {directory}")
    for file_path in all_files:
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            doc = load_document(file_path)
            if doc:
                documents.append(doc)

    logger.info(f"Successfully loaded {len(documents)} documents from {directory}")
    return documents
