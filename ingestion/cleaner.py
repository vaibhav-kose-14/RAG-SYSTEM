"""
ingestion/cleaner.py
Text preprocessing: normalise whitespace, remove noise, fix encoding artefacts.
Designed to be stateless and purely functional for easy testing.
"""

import re
import unicodedata

from config.logging_config import get_logger
from ingestion.loader import RawDocument

logger = get_logger(__name__)


def _fix_encoding_artefacts(text: str) -> str:
    """Replace common PDF extraction artefacts with clean equivalents."""
    replacements = {
        "\x0c": "\n",      # Form feed → newline
        "\u2013": "-",      # En dash → hyphen
        "\u2014": "--",     # Em dash → double hyphen
        "\u2018": "'",      # Left single quote
        "\u2019": "'",      # Right single quote
        "\u201c": '"',      # Left double quote
        "\u201d": '"',      # Right double quote
        "\u00a0": " ",      # Non-breaking space
        "\u200b": "",       # Zero-width space
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return text


def _normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs; normalise line endings; limit blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Limit consecutive blank lines to two
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _remove_headers_footers(text: str) -> str:
    """
    Heuristic: remove lines that look like PDF page headers/footers.
    These are very short lines at the beginning/end of blocks OR
    pure page-number lines.
    """
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        # Skip lines that are only a page number
        if re.fullmatch(r"\d{1,4}", stripped):
            continue
        # Skip very short standalone lines that look like artefacts
        if len(stripped) <= 2 and not stripped.isalpha():
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _remove_urls(text: str, placeholder: str = "[URL]") -> str:
    """Replace HTTP/S URLs with a placeholder token."""
    url_pattern = re.compile(
        r"https?://[^\s\)\]\>\"\']+",
        re.IGNORECASE,
    )
    return url_pattern.sub(placeholder, text)


def _normalise_unicode(text: str) -> str:
    """Apply NFC normalisation to ensure consistent character representation."""
    return unicodedata.normalize("NFC", text)


def clean_text(text: str, remove_urls: bool = False) -> str:
    """
    Full cleaning pipeline applied to raw extracted text.

    Args:
        text: Raw text from a document loader.
        remove_urls: If True, replace URLs with [URL] placeholder.

    Returns:
        Cleaned, normalised text.
    """
    text = _normalise_unicode(text)
    text = _fix_encoding_artefacts(text)
    text = _remove_headers_footers(text)
    if remove_urls:
        text = _remove_urls(text)
    text = _normalise_whitespace(text)
    return text


def clean_document(doc: RawDocument, remove_urls: bool = False) -> RawDocument:
    """
    Return a new RawDocument with cleaned text.
    Preserves the original source_path and metadata.
    """
    original_len = len(doc.raw_text)
    cleaned = clean_text(doc.raw_text, remove_urls=remove_urls)
    final_len = len(cleaned)

    logger.debug(
        f"Cleaned {doc.metadata.get('file_name', doc.source_path)}: "
        f"{original_len} → {final_len} chars ({100*(1-final_len/max(original_len,1)):.1f}% reduction)"
    )

    # Return a new RawDocument rather than mutating in place
    return RawDocument(
        source_path=doc.source_path,
        file_type=doc.file_type,
        raw_text=cleaned,
        metadata={**doc.metadata, "cleaned": True, "original_length": original_len},
    )
