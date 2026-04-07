"""
scripts/ingest_documents.py
CLI tool for bulk-ingesting documents from a directory into the vector store.

Usage:
    python scripts/ingest_documents.py --dir data/raw
    python scripts/ingest_documents.py --dir data/sample --chunk-size 256
    python scripts/ingest_documents.py --file path/to/doc.pdf
"""

import argparse
import sys
from pathlib import Path

# Add project root to path so imports work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.logging_config import setup_logging, get_logger
from config.settings import get_settings
from embeddings.embedder import Embedder
from ingestion.pipeline import IngestionPipeline
from vectorstore import get_vector_store

settings = get_settings()
setup_logging(settings.LOG_LEVEL)
logger = get_logger("ingest_documents")


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dir", type=str, help="Directory of documents to ingest recursively")
    source.add_argument("--file", type=str, help="Single file to ingest")
    parser.add_argument("--chunk-size", type=int, default=settings.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=settings.CHUNK_OVERLAP)
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse and chunk without writing to vector store")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Ingestion ─────────────────────────────────────────────────────────────
    pipeline = IngestionPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if args.file:
        path = Path(args.file)
        if not path.exists():
            logger.error(f"File not found: {path}")
            sys.exit(1)
        chunks = pipeline.ingest_file(path)
    else:
        path = Path(args.dir)
        if not path.is_dir():
            logger.error(f"Directory not found: {path}")
            sys.exit(1)
        chunks = pipeline.ingest_directory(path)

    if not chunks:
        logger.warning("No chunks produced. Check that files are supported and non-empty.")
        sys.exit(0)

    logger.info(f"Produced {len(chunks)} chunks")

    if args.dry_run:
        logger.info("Dry run — skipping vector store write")
        for i, c in enumerate(chunks[:3]):
            logger.info(f"  Chunk {i}: {c.chunk_id!r} — {c.text[:80]!r}...")
        return

    # ── Embedding ────────────────────────────────────────────────────────────
    logger.info("Generating embeddings...")
    embedder = Embedder()
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(texts)
    logger.info(f"Embeddings shape: {embeddings.shape}")

    # ── Store ─────────────────────────────────────────────────────────────────
    logger.info(f"Writing to {settings.VECTOR_STORE_TYPE} vector store...")
    store = get_vector_store()

    chunk_ids = [c.chunk_id for c in chunks]
    metadatas = [
        {**c.metadata, "source_path": c.source_path, "file_name": c.metadata.get("file_name", "")}
        for c in chunks
    ]

    store.add_documents(chunk_ids, texts, embeddings, metadatas)
    store.save()

    logger.info(f"Done. Vector store now contains {store.count()} vectors.")


if __name__ == "__main__":
    main()
