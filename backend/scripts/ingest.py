"""
AgenticScholar — Ingestion Script
CLI tool to fetch papers from arXiv and build retrieval indices.

Usage:
    cd backend
    python scripts/ingest.py
    python scripts/ingest.py --topics "RAG hallucination" "multi-agent LLM" --max-results 30
    python scripts/ingest.py --skip-fetch   # only re-index existing corpus
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

# Add backend root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.arxiv_fetcher import fetch_papers, load_corpus
from app.ingestion.preprocessor import papers_to_chunks
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.sparse_retriever import SparseRetriever
from app.utils.logger import logger
from app.utils.config import get_settings

import os
os.makedirs("logs", exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="AgenticScholar — Ingest arXiv papers and build retrieval indices"
    )
    parser.add_argument(
        "--topics",
        nargs="+",
        default=None,
        help="Space-separated list of arXiv search topics",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="Max papers per topic (default from .env)",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip arXiv fetching; re-index existing corpus only",
    )
    args = parser.parse_args()

    settings = get_settings()

    # ── Step 1: Fetch papers ─────────────────────────────────────────────────
    if not args.skip_fetch:
        logger.info("=" * 60)
        logger.info("STEP 1/3 — Fetching papers from arXiv")
        logger.info("=" * 60)
        fetch_papers(
            topics=args.topics,
            max_per_topic=args.max_results,
        )
    else:
        logger.info("Skipping arXiv fetch (--skip-fetch)")

    # ── Step 2: Load & preprocess ────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2/3 — Loading corpus and building chunks")
    logger.info("=" * 60)

    papers = load_corpus()
    if not papers:
        logger.error("No papers found. Run without --skip-fetch first.")
        sys.exit(1)

    chunks = papers_to_chunks(papers)

    # ── Step 3: Build indices ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3/3 — Building ChromaDB and BM25 indices")
    logger.info("=" * 60)

    # Dense index
    dense = DenseRetriever()
    dense.index_documents(chunks)

    # Sparse index
    sparse = SparseRetriever()
    sparse.index_documents(chunks)

    # ── Summary ────────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("✅ Ingestion Complete!")
    logger.info(f"   Papers: {len(papers)}")
    logger.info(f"   Chunks: {len(chunks)}")
    logger.info(f"   ChromaDB: {dense.document_count} vectors")
    logger.info(f"   BM25 index: {settings.bm25_index_path}")
    logger.info("=" * 60)
    logger.info("Run 'python scripts/test_retrieval.py' to verify retrieval quality.")


if __name__ == "__main__":
    main()
