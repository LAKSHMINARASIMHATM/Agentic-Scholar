"""
AgenticScholar — Retrieval Test Script
Verifies retrieval quality by running benchmark queries
across BM25, Dense, and Hybrid methods.

Usage:
    cd backend
    python scripts/test_retrieval.py
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.makedirs("logs", exist_ok=True)

from app.retrieval.hybrid_retriever import HybridRetriever
from app.utils.logger import logger

# Benchmark Queries
TEST_QUERIES = [
    "How do RAG systems reduce hallucination in LLMs?",
    "What are the main approaches to multi-agent coordination?",
    "Compare dense retrieval and sparse retrieval for scientific QA",
]


def print_results_table(method: str, results: list, query: str) -> None:
    print(f"\n{'─' * 70}")
    print(f"  Method: {method.upper():<10}  Query: {query[:55]}...")
    print(f"{'─' * 70}")
    for i, r in enumerate(results[:5], 1):
        title_short = r.title[:55] + "..." if len(r.title) > 55 else r.title
        print(f"  [{i}] {title_short}")
        print(f"       arxiv:{r.arxiv_id}  year:{r.year}  score:{r.score:.4f}")
    print()


def main():
    retriever = HybridRetriever()

    print("\n" + "=" * 70)
    print("  AgenticScholar -- Retrieval Quality Test")
    print("=" * 70)

    for query in TEST_QUERIES:
        print(f"\n[QUERY] {query}")

        # BM25 only
        sparse_results = retriever.retrieve_sparse_only(query, top_k=5)
        print_results_table("BM25", sparse_results, query)

        # Dense only
        dense_results = retriever.retrieve_dense_only(query, top_k=5)
        print_results_table("Dense", dense_results, query)

        # Hybrid (RRF + Reranker)
        hybrid_response = retriever.retrieve(query, top_k=5)
        print_results_table("Hybrid", hybrid_response.results, query)
        print(f"  [TIME]  Hybrid retrieval time: {hybrid_response.retrieval_time_ms:.1f}ms")
        print(f"  [POOL]  Total candidates before reranking: {hybrid_response.total_candidates}")

    print("\n" + "=" * 70)
    print("  Retrieval test complete.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
