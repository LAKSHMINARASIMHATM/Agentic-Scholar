"""
AgenticScholar — Hybrid Retriever
Orchestrates Dense → Sparse → RRF → Cross-Encoder pipeline.
This is the single public interface for all retrieval operations.
"""
from __future__ import annotations

import time

from app.models.retrieval import RetrievalResponse, RetrievalResult
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.sparse_retriever import SparseRetriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.utils.config import get_settings
from app.utils.logger import logger


class HybridRetriever:
    """
    Full hybrid retrieval pipeline:
      1. Dense retrieval (ChromaDB + BGE-small)
      2. Sparse retrieval (BM25Plus)
      3. Reciprocal Rank Fusion
      4. Cross-Encoder re-ranking
    """

    def __init__(self):
        self.dense = DenseRetriever()
        self.sparse = SparseRetriever()
        self.reranker = CrossEncoderReranker()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> RetrievalResponse:
        """
        Run the full hybrid retrieval pipeline for a query.

        Args:
            query: Search query string.
            top_k: Final number of results. Reads from settings if None.
            use_reranker: Whether to apply cross-encoder re-ranking.

        Returns:
            RetrievalResponse with ranked passages and timing info.
        """
        settings = get_settings()
        top_k = top_k or settings.top_k_rerank
        start_time = time.perf_counter()

        logger.info(f"Hybrid retrieval for: '{query}'")

        # Step 1: Dense retrieval
        dense_results = self.dense.search(query, top_k=settings.top_k_dense)
        logger.debug(f"Dense: {len(dense_results)} candidates")

        # Step 2: Sparse retrieval
        sparse_results = self.sparse.search(query, top_k=settings.top_k_sparse)
        logger.debug(f"Sparse: {len(sparse_results)} candidates")

        # Step 3: Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            k=settings.rrf_k,
        )
        logger.debug(f"RRF fused: {len(fused)} candidates")

        # Step 4: Cross-Encoder re-ranking
        if use_reranker and fused:
            final_results = self.reranker.rerank(query, fused, top_k=top_k)
        else:
            final_results = fused[:top_k]

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"Retrieval complete: {len(final_results)} results in {elapsed_ms:.1f}ms"
        )

        return RetrievalResponse(
            query=query,
            results=final_results,
            total_candidates=len(fused),
            retrieval_time_ms=elapsed_ms,
        )

    def retrieve_dense_only(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Dense-only retrieval for evaluation comparison."""
        return self.dense.search(query, top_k=top_k)

    def retrieve_sparse_only(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """BM25-only retrieval for evaluation comparison."""
        return self.sparse.search(query, top_k=top_k)
