"""
AgenticScholar — Cross-Encoder Re-ranker
Uses ms-marco-MiniLM-L-6-v2 to re-score query-passage pairs.
This is the final scoring stage that produces the top-K evidence passages.
"""
from __future__ import annotations

from sentence_transformers import CrossEncoder

from app.models.retrieval import RetrievalResult
from app.utils.config import get_settings
from app.utils.logger import logger

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Cross-Encoder re-ranker for final passage scoring.
    Scores each (query, passage) pair with a pointwise relevance score.
    """

    def __init__(self):
        self._model: CrossEncoder | None = None

    def _load_model(self) -> CrossEncoder:
        if self._model is None:
            logger.info(f"Loading cross-encoder: {RERANKER_MODEL}")
            self._model = CrossEncoder(RERANKER_MODEL, max_length=512)
            logger.info("Cross-encoder loaded.")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Re-rank candidate passages using the cross-encoder.

        Args:
            query: The search query string.
            candidates: RRF-fused candidate list.
            top_k: Number of final results to return. Reads settings if None.

        Returns:
            Top-K results sorted by cross-encoder relevance score.
        """
        if not candidates:
            return []

        settings = get_settings()
        top_k = top_k or settings.top_k_rerank
        model = self._load_model()

        # Build query-passage pairs
        pairs = [(query, c.text) for c in candidates]

        logger.debug(f"Cross-encoder scoring {len(pairs)} candidates...")
        raw_scores = model.predict(pairs, show_progress_bar=False)

        # Attach scores and sort
        scored: list[tuple[float, RetrievalResult]] = []
        for score, result in zip(raw_scores, candidates):
            result.score = float(score)
            result.retrieval_method = "reranked"
            scored.append((float(score), result))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_results = [r for _, r in scored[:top_k]]

        logger.info(
            f"Reranker: {len(candidates)} → {len(top_results)} top passages "
            f"(scores: {scored[0][0]:.3f} → {scored[min(top_k-1, len(scored)-1)][0]:.3f})"
        )
        return top_results
