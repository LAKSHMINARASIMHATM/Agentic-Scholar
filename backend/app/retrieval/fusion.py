"""
AgenticScholar — Reciprocal Rank Fusion
Merges dense and sparse ranked lists into a single unified ranking.

Formula: RRF(d) = Σ_i  1 / (k + rank_i(d))
where k=60 is a smoothing constant (Cormack et al., 2009).
Higher k → less sensitivity to top ranks. k=60 is empirically optimal.
"""
from __future__ import annotations

from app.models.retrieval import RetrievalResult
from app.utils.logger import logger


def reciprocal_rank_fusion(
    dense_results: list[RetrievalResult],
    sparse_results: list[RetrievalResult],
    k: int = 60,
) -> list[RetrievalResult]:
    """
    Fuse dense and sparse ranked lists using Reciprocal Rank Fusion.

    Args:
        dense_results: Results from dense retriever (ranked by similarity).
        sparse_results: Results from sparse retriever (ranked by BM25 score).
        k: RRF smoothing constant. Default 60 per original paper.

    Returns:
        Merged and re-ranked list of RetrievalResult objects with rrf_score set.
    """
    # Build score accumulator: chunk_id → {rrf_score, result_obj}
    rrf_scores: dict[str, float] = {}
    result_map: dict[str, RetrievalResult] = {}

    # Process dense results
    for rank, result in enumerate(dense_results, start=1):
        rrf_scores[result.chunk_id] = rrf_scores.get(result.chunk_id, 0.0) + 1.0 / (k + rank)
        if result.chunk_id not in result_map:
            result_map[result.chunk_id] = result
        else:
            result_map[result.chunk_id].dense_rank = rank

    # Process sparse results
    for rank, result in enumerate(sparse_results, start=1):
        rrf_scores[result.chunk_id] = rrf_scores.get(result.chunk_id, 0.0) + 1.0 / (k + rank)
        if result.chunk_id not in result_map:
            result_map[result.chunk_id] = result
        else:
            result_map[result.chunk_id].sparse_rank = rank

    # Sort by descending RRF score
    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused: list[RetrievalResult] = []
    for chunk_id in sorted_ids:
        result = result_map[chunk_id]
        result.rrf_score = rrf_scores[chunk_id]
        result.score = rrf_scores[chunk_id]
        result.retrieval_method = "hybrid"
        fused.append(result)

    logger.debug(
        f"RRF fusion: {len(dense_results)} dense + {len(sparse_results)} sparse → {len(fused)} candidates"
    )
    return fused
