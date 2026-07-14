"""
AgenticScholar — Evidence Fusion Agent
Deduplicates, re-ranks, and scores retrieved passages into a clean
evidence set ready for citation verification and answer generation.

Strategy:
  1. Deduplicate by chunk_id (already done in retriever, but re-verified).
  2. Re-score using a composite: 0.7*retrieval_score + 0.3*recency_bonus.
  3. Assign 1-based evidence_index for citation markers ([cite:1], [cite:2], ...).
  4. Return top-N evidence items.
"""
from __future__ import annotations

import time
from datetime import datetime

from app.models.agent_state import AgentState, Evidence, TraceStep
from app.utils.logger import logger

MAX_EVIDENCE = 8          # Maximum evidence items passed to reviewer
RECENCY_WEIGHT = 0.3      # Weight given to publication year in scoring
SCORE_WEIGHT = 0.7        # Weight given to retrieval score
CURRENT_YEAR = datetime.now().year


def _recency_bonus(year: int) -> float:
    """Papers published recently score higher (normalised 0–1)."""
    age = max(0, CURRENT_YEAR - year)
    # Exponential decay: recent papers (age=0) → 1.0, 10yr old → ~0.37
    import math
    return math.exp(-age / 10.0)


def evidence_fusion_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Fuse raw passages into a ranked evidence set.
    """
    t0 = time.perf_counter()
    raw_passages = state.get("raw_passages", [])

    if not raw_passages:
        logger.warning("[EvidenceFusion] No passages to fuse.")
        return {**state, "fused_evidence": []}

    logger.info(f"[EvidenceFusion] Fusing {len(raw_passages)} raw passages")

    # Deduplicate by chunk_id
    seen: set[str] = set()
    unique: list[dict] = []
    for p in raw_passages:
        if p["chunk_id"] not in seen:
            seen.add(p["chunk_id"])
            unique.append(p)

    # Compute composite score
    scored: list[tuple[float, dict]] = []
    for p in unique:
        raw_score = float(p.get("score", 0.0))
        # Normalise raw score to [0, 1] range (cross-encoder can be negative)
        norm_score = max(0.0, min(1.0, (raw_score + 10) / 20))
        recency = _recency_bonus(p.get("year", 2020))
        composite = SCORE_WEIGHT * norm_score + RECENCY_WEIGHT * recency
        scored.append((composite, p))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Build Evidence objects with 1-based index
    fused: list[dict] = []
    for idx, (score, p) in enumerate(scored[:MAX_EVIDENCE], start=1):
        evidence = Evidence(
            chunk_id=p["chunk_id"],
            arxiv_id=p["arxiv_id"],
            title=p["title"],
            authors=p.get("authors", []),
            year=p.get("year", 0),
            pdf_url=p.get("pdf_url", ""),
            text=p["text"],
            score=score,
            evidence_index=idx,
        )
        fused.append(evidence.model_dump())

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        f"[EvidenceFusion] {len(unique)} unique → {len(fused)} evidence items in {elapsed:.0f}ms"
    )
    if fused:
        logger.info(f"  Top evidence: '{fused[0]['title'][:60]}' (score={fused[0]['score']:.3f})")

    trace = TraceStep(
        agent="EvidenceFusion",
        action="deduplicate_and_rank",
        input_summary=f"{len(raw_passages)} raw passages",
        output_summary=f"{len(fused)} ranked evidence items",
        duration_ms=elapsed,
    )

    existing_trace = state.get("reasoning_trace", [])
    return {
        **state,
        "fused_evidence": fused,
        "reasoning_trace": existing_trace + [trace.model_dump()],
    }
