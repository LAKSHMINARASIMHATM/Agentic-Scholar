"""
AgenticScholar — Retriever Agent Node
Runs hybrid retrieval (BM25 + Dense + RRF + Cross-Encoder) for each
reformulated query and aggregates all passage results.
"""
from __future__ import annotations

import time

from app.models.agent_state import AgentState, TraceStep
from app.retrieval.hybrid_retriever import HybridRetriever
from app.utils.logger import logger

# Singleton retriever (models loaded once)
_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def retriever_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Run hybrid retrieval for each reformulated query.
    Aggregates all raw passages; de-duplication happens in EvidenceFusion.
    """
    t0 = time.perf_counter()
    queries = state.get("reformulated_queries") or state.get("sub_questions") or [state["query"]]
    retriever = _get_retriever()

    logger.info(f"[Retriever] Running hybrid retrieval for {len(queries)} queries")

    all_passages: list[dict] = []
    seen_chunk_ids: set[str] = set()

    for q in queries:
        try:
            response = retriever.retrieve(q, top_k=5)
            for r in response.results:
                if r.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(r.chunk_id)
                    all_passages.append(r.model_dump())
            logger.info(f"  Query '{q[:50]}' -> {len(response.results)} passages")
        except Exception as e:
            logger.warning(f"  Retrieval error for '{q}': {e}")

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(f"[Retriever] Total unique passages: {len(all_passages)} in {elapsed:.0f}ms")

    trace = TraceStep(
        agent="Retriever",
        action="hybrid_retrieval",
        input_summary=f"{len(queries)} queries",
        output_summary=f"Retrieved {len(all_passages)} unique passages",
        duration_ms=elapsed,
    )

    existing_trace = state.get("reasoning_trace", [])
    return {
        **state,
        "raw_passages": all_passages,
        "reasoning_trace": existing_trace + [trace.model_dump()],
    }
