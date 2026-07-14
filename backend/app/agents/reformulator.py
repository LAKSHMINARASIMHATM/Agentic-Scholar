"""
AgenticScholar — Query Reformulation Agent
Rewrites each planner sub-question into a precise academic search query.
Example: "hallucination" → "hallucination mitigation techniques in RAG systems 2023-2025"
"""
from __future__ import annotations

import time

from app.models.agent_state import AgentState, TraceStep
from app.llm.groq_client import llm_call
from app.utils.logger import logger

SYSTEM_PROMPT = """You are a scientific literature search expert.
Rewrite the given question into an optimised academic search query.

Rules:
- Include key technical terms and synonyms.
- Add temporal scope if relevant (e.g., "after 2022").
- Make it suitable for searching arXiv, Semantic Scholar, or Google Scholar.
- Output ONLY the reformulated query, nothing else.
- Keep it under 20 words."""


def reformulator_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Reformulate each sub-question for better retrieval.
    """
    t0 = time.perf_counter()
    sub_questions = state.get("sub_questions", [state["query"]])
    logger.info(f"[Reformulator] Reformulating {len(sub_questions)} sub-questions")

    reformulated: list[str] = []
    for q in sub_questions:
        try:
            result = llm_call(SYSTEM_PROMPT, f"Question: {q}")
            # Clean any surrounding quotes
            result = result.strip().strip('"').strip("'")
            reformulated.append(result)
            logger.info(f"  '{q[:40]}...' -> '{result}'")
        except Exception as e:
            logger.warning(f"[Reformulator] Fallback to original for: {q} | Error: {e}")
            reformulated.append(q)

    elapsed = (time.perf_counter() - t0) * 1000
    trace = TraceStep(
        agent="Reformulator",
        action="query_reformulation",
        input_summary=f"{len(sub_questions)} sub-questions",
        output_summary=f"Reformulated: {reformulated[0][:60]}..." if reformulated else "none",
        duration_ms=elapsed,
    )

    existing_trace = state.get("reasoning_trace", [])
    return {
        **state,
        "reformulated_queries": reformulated,
        "reasoning_trace": existing_trace + [trace.model_dump()],
    }
