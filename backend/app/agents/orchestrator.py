"""
AgenticScholar — LangGraph Orchestrator
Wires all agent nodes into a directed state graph.

Execution flow:
  START
    → planner          (query decomposition)
    → reformulator     (query improvement)
    → retriever        (hybrid retrieval)
    → evidence_fusion  (dedup + rank)
    → reviewer         (LLM answer draft)
    → citation_verifier (NLI claim checking)
  END

The final state contains:
  - final_answer: verified answer with [N] citations
  - reasoning_trace: list of TraceStep for explainability
  - verified_claims: per-claim NLI verdicts
  - fused_evidence: source papers with metadata
  - confidence_score: overall answer confidence
"""
from __future__ import annotations

import uuid
import time
from typing import Any

from langgraph.graph import StateGraph, START, END

from app.models.agent_state import AgentState
from app.agents.planner import planner_node
from app.agents.reformulator import reformulator_node
from app.agents.retriever_agent import retriever_node
from app.agents.evidence_fusion import evidence_fusion_node
from app.agents.reviewer import reviewer_node
from app.agents.citation_verifier import citation_verifier_node
from app.utils.logger import logger


def build_graph() -> Any:
    """Construct and compile the LangGraph agent pipeline."""
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("planner", planner_node)
    builder.add_node("reformulator", reformulator_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("evidence_fusion", evidence_fusion_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("citation_verifier", citation_verifier_node)

    # Define edges (linear pipeline)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "reformulator")
    builder.add_edge("reformulator", "retriever")
    builder.add_edge("retriever", "evidence_fusion")
    builder.add_edge("evidence_fusion", "reviewer")
    builder.add_edge("reviewer", "citation_verifier")
    builder.add_edge("citation_verifier", END)

    return builder.compile()


# Singleton compiled graph
_graph = None


def get_graph() -> Any:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_pipeline(query: str, session_id: str | None = None) -> AgentState:
    """
    Run the full multi-agent pipeline for a research query.

    Args:
        query: The research question.
        session_id: Optional session identifier for tracing.

    Returns:
        Final AgentState with answer, citations, trace, and confidence.
    """
    session_id = session_id or str(uuid.uuid4())[:8]
    logger.info("=" * 60)
    logger.info(f"[Pipeline] Session {session_id} | Query: '{query}'")
    logger.info("=" * 60)

    t0 = time.perf_counter()

    initial_state: AgentState = {
        "query": query,
        "session_id": session_id,
        "sub_questions": [],
        "reformulated_queries": [],
        "raw_passages": [],
        "fused_evidence": [],
        "draft_answer": "",
        "verified_claims": [],
        "final_answer": "",
        "confidence_score": 0.0,
        "reasoning_trace": [],
        "error": None,
    }

    graph = get_graph()
    final_state: AgentState = graph.invoke(initial_state)

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("=" * 60)
    logger.info(f"[Pipeline] Complete in {elapsed:.0f}ms | Confidence: {final_state.get('confidence_score', 0):.2f}")
    logger.info("=" * 60)

    return final_state
