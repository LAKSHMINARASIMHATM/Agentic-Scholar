"""
AgenticScholar — Planner Agent
Decomposes a complex research question into 2–4 focused sub-questions.
Each sub-question targets a distinct aspect of the original query to
maximise retrieval coverage.
"""
from __future__ import annotations

import time
import re

from app.models.agent_state import AgentState, TraceStep
from app.llm.groq_client import llm_call
from app.utils.logger import logger

SYSTEM_PROMPT = """You are a scientific research planning assistant.
Your task is to decompose a complex research question into 2-4 focused sub-questions.

Rules:
- Each sub-question must be self-contained and searchable independently.
- Cover different aspects: definitions, comparisons, methods, evaluations, limitations.
- Be specific and use academic language.
- Output ONLY the sub-questions, one per line, numbered like: 1. <question>
- Do NOT include any explanation or preamble."""


def planner_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Decompose the main query into sub-questions.
    """
    t0 = time.perf_counter()
    query = state["query"]
    logger.info(f"[Planner] Decomposing: '{query}'")

    user_prompt = f"""Research Question: {query}

Decompose this into 2-4 focused sub-questions for literature retrieval."""

    try:
        response = llm_call(SYSTEM_PROMPT, user_prompt)
        sub_questions = _parse_sub_questions(response)

        # Fallback: if parsing fails, use query itself
        if not sub_questions:
            sub_questions = [query]

        logger.info(f"[Planner] Generated {len(sub_questions)} sub-questions:")
        for i, q in enumerate(sub_questions, 1):
            logger.info(f"  {i}. {q}")

        elapsed = (time.perf_counter() - t0) * 1000
        trace = TraceStep(
            agent="Planner",
            action="query_decomposition",
            input_summary=query,
            output_summary=f"Generated {len(sub_questions)} sub-questions",
            duration_ms=elapsed,
        )

        existing_trace = state.get("reasoning_trace", [])
        return {
            **state,
            "sub_questions": sub_questions,
            "reasoning_trace": existing_trace + [trace.model_dump()],
            "error": None,
        }

    except Exception as e:
        logger.error(f"[Planner] Error: {e}")
        return {**state, "sub_questions": [query], "error": str(e)}


def _parse_sub_questions(text: str) -> list[str]:
    """Extract numbered sub-questions from LLM output."""
    lines = text.strip().split("\n")
    questions: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Match "1. question" or "1) question" or "- question"
        cleaned = re.sub(r"^[\d]+[.)]\s*", "", line)
        cleaned = re.sub(r"^[-*]\s*", "", cleaned)
        cleaned = cleaned.strip()
        if len(cleaned) > 10:
            questions.append(cleaned)
    return questions[:4]  # Cap at 4 sub-questions
