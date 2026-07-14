"""
AgenticScholar — Reviewer Agent
Uses the Groq LLM to synthesise the fused evidence into a coherent,
citation-backed answer with inline [cite:N] markers.

The reviewer is instructed to:
  - Ground every factual claim in the provided evidence.
  - Use [cite:N] markers wherever citing evidence item N.
  - Flag uncertainty explicitly rather than fabricate.
  - Produce a structured answer: Summary, Key Findings, Limitations.
"""
from __future__ import annotations

import time

from app.models.agent_state import AgentState, TraceStep
from app.llm.groq_client import llm_call
from app.utils.logger import logger

SYSTEM_PROMPT = """You are a scientific research synthesiser.
You receive a research question and a numbered list of evidence passages from academic papers.

Your task:
1. Write a comprehensive, structured answer to the research question.
2. Every factual claim MUST cite at least one evidence passage using [cite:N] (e.g., [cite:1], [cite:2]).
3. If evidence is insufficient, state "Evidence is limited on this aspect."
4. Structure your answer as:
   ## Summary
   (2-3 sentence overview)

   ## Key Findings
   (Bullet points with inline citations)

   ## Limitations & Gaps
   (What the evidence does NOT address)

5. Do NOT fabricate facts. Only state what is supported by the evidence.
6. Write in clear, academic English."""


def _format_evidence(evidence_list: list[dict]) -> str:
    """Format evidence items for the LLM prompt."""
    lines: list[str] = []
    for e in evidence_list:
        authors = e.get("authors", [])
        author_str = authors[0] if authors else "Unknown"
        if len(authors) > 1:
            author_str += " et al."
        lines.append(
            f"[{e['evidence_index']}] {e['title']}\n"
            f"    Authors: {author_str} ({e['year']}) | arXiv:{e['arxiv_id']}\n"
            f"    Text: {e['text'][:600]}..."
        )
    return "\n\n".join(lines)


def reviewer_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Generate evidence-backed answer with inline citations.
    """
    t0 = time.perf_counter()
    query = state["query"]
    fused_evidence = state.get("fused_evidence", [])

    if not fused_evidence:
        logger.warning("[Reviewer] No evidence available — generating minimal answer.")
        answer = (
            "## Summary\nInsufficient evidence was retrieved to answer this question comprehensively."
            "\n\n## Key Findings\nNo supporting passages found in the current corpus."
            "\n\n## Limitations & Gaps\nExpand the paper corpus or refine the query."
        )
        state_update = {**state, "draft_answer": answer, "final_answer": answer}
        return state_update

    logger.info(f"[Reviewer] Synthesising answer from {len(fused_evidence)} evidence items")

    evidence_text = _format_evidence(fused_evidence)
    user_prompt = f"""Research Question: {query}

Evidence Passages:
{evidence_text}

Write your structured answer now:"""

    try:
        draft = llm_call(SYSTEM_PROMPT, user_prompt)
    except Exception as e:
        logger.error(f"[Reviewer] LLM error: {e}")
        draft = f"Error generating answer: {e}"

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(f"[Reviewer] Draft answer generated in {elapsed:.0f}ms ({len(draft)} chars)")

    trace = TraceStep(
        agent="Reviewer",
        action="answer_synthesis",
        input_summary=f"query + {len(fused_evidence)} evidence items",
        output_summary=f"Draft answer: {len(draft)} chars",
        duration_ms=elapsed,
    )

    existing_trace = state.get("reasoning_trace", [])
    return {
        **state,
        "draft_answer": draft,
        "reasoning_trace": existing_trace + [trace.model_dump()],
    }
