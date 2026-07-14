"""
AgenticScholar — Agent State Schema
Central TypedDict state passed between all LangGraph nodes.
All agents read from and write back to this shared state object.
"""
from __future__ import annotations

from typing import Optional, TypedDict
from pydantic import BaseModel, Field


# ── Trace step: records what each agent did ────────────────────────────────────

class TraceStep(BaseModel):
    agent: str
    action: str
    input_summary: str
    output_summary: str
    duration_ms: float = 0.0


# ── Evidence: a retrieved passage with metadata ────────────────────────────────

class Evidence(BaseModel):
    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    pdf_url: str
    text: str
    score: float
    evidence_index: int = 0          # 1-based index for [cite:N] in answer


# ── Verified claim: NLI result for each sentence ──────────────────────────────

class VerifiedClaim(BaseModel):
    claim_text: str
    evidence_index: int              # Which evidence it cites
    verdict: str                     # "Supported" | "Partial" | "Unsupported"
    confidence: float                # 0.0 – 1.0
    evidence_text: str = ""          # The supporting passage


# ── Main LangGraph state ────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # Input
    query: str
    session_id: str

    # Planner output
    sub_questions: list[str]

    # Reformulator output
    reformulated_queries: list[str]

    # Retriever output
    raw_passages: list[dict]          # Serialised RetrievalResult dicts

    # Evidence Fusion output
    fused_evidence: list[dict]        # Serialised Evidence dicts

    # Reviewer draft
    draft_answer: str

    # Citation Verifier output
    verified_claims: list[dict]       # Serialised VerifiedClaim dicts
    final_answer: str
    confidence_score: float

    # Explainability
    reasoning_trace: list[dict]       # Serialised TraceStep dicts

    # Error handling
    error: Optional[str]
