"""
AgenticScholar — Retrieval Data Models
Pydantic schemas for retrieval results passed between agents.
"""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class RetrievalResult(BaseModel):
    """A single retrieved passage with provenance metadata."""
    chunk_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    pdf_url: str
    text: str
    score: float = Field(..., description="Final score after re-ranking")
    retrieval_method: str = Field(
        default="hybrid",
        description="'dense' | 'sparse' | 'hybrid' | 'reranked'"
    )
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: Optional[float] = None


class RetrievalResponse(BaseModel):
    """Full response from the hybrid retrieval pipeline."""
    query: str
    results: list[RetrievalResult]
    total_candidates: int
    retrieval_time_ms: float
