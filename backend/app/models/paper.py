"""
AgenticScholar — Paper Data Models
Pydantic schemas for arXiv papers and processed chunks.
"""
from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class ArxivPaper(BaseModel):
    """Raw paper fetched from arXiv API."""
    arxiv_id: str = Field(..., description="arXiv paper ID, e.g. '2310.12345'")
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    year: int
    published: str
    pdf_url: str
    entry_url: str

    model_config = {"populate_by_name": True}


class PaperChunk(BaseModel):
    """A processed text chunk derived from a paper, ready for indexing."""
    chunk_id: str = Field(..., description="Unique ID: arxiv_id + chunk index")
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    pdf_url: str
    text: str = Field(..., description="Chunk text content (abstract or passage)")
    chunk_index: int = 0
    categories: list[str] = Field(default_factory=list)
