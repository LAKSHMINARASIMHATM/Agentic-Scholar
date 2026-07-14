"""
AgenticScholar — Preprocessor
Cleans raw arXiv paper text and chunks it into passages
suitable for dense embedding and BM25 indexing.
"""
from __future__ import annotations

import re
import hashlib
from app.models.paper import ArxivPaper, PaperChunk
from app.utils.logger import logger

# Max characters per chunk (approx 400–500 tokens for bge-small)
CHUNK_MAX_CHARS = 1800
CHUNK_OVERLAP_CHARS = 200


def _clean_text(text: str) -> str:
    """Remove LaTeX artifacts, extra whitespace, and special chars."""
    # Remove LaTeX math blocks
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)
    text = re.sub(r"\$.*?\$", " ", text)
    # Remove LaTeX commands
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    # Remove URLs
    text = re.sub(r"https?://\S+", " ", text)
    # Remove special unicode characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _chunk_text(text: str, max_chars: int = CHUNK_MAX_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """
    Split text into overlapping chunks.
    For abstracts (typically < 2000 chars) this usually returns a single chunk.
    """
    # Safety: truncate extremely long texts (shouldn't happen with abstracts)
    if len(text) > 50_000:
        text = text[:50_000]

    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    max_iterations = (len(text) // (max_chars - overlap)) + 10  # safety cap
    iteration = 0

    while start < len(text) and iteration < max_iterations:
        iteration += 1
        end = min(start + max_chars, len(text))
        chunk = text[start:end]

        # Try to break at sentence boundary
        last_period = chunk.rfind(". ")
        if last_period > max_chars // 2:
            chunk = chunk[:last_period + 1]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        # Advance by at least 1 char to prevent infinite loop
        step = max(len(chunk) - overlap, 1)
        start += step

    return [c for c in chunks if len(c) > 50]


def papers_to_chunks(papers: list[ArxivPaper]) -> list[PaperChunk]:
    """
    Convert a list of ArxivPaper objects into PaperChunk objects
    ready for indexing.
    """
    chunks: list[PaperChunk] = []
    seen_chunk_ids: set[str] = set()

    for paper in papers:
        # Build the full text: title + abstract gives best retrieval signal
        full_text = f"{paper.title}. {paper.abstract}"
        cleaned = _clean_text(full_text)

        if not cleaned:
            logger.debug(f"Empty text after cleaning for {paper.arxiv_id}, skipping.")
            continue

        text_chunks = _chunk_text(cleaned)

        for i, chunk_text in enumerate(text_chunks):
            # Stable deterministic chunk ID
            raw_id = f"{paper.arxiv_id}_{i}"
            chunk_id = hashlib.md5(raw_id.encode()).hexdigest()[:12]

            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            chunks.append(PaperChunk(
                chunk_id=chunk_id,
                arxiv_id=paper.arxiv_id,
                title=paper.title,
                authors=paper.authors,
                year=paper.year,
                pdf_url=paper.pdf_url,
                text=chunk_text,
                chunk_index=i,
                categories=paper.categories,
            ))

    logger.info(f"Preprocessed {len(papers)} papers → {len(chunks)} chunks.")
    return chunks
