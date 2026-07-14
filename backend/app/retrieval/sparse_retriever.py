"""
AgenticScholar — BM25 Sparse Retriever
Uses rank_bm25 (BM25Plus variant) for keyword-based retrieval.
Persists the index as a pickle file for fast reloading.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Plus

from app.models.paper import PaperChunk
from app.models.retrieval import RetrievalResult
from app.utils.config import get_settings
from app.utils.logger import logger


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for BM25."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    # Remove very short tokens
    return [t for t in tokens if len(t) > 1]


class SparseRetriever:
    """
    BM25Plus sparse retriever.
    Builds an in-memory index from PaperChunks and persists to disk.
    """

    def __init__(self):
        settings = get_settings()
        self._index_path = Path(settings.bm25_index_path)
        self._bm25: BM25Plus | None = None
        self._chunks: list[PaperChunk] = []

    def index_documents(self, chunks: list[PaperChunk]) -> None:
        """Build and persist the BM25 index from chunks."""
        if not chunks:
            logger.warning("No chunks provided to SparseRetriever.index_documents()")
            return

        logger.info(f"Building BM25 index over {len(chunks)} chunks...")
        self._chunks = chunks

        tokenized_corpus = [_tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Plus(tokenized_corpus)

        # Persist
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._index_path, "wb") as f:
            pickle.dump({"bm25": self._bm25, "chunks": self._chunks}, f)

        logger.info(f"BM25 index saved to {self._index_path}")

    def load_index(self) -> bool:
        """Load a previously saved BM25 index from disk."""
        if not self._index_path.exists():
            logger.warning(f"BM25 index not found at {self._index_path}")
            return False

        logger.info(f"Loading BM25 index from {self._index_path}...")
        with open(self._index_path, "rb") as f:
            data = pickle.load(f)

        self._bm25 = data["bm25"]
        self._chunks = data["chunks"]
        logger.info(f"BM25 index loaded: {len(self._chunks)} chunks.")
        return True

    def search(self, query: str, top_k: int = 20) -> list[RetrievalResult]:
        """
        Search using BM25Plus scoring.

        Returns:
            List of RetrievalResult sorted by descending BM25 score.
        """
        if self._bm25 is None:
            loaded = self.load_index()
            if not loaded:
                logger.error("BM25 index not available. Run ingestion first.")
                return []

        query_tokens = _tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        # Get top-k indices by score
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: list[RetrievalResult] = []
        for rank, idx in enumerate(top_indices):
            chunk = self._chunks[idx]
            raw_score = float(scores[idx])
            if raw_score <= 0:
                continue
            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    arxiv_id=chunk.arxiv_id,
                    title=chunk.title,
                    authors=chunk.authors,
                    year=chunk.year,
                    pdf_url=chunk.pdf_url,
                    text=chunk.text,
                    score=raw_score,
                    retrieval_method="sparse",
                    sparse_rank=rank + 1,
                )
            )

        return results

    @property
    def is_loaded(self) -> bool:
        return self._bm25 is not None
