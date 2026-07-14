"""
AgenticScholar — arXiv Fetcher
Fetches papers from the arXiv API for predefined research topics
and saves them as JSONL to the papers directory.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import arxiv

from app.models.paper import ArxivPaper
from app.utils.config import get_settings
from app.utils.logger import logger

# ── Default topics covering RAG, multi-agent, retrieval research ──────────────
DEFAULT_TOPICS: list[str] = [
    "Retrieval Augmented Generation hallucination",
    "multi-agent large language models",
    "dense retrieval transformers",
    "chain of thought reasoning LLM",
    "knowledge graph question answering",
]


def fetch_papers(
    topics: list[str] | None = None,
    max_per_topic: int | None = None,
    output_path: Path | None = None,
) -> list[ArxivPaper]:
    """
    Fetch papers from arXiv for each topic query.

    Args:
        topics: List of search query strings. Defaults to DEFAULT_TOPICS.
        max_per_topic: Max papers per topic. Reads from settings if None.
        output_path: JSONL file path. Defaults to settings.papers_dir/corpus.jsonl.

    Returns:
        List of all fetched ArxivPaper objects.
    """
    settings = get_settings()
    topics = topics or DEFAULT_TOPICS
    max_per_topic = max_per_topic or settings.max_papers_per_topic

    output_path = output_path or Path(settings.papers_dir) / "corpus.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    client = arxiv.Client(
        page_size=50,
        delay_seconds=1.0,
        num_retries=3,
    )

    all_papers: list[ArxivPaper] = []
    seen_ids: set[str] = set()

    # Load already-fetched IDs to allow incremental runs
    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    seen_ids.add(data["arxiv_id"])
                except Exception:
                    pass
        logger.info(f"Resuming — {len(seen_ids)} papers already in corpus.")

    with open(output_path, "a", encoding="utf-8") as out_file:
        for topic in topics:
            logger.info(f"Fetching up to {max_per_topic} papers for: '{topic}'")
            count = 0

            search = arxiv.Search(
                query=topic,
                max_results=max_per_topic,
                sort_by=arxiv.SortCriterion.Relevance,
            )

            try:
                for result in client.results(search):
                    arxiv_id = result.entry_id.split("/")[-1].split("v")[0]

                    if arxiv_id in seen_ids:
                        continue

                    paper = ArxivPaper(
                        arxiv_id=arxiv_id,
                        title=result.title.strip(),
                        authors=[a.name for a in result.authors],
                        abstract=result.summary.strip().replace("\n", " "),
                        categories=result.categories,
                        year=result.published.year,
                        published=result.published.isoformat(),
                        pdf_url=result.pdf_url or "",
                        entry_url=result.entry_id,
                    )

                    out_file.write(paper.model_dump_json() + "\n")
                    out_file.flush()
                    seen_ids.add(arxiv_id)
                    all_papers.append(paper)
                    count += 1

            except Exception as e:
                logger.warning(f"Error fetching topic '{topic}': {e}")

            logger.info(f"  → Fetched {count} new papers for '{topic}'")
            time.sleep(0.5)  # Polite delay between topics

    logger.info(f"Total papers in corpus: {len(seen_ids)}")
    return all_papers


def load_corpus(papers_dir: Path | None = None) -> list[ArxivPaper]:
    """Load all papers from the JSONL corpus file."""
    settings = get_settings()
    corpus_path = (papers_dir or Path(settings.papers_dir)) / "corpus.jsonl"

    if not corpus_path.exists():
        logger.warning(f"Corpus not found at {corpus_path}. Run ingestion first.")
        return []

    papers: list[ArxivPaper] = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    papers.append(ArxivPaper.model_validate_json(line))
                except Exception as e:
                    logger.debug(f"Skipping malformed line: {e}")
    logger.info(f"Loaded {len(papers)} papers from corpus.")
    return papers
