"""
AgenticScholar — Multi-Agent Pipeline Test
Runs the full agent pipeline on a hardcoded research query
and prints the complete execution trace.

Usage:
    cd backend
    python scripts/test_agents.py
"""
from __future__ import annotations

import sys
import os
import json
from pathlib import Path

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.makedirs("logs", exist_ok=True)

from app.agents.orchestrator import run_pipeline
from app.utils.logger import logger

# Hardcoded test query
TEST_QUERY = "Compare recent approaches to reducing hallucination in Retrieval-Augmented Generation (RAG) systems."


def print_section(title: str, content: str = "") -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    if content:
        print(content)


def main():
    print_section("AgenticScholar -- Multi-Agent Pipeline Test")
    print(f"  Query: {TEST_QUERY}\n")

    # ── Run pipeline ─────────────────────────────────────────────────────────
    result = run_pipeline(TEST_QUERY)

    # ── Print execution trace ─────────────────────────────────────────────────
    print_section("REASONING TRACE")
    for step in result.get("reasoning_trace", []):
        print(f"\n  [{step['agent']}] {step['action']} ({step['duration_ms']:.0f}ms)")
        print(f"    Input:  {step['input_summary']}")
        print(f"    Output: {step['output_summary']}")

    # ── Sub-questions ─────────────────────────────────────────────────────────
    print_section("PLANNER OUTPUT -- Sub-Questions")
    for i, q in enumerate(result.get("sub_questions", []), 1):
        print(f"  {i}. {q}")

    # ── Reformulated queries ──────────────────────────────────────────────────
    print_section("REFORMULATOR OUTPUT -- Improved Queries")
    for i, q in enumerate(result.get("reformulated_queries", []), 1):
        print(f"  {i}. {q}")

    # ── Retrieved evidence ────────────────────────────────────────────────────
    print_section("EVIDENCE -- Top Fused Papers")
    for e in result.get("fused_evidence", [])[:5]:
        authors = e.get("authors", [])
        author_str = (authors[0] + " et al.") if len(authors) > 1 else (authors[0] if authors else "Unknown")
        print(f"\n  [{e['evidence_index']}] {e['title']}")
        print(f"       {author_str} ({e['year']}) | arXiv:{e['arxiv_id']} | score:{e['score']:.3f}")

    # ── Citation verification ─────────────────────────────────────────────────
    print_section("CITATION VERIFICATION -- Claim Verdicts")
    claims = result.get("verified_claims", [])
    if claims:
        for c in claims[:8]:
            indicator = "[OK]" if c["verdict"] == "Supported" else "[??]" if c["verdict"] == "Partial" else "[NO]"
            print(f"  {indicator} conf={c['confidence']:.2f} | {c['verdict']} | {c['claim_text'][:70]}...")
        print(f"\n  Overall confidence: {result.get('confidence_score', 0):.2f}")
    else:
        print("  No claims verified (no [cite:N] markers found in draft).")

    # ── Final answer ──────────────────────────────────────────────────────────
    print_section("FINAL ANSWER")
    print(result.get("final_answer", "No answer generated."))

    print_section("Pipeline Complete")
    print(f"  Confidence Score: {result.get('confidence_score', 0):.3f}")
    print(f"  Evidence Items:   {len(result.get('fused_evidence', []))}")
    print(f"  Verified Claims:  {len(result.get('verified_claims', []))}")
    print(f"  Trace Steps:      {len(result.get('reasoning_trace', []))}\n")


if __name__ == "__main__":
    main()
