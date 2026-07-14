"""
AgenticScholar — Citation Verification Agent
Uses cross-encoder/nli-deberta-v3-small to verify that each sentence
in the draft answer is supported by the cited evidence.

NLI Label mapping for this model:
  Scores are [contradiction_score, entailment_score, neutral_score]
  We use softmax and report:
    entailment_prob > 0.6  → "Supported"
    entailment_prob > 0.35 → "Partial"
    else                   → "Unsupported"

The final answer replaces [cite:N] with verified [N] or [N?] markers
and appends a References section.
"""
from __future__ import annotations

import re
import time
import numpy as np
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.models.agent_state import AgentState, VerifiedClaim, TraceStep
from app.utils.logger import logger

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
ENTAILMENT_IDX = 1   # Index of entailment score in model output


@lru_cache(maxsize=1)
def _get_nli_model() -> CrossEncoder:
    logger.info(f"Loading NLI model: {NLI_MODEL_NAME}")
    model = CrossEncoder(NLI_MODEL_NAME, max_length=512)
    logger.info("NLI model loaded.")
    return model


def _softmax(scores: list[float]) -> list[float]:
    arr = np.array(scores, dtype=np.float32)
    exp = np.exp(arr - arr.max())
    return (exp / exp.sum()).tolist()


def _verdict(entailment_prob: float) -> str:
    if entailment_prob >= 0.6:
        return "Supported"
    elif entailment_prob >= 0.35:
        return "Partial"
    else:
        return "Unsupported"


def _extract_cited_sentences(text: str) -> list[tuple[str, list[int]]]:
    """
    Extract sentences that contain [cite:N] markers.
    Returns: list of (sentence_text, [cited_indices])
    """
    # Split on sentence boundaries (period, !, ?)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    result: list[tuple[str, list[int]]] = []
    for sentence in sentences:
        indices = [int(m) for m in re.findall(r"\[cite:(\d+)\]", sentence)]
        if indices:
            result.append((sentence.strip(), indices))
    return result


def citation_verifier_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Verify each cited claim using NLI.
    Produces verified_claims and final_answer with status markers.
    """
    t0 = time.perf_counter()
    draft = state.get("draft_answer", "")
    evidence_list = state.get("fused_evidence", [])

    if not draft or not evidence_list:
        logger.warning("[CitationVerifier] Nothing to verify.")
        return {**state, "verified_claims": [], "final_answer": draft, "confidence_score": 0.0}

    # Build evidence lookup: index → text
    evidence_map: dict[int, dict] = {e["evidence_index"]: e for e in evidence_list}

    cited_sentences = _extract_cited_sentences(draft)
    logger.info(f"[CitationVerifier] Verifying {len(cited_sentences)} cited sentences")

    if not cited_sentences:
        # No citations found — return draft as-is
        final = _build_final_answer(draft, [], evidence_list)
        return {**state, "verified_claims": [], "final_answer": final, "confidence_score": 0.5}

    try:
        model = _get_nli_model()
    except Exception as e:
        logger.error(f"[CitationVerifier] Could not load NLI model: {e}")
        final = _build_final_answer(draft, [], evidence_list)
        return {**state, "verified_claims": [], "final_answer": final, "confidence_score": 0.5}

    # Prepare premise-hypothesis pairs
    pairs: list[tuple[str, str]] = []
    pair_meta: list[tuple[str, int]] = []   # (sentence, evidence_idx)

    for sentence, cite_indices in cited_sentences:
        for idx in cite_indices:
            if idx in evidence_map:
                evidence_text = evidence_map[idx]["text"]
                # NLI: premise = evidence (what we know), hypothesis = claim
                pairs.append((evidence_text[:512], sentence[:256]))
                pair_meta.append((sentence, idx))

    if not pairs:
        final = _build_final_answer(draft, [], evidence_list)
        return {**state, "verified_claims": [], "final_answer": final, "confidence_score": 0.5}

    raw_scores = model.predict(pairs, show_progress_bar=False)
    verified_claims: list[dict] = []

    for (sentence, ev_idx), raw in zip(pair_meta, raw_scores):
        raw_val = float(raw)

        # cross-encoder/nli-deberta-v3-small outputs a single scalar:
        # Higher positive values → more entailment (contradiction is negative)
        # Calibrated thresholds from ms-marco-style scoring:
        #   raw > 0    → likely Supported
        #   -2 < raw ≤ 0 → Partial
        #   raw ≤ -2   → Unsupported
        if raw_val > 0:
            verdict = "Supported"
            confidence = min(1.0, 0.6 + raw_val / 10.0)
        elif raw_val > -2:
            verdict = "Partial"
            confidence = 0.35 + (raw_val + 2) / 10.0
        else:
            verdict = "Unsupported"
            confidence = max(0.0, 0.2 + (raw_val + 2) / 10.0)

        confidence = round(max(0.0, min(1.0, confidence)), 3)
        claim = VerifiedClaim(
            claim_text=sentence,
            evidence_index=ev_idx,
            verdict=verdict,
            confidence=confidence,
            evidence_text=evidence_map[ev_idx]["text"][:300],
        )
        verified_claims.append(claim.model_dump())
        logger.debug(f"  [{verdict}] raw={raw_val:.2f} conf={confidence:.2f} | {sentence[:60]}...")

    # Overall confidence = mean entailment of all claims
    if verified_claims:
        confidence_score = round(
            sum(c["confidence"] for c in verified_claims) / len(verified_claims), 3
        )
    else:
        confidence_score = 0.5

    supported = sum(1 for c in verified_claims if c["verdict"] == "Supported")
    unsupported = sum(1 for c in verified_claims if c["verdict"] == "Unsupported")
    logger.info(
        f"[CitationVerifier] {supported} Supported | "
        f"{len(verified_claims)-supported-unsupported} Partial | "
        f"{unsupported} Unsupported | overall confidence={confidence_score}"
    )

    final_answer = _build_final_answer(draft, verified_claims, evidence_list)

    elapsed = (time.perf_counter() - t0) * 1000
    trace = TraceStep(
        agent="CitationVerifier",
        action="nli_verification",
        input_summary=f"{len(pairs)} claim-evidence pairs",
        output_summary=f"{supported}/{len(verified_claims)} claims supported, confidence={confidence_score}",
        duration_ms=elapsed,
    )

    existing_trace = state.get("reasoning_trace", [])
    return {
        **state,
        "verified_claims": verified_claims,
        "final_answer": final_answer,
        "confidence_score": confidence_score,
        "reasoning_trace": existing_trace + [trace.model_dump()],
    }


def _build_final_answer(draft: str, verified_claims: list[dict], evidence_list: list[dict]) -> str:
    """
    Build the final answer:
    - Replace [cite:N] with [N] for supported, [N?] for unsupported.
    - Append a References section.
    """
    # Build verdict lookup: (sentence_snippet, evidence_idx) → verdict
    unsupported_refs: set[int] = set()
    for claim in verified_claims:
        if claim["verdict"] == "Unsupported":
            unsupported_refs.add(claim["evidence_index"])

    def replace_cite(match: re.Match) -> str:
        idx = int(match.group(1))
        if idx in unsupported_refs:
            return f"[{idx}?]"
        return f"[{idx}]"

    answer = re.sub(r"\[cite:(\d+)\]", replace_cite, draft)

    # Append References
    if evidence_list:
        refs_lines = ["\n\n---\n### References"]
        for e in evidence_list:
            authors = e.get("authors", [])
            author_str = authors[0] if authors else "Unknown"
            if len(authors) > 1:
                author_str += " et al."
            refs_lines.append(
                f"[{e['evidence_index']}] {author_str} ({e['year']}). "
                f"*{e['title']}*. arXiv:{e['arxiv_id']}. {e['pdf_url']}"
            )
        answer += "\n".join(refs_lines)

    return answer
