# src/confidence/scorer.py
# Three-signal confidence scoring: grounding overlap, self-consistency, citation density.

import re
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

logger = logging.getLogger(__name__)

# Citation pattern: [S0], [S1] (prompt format) OR legacy [Line12], [chunk_3], [Block_7], etc.
CITATION_RE = re.compile(
    r"\[\s*(?:S\d+|(?:line|chunk|block|blk|log)\s*[\w_-]*\d+)\s*\]",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Individual scorers
# ---------------------------------------------------------------------------

def grounding_overlap_score(response: str, context_docs: List[str]) -> float:
    """Token overlap between response and retrieved context (response as denominator)."""
    if not context_docs or not response.strip():
        return 0.0

    response_tokens = set(response.lower().split())
    context_tokens: set = set()
    for doc in context_docs:
        context_tokens.update(doc.lower().split())

    stop = {"the", "a", "an", "is", "in", "of", "to", "and", "for", "with", "on", "at"}
    response_tokens -= stop
    context_tokens -= stop

    if not response_tokens:
        return 0.0

    intersection = response_tokens & context_tokens
    return len(intersection) / max(len(response_tokens), 1)


def self_consistency_score(response1: str, response2: str, embedder=None) -> float:
    """Cosine similarity of two responses (falls back to Jaccard without embedder)."""
    if not response1.strip() or not response2.strip():
        return 0.0

    if embedder is not None:
        try:
            emb1 = embedder.encode([response1])[0].reshape(1, -1)
            emb2 = embedder.encode([response2])[0].reshape(1, -1)
            sim = cosine_similarity(emb1, emb2)[0][0]
            return float(np.clip(sim, 0.0, 1.0))
        except Exception as e:
            logger.warning(f"Embedding consistency failed: {e}, using Jaccard")

    # Jaccard fallback
    t1 = set(response1.lower().split())
    t2 = set(response2.lower().split())
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / max(len(t1 | t2), 1)


def citation_density_score(response: str, max_expected: int = 5) -> float:
    """Fraction of expected citations present: min(n / max_expected, 1.0)."""
    citations = CITATION_RE.findall(response)
    return min(len(citations) / max(max_expected, 1), 1.0)


# ---------------------------------------------------------------------------
# Composite scorer
# ---------------------------------------------------------------------------

@dataclass
class ConfidenceResult:
    score: float             # Final weighted score [0, 1]
    grounding: float         # Grounding overlap component
    consistency: float       # Self-consistency component
    citation: float          # Citation density component
    weights: Dict[str, float]
    verdict: str             # suggest | review | abstain


class ConfidenceScorer:
    """Weighted composite scorer combining grounding, consistency, and citation signals."""

    def __init__(
        self,
        weight_grounding: float = 0.40,
        weight_consistency: float = 0.35,
        weight_citation: float = 0.25,
        threshold_suggest: float = 0.75,
        threshold_review: float = 0.40,
        embedder=None,                  # sentence-transformers model for consistency
        max_citations_expected: int = 5,
    ):
        total = weight_grounding + weight_consistency + weight_citation
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total:.3f}")

        self.w_grounding = weight_grounding
        self.w_consistency = weight_consistency
        self.w_citation = weight_citation
        self.threshold_suggest = threshold_suggest
        self.threshold_review = threshold_review
        self.embedder = embedder
        self.max_citations = max_citations_expected

    def score(
        self,
        response1: str,
        response2: str,
        context_docs: List[str],
    ) -> ConfidenceResult:
        g = grounding_overlap_score(response1, context_docs)
        c = self_consistency_score(response1, response2, self.embedder)
        d = citation_density_score(response1, self.max_citations)

        final = (
            self.w_grounding * g
            + self.w_consistency * c
            + self.w_citation * d
        )
        final = float(np.clip(final, 0.0, 1.0))

        verdict = self._policy(final)

        return ConfidenceResult(
            score=final,
            grounding=g,
            consistency=c,
            citation=d,
            weights={
                "grounding": self.w_grounding,
                "consistency": self.w_consistency,
                "citation": self.w_citation,
            },
            verdict=verdict,
        )

    def _policy(self, score: float) -> str:
        if score >= self.threshold_suggest:
            return "suggest"
        elif score >= self.threshold_review:
            return "review"
        else:
            return "abstain"

    def explain(self, result: ConfidenceResult) -> str:
        return (
            f"Confidence: {result.score:.3f} [{result.verdict.upper()}]\n"
            f"  Grounding overlap : {result.grounding:.3f} (w={result.weights['grounding']})\n"
            f"  Self-consistency  : {result.consistency:.3f} (w={result.weights['consistency']})\n"
            f"  Citation density  : {result.citation:.3f} (w={result.weights['citation']})\n"
        )
