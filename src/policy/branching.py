# src/policy/branching.py
# Routes confidence score to suggest / review / abstain.

from dataclasses import dataclass, field
from typing import Dict, Any
from src.confidence.scorer import ConfidenceResult


@dataclass
class PolicyOutput:
    action: str                    # "suggest" | "review" | "abstain"
    response: str                  # The text to present to the operator
    confidence: float
    confidence_breakdown: Dict[str, float]
    requires_human_review: bool
    citations: list = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "response": self.response,
            "confidence": round(self.confidence, 4),
            "confidence_breakdown": self.confidence_breakdown,
            "requires_human_review": self.requires_human_review,
            "citations": self.citations,
            "metadata": self.metadata,
        }

    def __str__(self) -> str:
        review_flag = " ⚠ REQUIRES HUMAN REVIEW" if self.requires_human_review else ""
        return (
            f"[{self.action.upper()}{review_flag}] "
            f"(confidence={self.confidence:.3f})\n\n"
            f"{self.response}"
        )


def extract_citations(response: str) -> list:
    import re
    return re.findall(r"\[\s*(?:line|chunk|block|blk|log)[\w_-]*\d*\s*\]", response, re.IGNORECASE)


def apply_policy(
    confidence_result: ConfidenceResult,
    primary_response: str,
    query: str,
    threshold_suggest: float = 0.75,
    threshold_review: float = 0.40,
    metadata: Dict[str, Any] = None,
) -> PolicyOutput:
    score = confidence_result.score
    citations = extract_citations(primary_response)
    breakdown = {
        "grounding": round(confidence_result.grounding, 4),
        "consistency": round(confidence_result.consistency, 4),
        "citation": round(confidence_result.citation, 4),
    }

    if score >= threshold_suggest:
        return PolicyOutput(
            action="suggest",
            response=primary_response,
            confidence=score,
            confidence_breakdown=breakdown,
            requires_human_review=False,
            citations=citations,
            metadata=metadata or {},
        )

    elif score >= threshold_review:
        review_note = (
            "\n\n⚠️  HUMAN REVIEW REQUIRED: Confidence is moderate "
            f"({score:.2f}). Validate evidence before acting on this recommendation."
        )
        return PolicyOutput(
            action="review",
            response=primary_response + review_note,
            confidence=score,
            confidence_breakdown=breakdown,
            requires_human_review=True,
            citations=citations,
            metadata=metadata or {},
        )

    else:
        abstain_msg = (
            f"ABSTAIN: Confidence ({score:.2f}) is below the actionable threshold "
            f"({threshold_review}). The retrieved context is insufficient to support "
            f"a reliable recommendation for query: '{query[:100]}'. "
            "Escalate to a human operator with full log access."
        )
        return PolicyOutput(
            action="abstain",
            response=abstain_msg,
            confidence=score,
            confidence_breakdown=breakdown,
            requires_human_review=True,
            citations=[],
            metadata=metadata or {},
        )
