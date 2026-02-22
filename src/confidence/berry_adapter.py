# src/confidence/berry_adapter.py
# Strawberry/Berry hallucination grounding integration.
# Fallback chain: direct Python import → Berry MCP socket → citation_density_score.
#
# Install: pip install git+https://github.com/leochlon/pythea.git#subdirectory=strawberry
#          pipx install git+https://github.com/leochlon/berry.git && berry auth

import re
import os
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

SPAN_CITE_RE = re.compile(r"\[S(\d+)\]")
TRACEOPS_CITE_RE = re.compile(
    r"\[\s*(?:line|chunk|block|blk|log)\s*[\w_-]*?(\d+)\s*\]", re.IGNORECASE
)


# ─────────────────────────────────────────────────────────────────────────────
# Evidence Pack helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_evidence_pack(context_docs: List[str], lines_per_doc: int = 15) -> List[Dict]:
    """Convert retrieved docs into [{"sid": "S0", "text": ...}] spans for Strawberry."""
    pack = []
    sid = 0
    for doc in context_docs:
        lines = [l.strip() for l in doc.split("\n") if l.strip()]
        for line in lines[:lines_per_doc]:
            pack.append({"sid": f"S{sid}", "text": line})
            sid += 1
    return pack


def rewrite_citations_to_spans(response: str, context_docs: List[str]) -> Tuple[str, List[Dict]]:
    """Rewrite [chunk_N]/[LineN] citations to [Sx] format; return (response, evidence_pack)."""
    pack = build_evidence_pack(context_docs)
    n = max(len(pack), 1)

    def replace(m):
        return f"[S{int(m.group(1)) % n}]"

    rewritten = TRACEOPS_CITE_RE.sub(replace, response)
    return rewritten, pack


def parse_reasoning_steps(response: str, pack: List[Dict]) -> List[Dict]:
    """
    Parse numbered/bulleted lines with [Sx] citations into audit_trace_budget steps.
    Falls back to sentence-level splitting.

    Returns: [{"idx": int, "claim": str, "cites": ["S0"], "confidence": float}]
    """
    line_re = re.compile(r"^(?:\d+[).\-]|\-|\*)\s+(.+)$", re.MULTILINE)
    matches = line_re.findall(response) or re.split(r"(?<=[.!?])\s+", response.strip())

    sid_set = {s["sid"] for s in pack}
    steps = []
    for i, claim in enumerate(matches[:10]):
        cites = [f"S{c}" for c in SPAN_CITE_RE.findall(claim) if f"S{c}" in sid_set]
        steps.append({"idx": i, "claim": claim.strip(), "cites": cites, "confidence": 0.8})
    return steps


# ─────────────────────────────────────────────────────────────────────────────
# Strawberry client (python import | MCP socket | fallback)
# ─────────────────────────────────────────────────────────────────────────────

class StrawberryClient:
    """Three-tier Strawberry access: Python import → Berry MCP → citation_density fallback."""

    def __init__(self):
        self._mode = self._detect_mode()

    def _detect_mode(self) -> str:
        try:
            from strawberry.detector import detect_hallucination  # noqa
            logger.info("Strawberry: direct Python import mode")
            return "python"
        except ImportError:
            pass
        import shutil
        if shutil.which("berry") and os.environ.get("BERRY_MCP_SOCKET"):
            logger.info("Strawberry: berry MCP server mode")
            return "mcp"
        logger.info("Strawberry unavailable — using citation density fallback.")
        return "unavailable"

    @property
    def available(self) -> bool:
        return self._mode != "unavailable"

    def detect_hallucination(self, answer: str, spans: List[Dict]) -> Dict:
        if self._mode == "python":
            return self._detect_python(answer, spans)
        if self._mode == "mcp":
            return self._detect_mcp(answer, spans)
        return self._fallback(answer)

    def audit_trace_budget(self, steps: List[Dict], spans: List[Dict]) -> Dict:
        if self._mode == "python":
            return self._trace_python(steps, spans)
        if self._mode == "mcp":
            return self._trace_mcp(steps, spans)
        return {"ok": True, "flagged": False, "source": "fallback"}

    # ── Python ────────────────────────────────────────────────────────────────

    def _detect_python(self, answer: str, spans: List[Dict]) -> Dict:
        try:
            from strawberry.detector import detect_hallucination
            return self._norm_detect(detect_hallucination(answer=answer, spans=spans))
        except Exception as e:
            logger.warning(f"strawberry detect_hallucination error: {e}")
            return self._fallback(answer)

    def _trace_python(self, steps: List[Dict], spans: List[Dict]) -> Dict:
        try:
            from strawberry.tracer import audit_trace_budget
            return self._norm_trace(audit_trace_budget(steps=steps, spans=spans))
        except Exception as e:
            logger.warning(f"strawberry audit_trace_budget error: {e}")
            return {"ok": True, "flagged": False, "source": "fallback"}

    # ── MCP socket ────────────────────────────────────────────────────────────

    def _detect_mcp(self, answer: str, spans: List[Dict]) -> Dict:
        try:
            import json, socket
            resp = self._mcp_call("detect_hallucination",
                                  {"answer": answer, "spans": spans})
            return self._norm_detect(resp)
        except Exception as e:
            logger.warning(f"Berry MCP detect error: {e}")
            return self._fallback(answer)

    def _trace_mcp(self, steps: List[Dict], spans: List[Dict]) -> Dict:
        try:
            resp = self._mcp_call("audit_trace_budget",
                                  {"steps": steps, "spans": spans})
            return self._norm_trace(resp)
        except Exception as e:
            logger.warning(f"Berry MCP trace error: {e}")
            return {"ok": True, "flagged": False, "source": "fallback"}

    def _mcp_call(self, tool: str, args: Dict) -> Dict:
        import json, socket
        sock_path = os.environ["BERRY_MCP_SOCKET"]
        payload = json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }) + "\n"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall(payload.encode())
            data = b""
            while True:
                chunk = s.recv(4096)
                if not chunk or b"\n" in chunk:
                    data += chunk
                    break
                data += chunk
        return json.loads(data.strip()).get("result", {})

    # ── Normalisation & fallback ───────────────────────────────────────────────

    def _norm_detect(self, raw) -> Dict:
        if hasattr(raw, "__dict__"):
            raw = vars(raw)
        raw = raw if isinstance(raw, dict) else {}
        flagged = bool(raw.get("flagged", False))
        gap = float(raw.get("budget_gap_bits", 0.0))
        grounding = max(0.0, 1.0 - gap / 10.0)
        if flagged:
            grounding = min(grounding, 0.6)
        return {
            "flagged": flagged,
            "budget_gap_bits": gap,
            "claims": raw.get("claims", []),
            "grounding_score": round(grounding, 4),
            "source": "strawberry",
        }

    def _norm_trace(self, raw) -> Dict:
        if hasattr(raw, "__dict__"):
            raw = vars(raw)
        raw = raw if isinstance(raw, dict) else {}
        return {
            "ok": bool(raw.get("ok", True)),
            "flagged": bool(raw.get("flagged", False)),
            "steps": raw.get("steps", []),
            "source": "strawberry",
        }

    def _fallback(self, answer: str) -> Dict:
        from src.confidence.scorer import citation_density_score
        cit = citation_density_score(answer, max_expected=5)
        return {
            "flagged": cit < 0.2,
            "budget_gap_bits": (1.0 - cit) * 5.0,
            "claims": [],
            "grounding_score": cit,
            "source": "fallback",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Berry verification pass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BerryResult:
    grounding_score: float
    flagged: bool
    budget_gap_bits: float
    claims_verified: int
    claims_total: int
    trace_ok: bool
    source: str
    raw_detect: Optional[Dict] = field(default=None, repr=False)
    raw_trace: Optional[Dict] = field(default=None, repr=False)


def run_berry_verification(
    response: str,
    context_docs: List[str],
    client: StrawberryClient,
) -> BerryResult:
    """Run detect_hallucination + audit_trace_budget and return a BerryResult."""
    if not client.available:
        fb = client._fallback(response)
        return BerryResult(
            grounding_score=fb["grounding_score"], flagged=fb["flagged"],
            budget_gap_bits=fb["budget_gap_bits"], claims_verified=0,
            claims_total=0, trace_ok=True, source="fallback",
        )

    rewritten, pack = rewrite_citations_to_spans(response, context_docs)

    detect_result = client.detect_hallucination(answer=rewritten, spans=pack)
    steps = parse_reasoning_steps(rewritten, pack)
    trace_result = client.audit_trace_budget(steps=steps, spans=pack)

    claims = detect_result.get("claims", [])
    verified = sum(1 for c in claims if not c.get("flagged", False))

    base = float(detect_result.get("grounding_score", 0.5))
    trace_ok = trace_result.get("ok", True)
    final = base * (1.0 if trace_ok else 0.85)

    return BerryResult(
        grounding_score=round(min(max(final, 0.0), 1.0), 4),
        flagged=detect_result.get("flagged", False),
        budget_gap_bits=detect_result.get("budget_gap_bits", 0.0),
        claims_verified=verified,
        claims_total=len(claims),
        trace_ok=trace_ok,
        source=detect_result.get("source", "strawberry"),
        raw_detect=detect_result,
        raw_trace=trace_result,
    )


# ─────────────────────────────────────────────────────────────────────────────
# BerryEnhancedScorer
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BerryConfidenceResult:
    score: float
    grounding: float
    consistency: float
    citation: float
    berry: BerryResult
    weights: Dict
    verdict: str

    def explain(self) -> str:
        src = (
            f"strawberry ({self.berry.claims_verified}/{self.berry.claims_total} claims, "
            f"gap={self.berry.budget_gap_bits:.2f}b)"
            if self.berry.source == "strawberry" else "fallback"
        )
        return (
            f"Confidence: {self.score:.3f}  [{self.verdict.upper()}]\n"
            f"  Grounding overlap  {self.grounding:.3f}  (w={self.weights['grounding']})\n"
            f"  Self-consistency   {self.consistency:.3f}  (w={self.weights['consistency']})\n"
            f"  Berry/citation     {self.citation:.3f}  (w={self.weights['citation']})  ← {src}\n"
            f"  Flagged: {self.berry.flagged}   Trace OK: {self.berry.trace_ok}\n"
        )


class BerryEnhancedScorer:
    """
    Drop-in for ConfidenceScorer. Replaces citation_density_score with
    Strawberry grounding_score. Hallucination flags hard-cap the score
    below threshold_suggest.
    """

    def __init__(
        self,
        weight_grounding: float = 0.40,
        weight_consistency: float = 0.35,
        weight_citation: float = 0.25,
        threshold_suggest: float = 0.75,
        threshold_review: float = 0.40,
        embedder=None,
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
        self._client = StrawberryClient()

    def score(
        self,
        response1: str,
        response2: str,
        context_docs: List[str],
    ) -> BerryConfidenceResult:
        import numpy as np
        from src.confidence.scorer import grounding_overlap_score, self_consistency_score

        g = grounding_overlap_score(response1, context_docs)
        c = self_consistency_score(response1, response2, self.embedder)
        berry_result = run_berry_verification(response1, context_docs, self._client)
        d = berry_result.grounding_score

        final = float(np.clip(
            self.w_grounding * g + self.w_consistency * c + self.w_citation * d,
            0.0, 1.0,
        ))

        if berry_result.flagged and self._client.available:
            final = min(final, self.threshold_suggest - 0.01)

        verdict = (
            "suggest" if final >= self.threshold_suggest else
            "review" if final >= self.threshold_review else
            "abstain"
        )

        return BerryConfidenceResult(
            score=final, grounding=g, consistency=c, citation=d,
            berry=berry_result,
            weights={"grounding": self.w_grounding,
                     "consistency": self.w_consistency,
                     "citation": self.w_citation},
            verdict=verdict,
        )
