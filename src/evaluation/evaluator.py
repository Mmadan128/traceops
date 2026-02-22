# src/evaluation/evaluator.py
# Retrieval (P@k, R@k, MRR) and calibration (AUROC, Brier, ECE) metrics.

import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from typing import List, Dict, Tuple, Optional  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from sklearn.metrics import roc_auc_score, brier_score_loss  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class RetrievalMetrics:
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    mrr: float
    k_values: List[int]

    def summary(self) -> str:
        lines = [f"MRR: {self.mrr:.4f}"]
        for k in self.k_values:
            lines.append(
                f"P@{k}: {self.precision_at_k[k]:.4f}  R@{k}: {self.recall_at_k[k]:.4f}"
            )
        return "\n".join(lines)


@dataclass
class CalibrationMetrics:
    auroc: float
    brier_score: float
    calibration_bins: List[Dict]   # {mean_conf, fraction_positive, count}
    ece: float                     # Expected Calibration Error

    def summary(self) -> str:
        return (
            f"AUROC:       {self.auroc:.4f}\n"
            f"Brier Score: {self.brier_score:.4f}\n"
            f"ECE:         {self.ece:.4f}"
        )


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k == 0:
        return 0.0
    top_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of relevant items found in top-k retrieved."""
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    """Reciprocal rank of the first relevant item (0 if none found)."""
    relevant_set = set(relevant)
    for i, r in enumerate(retrieved):
        if r in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def mean_reciprocal_rank(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]],
) -> float:
    """MRR over a set of queries."""
    rrs = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(all_retrieved, all_relevant)
    ]
    return float(np.mean(rrs)) if rrs else 0.0


def calibration_curve_data(
    confidence_scores: List[float],
    binary_labels: List[int],
    n_bins: int = 10,
) -> List[Dict]:
    """Calibration curve: mean confidence vs. fraction positive per bin."""
    scores = np.array(confidence_scores)
    labels = np.array(binary_labels)

    bins = np.linspace(0, 1, n_bins + 1)
    results = []

    for i in range(n_bins):
        mask = (scores >= bins[i]) & (scores < bins[i + 1])
        if mask.sum() == 0:
            continue
        results.append({
            "bin_lower": float(bins[i]),
            "bin_upper": float(bins[i + 1]),
            "mean_confidence": float(scores[mask].mean()),
            "fraction_positive": float(labels[mask].mean()),
            "count": int(mask.sum()),
        })

    return results


def expected_calibration_error(calibration_data: List[Dict], n_total: int) -> float:
    """ECE = weighted mean |mean_conf - frac_positive| per bin."""
    if not calibration_data or n_total == 0:
        return 0.0
    return sum(
        (d["count"] / n_total) * abs(d["mean_confidence"] - d["fraction_positive"])
        for d in calibration_data
    )


class TraceOpsEvaluator:
    """Unified retrieval and calibration evaluator."""

    def __init__(self, k_values: List[int] = None, n_calibration_bins: int = 10):
        self.k_values = k_values or [1, 3, 5, 10]
        self.n_bins = n_calibration_bins

    def eval_retrieval(
        self,
        all_retrieved: List[List[str]],
        all_relevant: List[List[str]],
    ) -> RetrievalMetrics:
        """Compute P@k, R@k, MRR across all queries."""
        p_at_k: Dict[int, List[float]] = {k: [] for k in self.k_values}
        r_at_k: Dict[int, List[float]] = {k: [] for k in self.k_values}

        for retrieved, relevant in zip(all_retrieved, all_relevant):
            for k in self.k_values:
                p_at_k[k].append(precision_at_k(retrieved, relevant, k))
                r_at_k[k].append(recall_at_k(retrieved, relevant, k))

        mrr = mean_reciprocal_rank(all_retrieved, all_relevant)

        return RetrievalMetrics(
            precision_at_k={k: float(np.mean(v)) for k, v in p_at_k.items()},
            recall_at_k={k: float(np.mean(v)) for k, v in r_at_k.items()},
            mrr=mrr,
            k_values=self.k_values,
        )

    def eval_calibration(
        self,
        confidence_scores: List[float],
        binary_labels: List[int],
    ) -> CalibrationMetrics:
        """Compute AUROC, Brier, ECE from confidence scores and binary labels."""
        scores = np.array(confidence_scores, dtype=float)
        labels = np.array(binary_labels, dtype=int)

        if len(np.unique(labels)) < 2:
            logger.warning("Only one class in labels — AUROC undefined, defaulting to 0.5")
            auroc = 0.5
        else:
            auroc = float(roc_auc_score(labels, scores))

        brier = float(brier_score_loss(labels, scores))
        cal_data = calibration_curve_data(scores.tolist(), labels.tolist(), self.n_bins)
        ece = expected_calibration_error(cal_data, len(scores))

        return CalibrationMetrics(
            auroc=auroc,
            brier_score=brier,
            calibration_bins=cal_data,
            ece=ece,
        )

    def plot_calibration_curve(
        self,
        calibration_metrics: CalibrationMetrics,
        save_path: Optional[str] = None,
    ) -> None:
        """Plot reliability diagram (calibration curve)."""
        data = calibration_metrics.calibration_bins
        if not data:
            logger.warning("No calibration data to plot.")
            return

        mean_conf = [d["mean_confidence"] for d in data]
        frac_pos = [d["fraction_positive"] for d in data]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(mean_conf, frac_pos, "b-o", label="TraceOps confidence")
        ax.fill_between(mean_conf, frac_pos, mean_conf, alpha=0.15, color="blue")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Fraction of Positive Outcomes")
        ax.set_title(
            f"Calibration Curve\n"
            f"AUROC={calibration_metrics.auroc:.3f}, "
            f"Brier={calibration_metrics.brier_score:.3f}, "
            f"ECE={calibration_metrics.ece:.3f}"
        )
        ax.legend()
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            logger.info(f"Calibration curve saved to {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_retrieval_metrics(
        self,
        retrieval_metrics: RetrievalMetrics,
        save_path: Optional[str] = None,
    ) -> None:
        """Bar chart of P@k and R@k."""
        ks = retrieval_metrics.k_values
        p_vals = [retrieval_metrics.precision_at_k[k] for k in ks]
        r_vals = [retrieval_metrics.recall_at_k[k] for k in ks]

        x = np.arange(len(ks))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - width / 2, p_vals, width, label="Precision@k", color="#2196F3")
        ax.bar(x + width / 2, r_vals, width, label="Recall@k", color="#4CAF50")
        ax.axhline(retrieval_metrics.mrr, color="red", linestyle="--",
                   label=f"MRR={retrieval_metrics.mrr:.3f}")

        ax.set_xticks(x)
        ax.set_xticklabels([f"k={k}" for k in ks])
        ax.set_ylabel("Score")
        ax.set_title("TraceOps Hybrid Retrieval — Precision/Recall@k & MRR")
        ax.legend()
        ax.set_ylim([0, 1.05])
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            logger.info(f"Retrieval metrics plot saved to {save_path}")
        else:
            plt.show()
        plt.close()


def run_synthetic_evaluation(
    n_queries: int = 50,
    k_values: List[int] = None,
    save_dir: Optional[str] = None,
) -> Tuple[RetrievalMetrics, CalibrationMetrics]:
    """Generate synthetic data and run retrieval + calibration metrics."""
    import random
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)

    k_values = k_values or [1, 3, 5, 10]
    evaluator = TraceOpsEvaluator(k_values=k_values)

    # Retrieval simulation
    all_retrieved = []
    all_relevant = []
    for _ in range(n_queries):
        pool = [f"chunk_{i}" for i in range(100)]
        relevant = rng.sample(pool, rng.randint(1, 5))
        # Simulate imperfect retrieval: randomly mix in some relevant docs
        retrieved_relevant = rng.sample(relevant, min(rng.randint(0, len(relevant)), 3))
        retrieved_noise = rng.sample([c for c in pool if c not in relevant], 7)
        retrieved = rng.sample(retrieved_relevant + retrieved_noise, min(10, len(retrieved_relevant + retrieved_noise)))
        all_retrieved.append(retrieved)
        all_relevant.append(relevant)

    retrieval_metrics = evaluator.eval_retrieval(all_retrieved, all_relevant)

    # Calibration simulation: moderately calibrated confidence scores
    n_samples = 200
    true_labels = np_rng.integers(0, 2, n_samples)
    # Simulate overconfident model (offset calibration)
    raw_conf = np_rng.beta(2, 1.5, n_samples)
    # Nudge to be somewhat correlated with labels
    confidence_scores = np.where(
        true_labels == 1,
        np.clip(raw_conf + 0.1, 0, 1),
        np.clip(raw_conf - 0.15, 0, 1),
    ).tolist()

    calibration_metrics = evaluator.eval_calibration(confidence_scores, true_labels.tolist())

    if save_dir:
        import os
        os.makedirs(save_dir, exist_ok=True)
        evaluator.plot_calibration_curve(calibration_metrics, f"{save_dir}/calibration.png")
        evaluator.plot_retrieval_metrics(retrieval_metrics, f"{save_dir}/retrieval_metrics.png")

    return retrieval_metrics, calibration_metrics
