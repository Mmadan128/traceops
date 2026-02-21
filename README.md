# SafeOps

Hallucination-aware ops agent built on LangGraph, LangChain, FAISS, and local LLMs. Analyses HDFS logs (or any structured log corpus) and refuses to answer when it isn't confident.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          SafeOps Pipeline                               │
│                                                                         │
│  ┌──────────────┐    ┌─────────────────────────┐    ┌───────────────┐  │
│  │  Ingestion   │───▶│   Hybrid Retrieval      │───▶│  Knowledge    │  │
│  │  Layer       │    │   BM25 + FAISS + RRF    │    │  Graph        │  │
│  │  (HDFS logs) │    │   + CrossEncoder        │    │  (NetworkX)   │  │
│  └──────────────┘    │   + Compressor          │    └──────┬────────┘  │
│                       └─────────────────────────┘           │           │
│                                                              │           │
│  ┌───────────────────────────────────────────────────────────▼────────┐ │
│  │                  LangGraph State Machine                           │ │
│  │                                                                    │ │
│  │  [Retrieve] → [Reason] → [Confidence_Estimate] → [Policy_Decision]│ │
│  │                                                         │          │ │
│  │                               ┌────────────────────────┤          │ │
│  │                               ▼           ▼            ▼          │ │
│  │                         [Suggest]    [Review]     [Abstain]       │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                         │
│  ┌──────────────────┐    ┌───────────────────────────────────────────┐  │
│  │  Confidence      │    │  Evaluation                               │  │
│  │  Module          │    │  P@k, R@k, MRR, AUROC, Brier, ECE        │  │
│  │  Grounding +     │    │                                           │  │
│  │  Consistency +   │    └───────────────────────────────────────────┘  │
│  │  Citation        │                                                    │
│  └──────────────────┘                                                    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
safeops/
├── main.py                        # Pipeline entrypoint
├── config.py                      # All configurable parameters
├── requirements.txt
├── src/
│   ├── ingestion/
│   │   ├── ingestor.py            # HDFS log parser, chunker, synthetic fallback
│   │   ├── loghub_loader.py       # LogHub dataset downloader and loader
│   │   └── live_stream.py         # File tail / stdin / replay watcher
│   ├── retrieval/
│   │   └── hybrid_retriever.py    # BM25 + FAISS + RRF + reranker + compressor
│   ├── graph/
│   │   └── knowledge_graph.py     # NetworkX KG: entities, co-occurrence, context
│   ├── agent/
│   │   ├── llm_wrapper.py         # Unified LLM interface (ollama/openai/google/…)
│   │   └── graph_agent.py         # LangGraph state machine
│   ├── confidence/
│   │   ├── scorer.py              # Grounding, consistency, citation scoring
│   │   └── berry_adapter.py       # Strawberry/Berry hallucination verification
│   ├── policy/
│   │   └── branching.py           # Suggest / Review / Abstain policy gates
│   ├── evaluation/
│   │   └── evaluator.py           # P@k, R@k, MRR, AUROC, Brier, ECE
│   └── live_monitor.py            # Continuous monitoring loop
└── tests/
    └── test_safeops.py            # Unit + integration tests
```

## Installation

```bash
# Python 3.10+
pip install -r requirements.txt

# Optional: GPU
pip install faiss-gpu
```

---

## Quick Start

```bash

#  HDFS data
python main.py --log data/HDFS.log --labels data/anomaly_label.csv

# With Ollama
python main.py --log data/HDFS.log --llm-provider ollama --llm-model qwen2.5:7b-instruct

# LogHub auto-download
python main.py --dataset HDFS_v1 --download --llm-model qwen2.5:7b-instruct

# Evaluation only
python main.py --eval-only --n-eval-queries 200

# Single query
python main.py --demo --query "Why is blk_-1233456789 failing to replicate?"

# Live monitoring — tail a growing log file
python main.py --live data/HDFS.log --live-mode interactive --llm-model qwen2.5:7b-instruct

# Live monitoring — replay existing file (demo without a cluster)
python main.py --live data/HDFS.log --live-replay --live-replay-speed 200 \
               --live-mode auto --live-query "Are there replication errors?"

journalctl -f | python main.py --live - --live-format syslog --live-mode alert-only
```

```bash
python -m pytest tests/ -v
```

---

## Confidence Module — Weight Configuration

| Weight | Default | Increase when... |
|---|---|---|
| `weight_grounding` | 0.40 | Retrieval quality is uncertain; hallucination risk is high |
| `weight_consistency` | 0.35 | Queries are complex/ambiguous; model instability is a concern |
| `weight_citation` | 0.25 | Auditability is critical; you need traceable evidence chains |

Weights must sum to 1.0. Edit `config.py`:

```python
ConfidenceConfig(
    weight_grounding=0.50,
    weight_consistency=0.30,
    weight_citation=0.20,
    threshold_suggest=0.80,  
    threshold_review=0.45,
)
```

---

## LangGraph State Machine — Explicit Node Map

```
Entry: retrieve
  ↓
reason
  ↓
confidence_estimation
  ↓
policy_decision
  ├─ (score ≥ 0.75) → output_suggest → END
  ├─ (0.40 ≤ score < 0.75) → output_review → END
  └─ (score < 0.40) → output_abstain → END
```

No loops. No conditional retrieval retries. No tool selection by LLM.

---

## Dataset

Uses [LogHub HDFS dataset](https://github.com/logpai/loghub).

Files expected:
- `data/HDFS.log` — raw log file (~11M lines)
- `data/anomaly_label.csv` — block-level anomaly labels

If not present, SafeOps generates synthetic HDFS-format logs for testing.

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| Precision@k | Fraction of top-k retrieved that are relevant |
| Recall@k | Fraction of relevant items in top-k |
| MRR | Mean Reciprocal Rank of first relevant result |
| AUROC | Discrimination between confident-correct and confident-wrong |
| Brier Score | Mean squared error of confidence as probability |
| ECE | Expected Calibration Error — reliability diagram deviation |

A well-calibrated system has AUROC > 0.75 and ECE < 0.10. The calibration curve should lie close to the diagonal.

---

## License

MIT
