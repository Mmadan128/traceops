# TraceOps

An ops agent built on LangGraph, LangChain, FAISS, and local LLMs that analyzes HDFS log corpora and refuses to answer when it isn't confident enough to do so reliably.

---

## How it works

Logs are ingested and chunked, then indexed using a hybrid retrieval stack — BM25 and FAISS scores are fused via Reciprocal Rank Fusion, reranked with a CrossEncoder, and compressed before being passed downstream. A NetworkX knowledge graph tracks entity relationships and co-occurrence across the corpus.

From there, a LangGraph state machine takes over:

```
retrieve → reason → confidence_estimation → policy_decision
                                                  |
                          ┌───────────────────────┼──────────────────────┐
                     score ≥ 0.75           0.40 ≤ score < 0.75     score < 0.40
                       Suggest                   Review                Abstain
```

Confidence is a weighted combination of three signals — how well the answer is grounded in retrieved context, how consistent the model is across multiple generations, and how traceable the citations are. The policy gate then decides whether to answer, flag for review, or abstain entirely.

No loops. No conditional retrieval retries. The LLM does not pick its own tools.

---

## Project structure

```
safeops/
├── main.py
├── config.py
├── requirements.txt
├── src/
│   ├── ingestion/
│   │   ├── ingestor.py            # HDFS log parser, chunker, synthetic fallback
│   │   ├── loghub_loader.py       # LogHub dataset downloader
│   │   └── live_stream.py         # File tail / stdin / replay
│   ├── retrieval/
│   │   └── hybrid_retriever.py    # BM25 + FAISS + RRF + reranker + compressor
│   ├── graph/
│   │   └── knowledge_graph.py     # Entity graph with co-occurrence and context
│   ├── agent/
│   │   ├── llm_wrapper.py         # Unified interface for ollama/openai/google/etc
│   │   └── graph_agent.py         # LangGraph state machine
│   ├── confidence/
│   │   ├── scorer.py              # Grounding, consistency, citation scoring
│   │   └── berry_adapter.py       # Hallucination verification via Berry
│   ├── policy/
│   │   └── branching.py           # Suggest / Review / Abstain gates
│   ├── evaluation/
│   │   └── evaluator.py           # P@k, R@k, MRR, AUROC, Brier, ECE
│   └── live_monitor.py            # Continuous monitoring loop
└── tests/
    └── test_safeops.py
```

---

## Installation

```bash
pip install -r requirements.txt

# Optional GPU support
pip install faiss-gpu
```

---

## Usage

```bash
# Basic run with HDFS log
python main.py --log data/HDFS.log --labels data/anomaly_label.csv

# With a local Ollama model
python main.py --log data/HDFS.log --llm-provider ollama --llm-model qwen2.5:7b-instruct

# Auto-download the LogHub HDFS dataset
python main.py --dataset HDFS_v1 --download --llm-model qwen2.5:7b-instruct

# Run evals only
python main.py --eval-only --n-eval-queries 200

# Single query
python main.py --demo --query "Why is blk_-1233456789 failing to replicate?"

# Tail a growing log file interactively
python main.py --live data/HDFS.log --live-mode interactive --llm-model qwen2.5:7b-instruct

# Replay an existing file (useful for demos without a live cluster)
python main.py --live data/HDFS.log --live-replay --live-replay-speed 200 \
               --live-mode auto --live-query "Are there replication errors?"

# Pipe from journalctl
journalctl -f | python main.py --live - --live-format syslog --live-mode alert-only
```

```bash
python -m pytest tests/ -v
```

---

## Confidence weights

| Weight | Default | When to increase |
|---|---|---|
| `weight_grounding` | 0.40 | Retrieval quality is uncertain or hallucination risk is high |
| `weight_consistency` | 0.35 | Queries are complex or ambiguous |
| `weight_citation` | 0.25 | Auditability matters and you need traceable evidence chains |

Weights must sum to 1.0. Configure in `config.py`:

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

## Evaluation

| Metric | What it measures |
|---|---|
| Precision@k | Fraction of top-k retrieved results that are relevant |
| Recall@k | Fraction of all relevant items that appear in the top-k |
| MRR | Mean Reciprocal Rank of the first relevant result |
| AUROC | How well confidence scores separate correct from incorrect answers |
| Brier Score | Mean squared error of confidence as a probability |
| ECE | Expected Calibration Error — how far the reliability curve is from the diagonal |

A well-calibrated system should have AUROC > 0.75 and ECE < 0.10.

---

## Dataset

Uses the [LogHub HDFS dataset](https://github.com/logpai/loghub). Place these files in `data/`:

- `HDFS.log` — raw log file (~11M lines)
- `anomaly_label.csv` — block-level anomaly labels

If neither is present, TraceOps generates synthetic HDFS-format logs for local testing.

---