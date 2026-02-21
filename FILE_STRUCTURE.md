# SafeOps — File Structure

```
safeops/
│
├── requirements.txt                  # Core deps + Berry/Strawberry install notes
├── config.py                         # Central config dataclasses (all weights/thresholds)
├── main.py                           # Pipeline entrypoint (CLI flags, full orchestration)
│
├── src/
│   ├── __init__.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── ingestor.py               # HDFS log parser, chunker, synthetic fallback
│   │                                 #   parse_log_line()  chunk_logs()  load_or_generate()
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── hybrid_retriever.py       # BM25 + FAISS + RRF + CrossEncoder + Compressor
│   │                                 #   FAISSIndex  BM25Index  HybridRetriever
│   │                                 #   reciprocal_rank_fusion()  build_retriever()
│   │
│   ├── graph/
│   │   ├── __init__.py
│   │   └── knowledge_graph.py        # NetworkX DiGraph over log entities
│   │                                 #   LogKnowledgeGraph  extract_entities()
│   │                                 #   context_for_query()  get_anomaly_subgraph()
│   │
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── llm_wrapper.py            # Ollama / HuggingFace / Mock LLM
│   │   │                             #   SafeOpsLLM  self_consistency_pair()
│   │   │                             #   Prompts emit [S0],[S1]… for Strawberry
│   │   └── graph_agent.py            # LangGraph state machine (7 nodes)
│   │                                 #   AgentState (TypedDict, includes evidence_pack)
│   │                                 #   build_safeops_graph()  SafeOpsAgent
│   │
│   ├── confidence/
│   │   ├── __init__.py
│   │   ├── scorer.py                 # Heuristic scorer (grounding overlap, self-consistency,
│   │   │                             #   citation density)  — used as fallback
│   │   │                             #   ConfidenceScorer  ConfidenceResult
│   │   └── berry_adapter.py  ◄───── # Berry/Strawberry integration  ← NEW
│   │                                 #   StrawberryClient (python | mcp | fallback)
│   │                                 #   build_evidence_pack()
│   │                                 #   rewrite_citations_to_spans()
│   │                                 #   parse_reasoning_steps()
│   │                                 #   run_berry_verification()
│   │                                 #   BerryEnhancedScorer (drop-in for ConfidenceScorer)
│   │                                 #   BerryConfidenceResult  BerryResult
│   │
│   ├── policy/
│   │   ├── __init__.py
│   │   └── branching.py              # Suggest / Review / Abstain policy gate
│   │                                 #   apply_policy()  PolicyOutput
│   │                                 #   Hard cap if Berry flags hallucination
│   │
│   └── evaluation/
│       ├── __init__.py
│       └── evaluator.py              # P@k  R@k  MRR  AUROC  Brier  ECE
│                                     #   SafeOpsEvaluator  run_synthetic_evaluation()
│
└── tests/
    └── test_safeops.py               # 40+ unit + integration tests
                                      #   TestIngestion  TestRetrieval  TestKnowledgeGraph
                                      #   TestConfidence  TestPolicy  TestEvaluation
                                      #   TestBerryAdapter  ◄── NEW (10 tests)
                                      #   TestAgentIntegration
```

---

## Data flow through the pipeline

```
HDFS.log ──► ingestor.py
               │  parse + chunk (20 lines, 5-line overlap)
               │  Document[chunk_id, label, block_ids, ...]
               ▼
         hybrid_retriever.py ◄── build_evidence_pack() ◄── berry_adapter.py
               │  BM25 + FAISS → RRF → CrossEncoder → Compressor
               │  top-k Documents + Evidence Pack [{"sid":"S0","text":"..."}]
               ▼
         knowledge_graph.py
               │  entities → NetworkX DiGraph
               │  context_for_query() → structured KG context string
               ▼
         llm_wrapper.py
               │  ROOT_CAUSE_PROMPT with [S0],[S1]... span citations
               │  two samples: temp=0.3 (primary), temp=0.7 (consistency)
               ▼
         berry_adapter.py
               │  rewrite_citations_to_spans()
               │  StrawberryClient.detect_hallucination(answer, spans)
               │    → budget_gap_bits (KL divergence)
               │    → flagged bool
               │    → per-claim breakdown
               │  audit_trace_budget(steps, spans)
               │    → trace ok/fail
               │  BerryResult.grounding_score → replaces citation_density_score
               ▼
         BerryEnhancedScorer
               │  grounding_overlap × 0.40
               │  self_consistency  × 0.35
               │  berry.grounding   × 0.25
               │  hard cap if flagged=True
               │  → score ∈ [0, 1]
               ▼
         branching.py
               │  score ≥ 0.75 → suggest   (auto-act)
               │  score ≥ 0.40 → review    (human gate)
               │  score < 0.40 → abstain   (escalate)
               ▼
         PolicyOutput → final_answer
```

---

## Berry integration points

| File | Change | Purpose |
|---|---|---|
| `requirements.txt` | Optional install instructions | Strawberry Python pkg or Berry MCP |
| `src/confidence/berry_adapter.py` | **New file** | All Berry/Strawberry logic |
| `src/agent/llm_wrapper.py` | Updated prompts | Emit `[S0]`/`[S1]` span citations |
| `src/agent/graph_agent.py` | `evidence_pack` in `AgentState` | Pass pack from Retrieve → Confidence |
| `main.py` | Try `BerryEnhancedScorer` first | Auto-detect, fallback to `ConfidenceScorer` |
| `tests/test_safeops.py` | `TestBerryAdapter` (10 tests) | Cover all modes including fallback + flag cap |

---

## Berry/Strawberry modes

```
pip install pythea[strawberry]
    └── StrawberryClient._mode = "python"
        └── strawberry.detector.detect_hallucination(answer, spans)
        └── strawberry.tracer.audit_trace_budget(steps, spans)

pipx install berry && berry auth && berry mcp &
    └── StrawberryClient._mode = "mcp"
        └── JSON-RPC over BERRY_MCP_SOCKET unix socket

(neither installed)
    └── StrawberryClient._mode = "unavailable"
        └── citation_density_score() fallback
        └── BerryResult.source = "fallback"
```

The `source` field on every `BerryResult` tells you exactly which path ran.
