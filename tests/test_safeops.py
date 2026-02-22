# tests/test_traceops.py
# Run: python -m pytest tests/ -v

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


class TestIngestion:

    def test_parse_valid_line(self):
        from src.ingestion.ingestor import parse_log_line
        raw = "081109 203518 148 INFO dfs.DataNode$PacketResponder: Received block blk_-1608999687919862906"
        line = parse_log_line(raw, 0)
        assert line is not None
        assert line.level == "INFO"
        assert line.component == "dfs.DataNode$PacketResponder"
        assert "blk_-1608999687919862906" in line.block_ids

    def test_parse_invalid_line(self):
        from src.ingestion.ingestor import parse_log_line
        line = parse_log_line("this is not a valid log line", 0)
        assert line is None

    def test_synthetic_generation(self):
        from src.ingestion.ingestor import generate_synthetic_hdfs_logs
        lines = generate_synthetic_hdfs_logs(n_blocks=5, lines_per_block=10)
        assert len(lines) == 50

    def test_chunking_synthetic(self):
        from src.ingestion.ingestor import load_or_generate
        docs = load_or_generate(
            log_path="/nonexistent/path.log",
            chunk_size=10,
            overlap=2,
        )
        assert len(docs) > 0
        assert all(isinstance(d, Document) for d in docs)
        assert all("chunk_id" in d.metadata for d in docs)


class TestRetrieval:

    @pytest.fixture(scope="class")
    def sample_docs(self):
        return [
            Document(
                page_content=f"081109 20351{i} 148 {'ERROR' if i % 3 == 0 else 'INFO'} "
                             f"dfs.DataNode$PacketResponder: Block blk_{i} IOException",
                metadata={"chunk_id": i, "label": "Anomaly" if i % 3 == 0 else "Normal"}
            )
            for i in range(30)
        ]

    def test_bm25_build_and_search(self, sample_docs):
        from src.retrieval.hybrid_retriever import BM25Index
        idx = BM25Index()
        idx.build(sample_docs)
        results = idx.search("IOException DataNode", top_k=5)
        assert len(results) <= 5
        assert all(isinstance(d, Document) for d, _ in results)
        assert all(isinstance(s, float) for _, s in results)

    def test_faiss_build_and_search(self, sample_docs):
        from src.retrieval.hybrid_retriever import FAISSIndex
        idx = FAISSIndex("sentence-transformers/all-MiniLM-L6-v2")
        idx.build(sample_docs)
        results = idx.search("block replication error", top_k=5)
        assert len(results) <= 5

    def test_rrf_fusion(self):
        from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
        docs = [Document(page_content=f"doc {i}", metadata={"chunk_id": i}) for i in range(10)]
        list1 = [(docs[i], float(10 - i)) for i in range(10)]
        list2 = [(docs[9 - i], float(10 - i)) for i in range(10)]
        fused = reciprocal_rank_fusion([list1, list2])
        assert len(fused) > 0
        # Scores should be descending
        scores = [s for _, s in fused]
        assert scores == sorted(scores, reverse=True)

    def test_context_compression(self, sample_docs):
        from src.retrieval.hybrid_retriever import ContextCompressor
        compressor = ContextCompressor(max_tokens=50)
        input_docs = [(sample_docs[0], 0.9), (sample_docs[1], 0.8)]
        result = compressor.compress("IOException DataNode", input_docs)
        assert len(result) == 2
        assert all(isinstance(d, Document) for d in result)


class TestKnowledgeGraph:

    @pytest.fixture(scope="class")
    def kg_with_docs(self):
        from src.graph.knowledge_graph import LogKnowledgeGraph
        docs = [
            Document(
                page_content=(
                    f"081109 203518 148 ERROR dfs.DataNode$PacketResponder: "
                    f"Exception for block blk_{i} from 10.250.19.{i % 10}"
                ),
                metadata={"chunk_id": i, "label": "Anomaly"}
            )
            for i in range(10)
        ]
        kg = LogKnowledgeGraph()
        kg.build(docs)
        return kg

    def test_graph_has_nodes(self, kg_with_docs):
        summary = kg_with_docs.summary()
        assert summary["total_nodes"] > 0

    def test_query_neighbors(self, kg_with_docs):
        # Should handle missing entity gracefully
        neighbors = kg_with_docs.query_neighbors("block:blk_0", max_hops=1)
        # Returns list (may be empty if entity name doesn't match exactly)
        assert isinstance(neighbors, list)

    def test_context_for_query(self, kg_with_docs):
        ctx = kg_with_docs.context_for_query("blk_0 error")
        assert isinstance(ctx, str)


class TestConfidence:

    def test_grounding_overlap(self):
        from src.confidence.scorer import grounding_overlap_score
        response = "The DataNode failed due to IOException in block blk_123"
        context = ["DataNode IOException block blk_123 replication failure"]
        score = grounding_overlap_score(response, context)
        assert 0.0 <= score <= 1.0
        assert score > 0  # Should find overlap

    def test_grounding_no_overlap(self):
        from src.confidence.scorer import grounding_overlap_score
        score = grounding_overlap_score("completely unrelated response", ["different tokens here"])
        assert score < 0.3

    def test_self_consistency_similar(self):
        from src.confidence.scorer import self_consistency_score
        r = "DataNode IOException replication error block failure"
        score = self_consistency_score(r, r)
        assert score > 0.8

    def test_citation_density(self):
        from src.confidence.scorer import citation_density_score
        response = "As shown in [Line3] and [chunk_5], the error originated at [Block_2]."
        score = citation_density_score(response, max_expected=5)
        assert score == 3 / 5

    def test_composite_scorer(self):
        from src.confidence.scorer import ConfidenceScorer
        scorer = ConfidenceScorer(
            weight_grounding=0.4,
            weight_consistency=0.35,
            weight_citation=0.25,
        )
        r1 = "DataNode IOException [Line3] block blk_123 replication"
        r2 = "DataNode error [Line3] block blk_123 IOException"
        ctx = ["DataNode IOException block blk_123"]
        result = scorer.score(r1, r2, ctx)
        assert 0.0 <= result.score <= 1.0
        assert result.verdict in {"suggest", "review", "abstain"}

    def test_weight_validation(self):
        from src.confidence.scorer import ConfidenceScorer
        with pytest.raises(ValueError):
            ConfidenceScorer(weight_grounding=0.5, weight_consistency=0.5, weight_citation=0.5)


class TestPolicy:

    def _make_result(self, score):
        from src.confidence.scorer import ConfidenceResult
        verdict = "suggest" if score >= 0.75 else "review" if score >= 0.4 else "abstain"
        return ConfidenceResult(
            score=score, grounding=score, consistency=score, citation=score,
            weights={"grounding": 0.4, "consistency": 0.35, "citation": 0.25},
            verdict=verdict,
        )

    def test_suggest_policy(self):
        from src.policy.branching import apply_policy
        result = self._make_result(0.85)
        output = apply_policy(result, "Good response [Line1]", "test query")
        assert output.action == "suggest"
        assert not output.requires_human_review

    def test_review_policy(self):
        from src.policy.branching import apply_policy
        result = self._make_result(0.55)
        output = apply_policy(result, "Moderate response [Line1]", "test query")
        assert output.action == "review"
        assert output.requires_human_review

    def test_abstain_policy(self):
        from src.policy.branching import apply_policy
        result = self._make_result(0.2)
        output = apply_policy(result, "Low confidence response", "test query")
        assert output.action == "abstain"
        assert output.requires_human_review
        assert "ABSTAIN" in output.response


class TestEvaluation:

    def test_precision_at_k(self):
        from src.evaluation.evaluator import precision_at_k
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = ["a", "c", "e"]
        assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
        assert precision_at_k(retrieved, relevant, 5) == pytest.approx(3 / 5)

    def test_recall_at_k(self):
        from src.evaluation.evaluator import recall_at_k
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = ["a", "c", "e"]
        assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
        assert recall_at_k(retrieved, relevant, 5) == pytest.approx(1.0)

    def test_mrr(self):
        from src.evaluation.evaluator import mean_reciprocal_rank
        retrieved = [["b", "a", "c"], ["x", "y", "a"]]
        relevant = [["a"], ["a"]]
        mrr = mean_reciprocal_rank(retrieved, relevant)
        assert mrr == pytest.approx((0.5 + 1 / 3) / 2)

    def test_calibration_metrics(self):
        from src.evaluation.evaluator import TraceOpsEvaluator
        evaluator = TraceOpsEvaluator()
        scores = [0.9, 0.8, 0.6, 0.3, 0.2, 0.7, 0.5, 0.85, 0.1, 0.95]
        labels = [1, 1, 1, 0, 0, 1, 0, 1, 0, 1]
        cal = evaluator.eval_calibration(scores, labels)
        assert 0.0 <= cal.auroc <= 1.0
        assert 0.0 <= cal.brier_score <= 1.0
        assert 0.0 <= cal.ece <= 1.0

    def test_synthetic_evaluation_runs(self):
        from src.evaluation.evaluator import run_synthetic_evaluation
        ret, cal = run_synthetic_evaluation(n_queries=10)
        assert ret.mrr >= 0
        assert cal.auroc >= 0


class TestLogHubLoader:

    def test_dataset_registry_complete(self):
        from src.ingestion.loghub_loader import DATASETS
        assert "HDFS_v1" in DATASETS
        assert "Hadoop" in DATASETS
        assert "BGL" in DATASETS
        for name, spec in DATASETS.items():
            assert spec.download_url.startswith("https://zenodo.org")
            assert spec.log_file
            assert spec.log_format

    def test_hdfs_v1_url(self):
        from src.ingestion.loghub_loader import DATASETS
        spec = DATASETS["HDFS_v1"]
        assert "zenodo.org/records/8196385" in spec.download_url
        assert "HDFS_v1.zip" in spec.download_url
        assert spec.labeled is True

    def test_parse_line_generic_hdfs(self):
        from src.ingestion.loghub_loader import parse_line_generic, DATASETS
        import re
        pattern = re.compile(DATASETS["HDFS_v1"].log_format)
        raw = "081109 203518 148 INFO dfs.DataNode$PacketResponder: Receiving block blk_-1608999687919862906"
        result = parse_line_generic(raw, 0, pattern)
        assert result is not None
        assert result.level == "INFO"
        assert "blk_-1608999687919862906" in result.block_ids

    def test_parse_line_generic_hadoop(self):
        from src.ingestion.loghub_loader import parse_line_generic, DATASETS
        import re
        pattern = re.compile(DATASETS["Hadoop"].log_format)
        raw = "2015-10-17 15:37:00,806 INFO [main] org.apache.hadoop.mapreduce.Job: Running job: job_1445144423722_0020"
        result = parse_line_generic(raw, 0, pattern)
        assert result is not None
        assert result.level == "INFO"

    def test_load_csv_labels(self, tmp_path):
        from src.ingestion.loghub_loader import load_csv_labels
        label_file = tmp_path / "labels.csv"
        label_file.write_text("BlockId,Label\nblk_1,Normal\nblk_2,Anomaly\nblk_3,Normal\n")
        labels = load_csv_labels(str(label_file))
        assert labels["blk_1"] == "Normal"
        assert labels["blk_2"] == "Anomaly"
        assert len(labels) == 3

    def test_bgl_inline_labels(self):
        from src.ingestion.loghub_loader import load_bgl_inline_labels, ParsedLine
        lines = [
            ParsedLine(raw="", line_no=0, level="INFO", component="x",
                       content="msg", block_ids=[], ips=[], extra={"Label": "-"}),
            ParsedLine(raw="", line_no=1, level="ERROR", component="x",
                       content="msg", block_ids=[], ips=[], extra={"Label": "MACHINE_CHECK"}),
        ]
        labels = load_bgl_inline_labels(lines)
        assert labels[0] == "Normal"
        assert labels[1] == "Anomaly"

    def test_chunk_by_session(self):
        from src.ingestion.loghub_loader import chunk_by_session, ParsedLine
        lines = [
            ParsedLine(raw=f"line {i}", line_no=i, level="INFO",
                       component="dfs", content=f"blk_100 msg {i}",
                       block_ids=["blk_100"], ips=[], extra={})
            for i in range(20)
        ] + [
            ParsedLine(raw=f"line {i + 20}", line_no=i + 20, level="ERROR",
                       component="dfs", content=f"blk_200 error {i}",
                       block_ids=["blk_200"], ips=[], extra={})
            for i in range(10)
        ]
        labels = {"blk_100": "Normal", "blk_200": "Anomaly"}
        docs = chunk_by_session(lines, labels)
        assert len(docs) >= 2
        found_labels = {d.metadata["label"] for d in docs}
        assert "Normal" in found_labels
        assert "Anomaly" in found_labels
        assert all(d.metadata["chunking"] == "session" for d in docs)

    def test_chunk_sliding_window(self):
        from src.ingestion.loghub_loader import chunk_sliding_window, ParsedLine
        lines = [
            ParsedLine(raw=f"line {i}", line_no=i, level="INFO",
                       component="comp", content=f"blk_{i % 5} msg",
                       block_ids=[f"blk_{i % 5}"], ips=[], extra={})
            for i in range(100)
        ]
        docs = chunk_sliding_window(lines, {}, chunk_size=20, overlap=5)
        assert len(docs) > 0
        assert all("chunk_id" in d.metadata for d in docs)

    def test_load_best_available_synthetic(self, tmp_path):
        from src.ingestion.loghub_loader import LogHubLoader
        loader = LogHubLoader(data_dir=str(tmp_path))
        docs = loader.load_best_available(max_lines=500)
        assert len(docs) > 0
        assert all(d.metadata.get("dataset") == "synthetic" for d in docs)

    def test_dataset_stats(self, tmp_path):
        from src.ingestion.loghub_loader import LogHubLoader
        from langchain_core.documents import Document
        loader = LogHubLoader(data_dir=str(tmp_path))
        docs = [
            Document(page_content="log", metadata={"label": "Normal", "n_lines": 10, "dataset": "HDFS_v1"}),
            Document(page_content="log", metadata={"label": "Anomaly", "n_lines": 8, "dataset": "HDFS_v1"}),
            Document(page_content="log", metadata={"label": "Normal", "n_lines": 12, "dataset": "Hadoop"}),
        ]
        stats = loader.dataset_stats(docs)
        assert stats["total_chunks"] == 3
        assert stats["label_distribution"]["Anomaly"] == 1
        assert round(stats["anomaly_rate"], 4) == round(1 / 3, 4)
        assert stats["total_lines"] == 30

    def test_load_multiple_unique_chunk_ids(self, tmp_path):
        from src.ingestion.loghub_loader import LogHubLoader
        loader = LogHubLoader(data_dir=str(tmp_path))
        docs = loader.load_multiple(["HDFS_v1", "Hadoop"], max_lines_each=200)
        chunk_ids = [d.metadata["chunk_id"] for d in docs]
        assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be globally unique"


class TestBerryAdapter:

    def test_build_evidence_pack(self):
        from src.confidence.berry_adapter import build_evidence_pack
        docs = ["line A\nline B\nline C", "line D\nline E"]
        pack = build_evidence_pack(docs)
        assert len(pack) == 5
        assert pack[0] == {"sid": "S0", "text": "line A"}
        assert pack[4] == {"sid": "S4", "text": "line E"}
        # All sids unique
        sids = [p["sid"] for p in pack]
        assert len(sids) == len(set(sids))

    def test_rewrite_citations(self):
        from src.confidence.berry_adapter import rewrite_citations_to_spans
        docs = ["line 0\nline 1\nline 2\nline 3\nline 4"]
        response = "DataNode failed [chunk_2] due to IOException [Line4]"
        rewritten, pack = rewrite_citations_to_spans(response, docs)
        assert "[S" in rewritten
        assert "[chunk_" not in rewritten
        assert "[Line" not in rewritten
        assert len(pack) == 5

    def test_rewrite_preserves_sx_citations(self):
        from src.confidence.berry_adapter import rewrite_citations_to_spans
        docs = ["alpha\nbeta\ngamma"]
        response = "Root cause [S1] confirmed by trace [S2]"
        rewritten, pack = rewrite_citations_to_spans(response, docs)
        # [S1] and [S2] should survive unchanged
        assert "[S1]" in rewritten
        assert "[S2]" in rewritten

    def test_parse_reasoning_steps(self):
        from src.confidence.berry_adapter import parse_reasoning_steps, build_evidence_pack
        docs = ["alpha\nbeta\ngamma"]
        pack = build_evidence_pack(docs)
        response = (
            "1) DataNode failed to write block [S0]\n"
            "2) IOException raised at PacketResponder [S1]\n"
            "3) Block replication incomplete"
        )
        steps = parse_reasoning_steps(response, pack)
        assert len(steps) >= 2
        assert steps[0]["idx"] == 0
        assert "S0" in steps[0]["cites"]
        assert "S1" in steps[1]["cites"]
        assert all("claim" in s for s in steps)

    def test_strawberry_client_fallback(self):
        """When Strawberry unavailable, fallback returns valid structure."""
        from src.confidence.berry_adapter import StrawberryClient
        client = StrawberryClient()
        # Force fallback
        result = client._fallback("response with [S0] citation")
        assert "grounding_score" in result
        assert 0.0 <= result["grounding_score"] <= 1.0
        assert "flagged" in result
        assert result["source"] == "fallback"

    def test_run_berry_verification_fallback(self):
        """Full verification pass with unavailable client."""
        from src.confidence.berry_adapter import run_berry_verification, StrawberryClient
        client = StrawberryClient()
        # Force unavailable
        client._mode = "unavailable"
        result = run_berry_verification(
            response="DataNode failed [chunk_0]",
            context_docs=["DataNode IOException block write failure"],
            client=client,
        )
        assert 0.0 <= result.grounding_score <= 1.0
        assert result.source == "fallback"

    def test_berry_enhanced_scorer_fallback(self):
        """BerryEnhancedScorer works correctly in fallback mode."""
        from src.confidence.berry_adapter import BerryEnhancedScorer
        scorer = BerryEnhancedScorer(
            weight_grounding=0.40,
            weight_consistency=0.35,
            weight_citation=0.25,
        )
        # Force client to unavailable mode
        scorer._client._mode = "unavailable"
        r1 = "DataNode IOException [S0] block replication failed [S1]"
        r2 = "DataNode error [S0] IOException block failed [S1]"
        ctx = ["DataNode IOException block replication", "block write failed PacketResponder"]
        result = scorer.score(r1, r2, ctx)
        assert 0.0 <= result.score <= 1.0
        assert result.verdict in {"suggest", "review", "abstain"}
        assert result.berry.source == "fallback"

    def test_berry_flagged_caps_score(self):
        """If Berry flags a hallucination and is available, score must be < threshold_suggest."""
        from src.confidence.berry_adapter import (
            BerryEnhancedScorer, BerryResult
        )
        import unittest.mock as mock

        scorer = BerryEnhancedScorer(threshold_suggest=0.75)
        # Simulate available strawberry that flags a hallucination
        flagged_result = BerryResult(
            grounding_score=0.9, flagged=True, budget_gap_bits=8.0,
            claims_verified=0, claims_total=2, trace_ok=False,
            source="strawberry",
        )
        with mock.patch(
            "src.confidence.berry_adapter.run_berry_verification",
            return_value=flagged_result
        ):
            scorer._client._mode = "python"  # pretend available
            result = scorer.score(
                "Some response [S0]",
                "Another response [S0]",
                ["some context log line here"],
            )
        assert result.score < 0.75, "Flagged response must not reach suggest threshold"
        assert result.verdict in {"review", "abstain"}

    def test_berry_scorer_weight_validation(self):
        from src.confidence.berry_adapter import BerryEnhancedScorer
        with pytest.raises(ValueError):
            BerryEnhancedScorer(weight_grounding=0.5, weight_consistency=0.5, weight_citation=0.5)

    def test_berry_result_explain(self):
        from src.confidence.berry_adapter import BerryConfidenceResult, BerryResult
        berry = BerryResult(
            grounding_score=0.85, flagged=False, budget_gap_bits=1.2,
            claims_verified=3, claims_total=4, trace_ok=True,
            source="strawberry",
        )
        result = BerryConfidenceResult(
            score=0.78, grounding=0.7, consistency=0.8, citation=0.85,
            berry=berry,
            weights={"grounding": 0.4, "consistency": 0.35, "citation": 0.25},
            verdict="suggest",
        )
        explanation = result.explain()
        assert "SUGGEST" in explanation
        assert "strawberry" in explanation
        assert "3/4" in explanation


class TestAgentIntegration:

    def test_full_pipeline_mock(self):
        """End-to-end test with mock LLM and synthetic data."""
        from src.ingestion.ingestor import load_or_generate
        from src.retrieval.hybrid_retriever import build_retriever
        from src.graph.knowledge_graph import LogKnowledgeGraph
        from src.agent.llm_wrapper import TraceOpsLLM
        from src.confidence.scorer import ConfidenceScorer
        from src.agent.graph_agent import build_traceops_graph, TraceOpsAgent

        # Ingest synthetic data
        docs = load_or_generate("/nonexistent", chunk_size=10, overlap=2)
        docs = docs[:20]  # Keep small for speed

        # Build retriever (no reranker for speed)
        retriever = build_retriever(docs, reranker_model=None, enable_compression=False)

        # Build KG
        kg = LogKnowledgeGraph()
        kg.build(docs)

        # Mock LLM
        llm = TraceOpsLLM(provider="mock")

        # Scorer
        scorer = ConfidenceScorer()

        # Build and run agent
        graph = build_traceops_graph(retriever, kg, llm, scorer)
        agent = TraceOpsAgent(graph)

        state = agent.run("Why are DataNode writes failing?")

        assert state["query"] == "Why are DataNode writes failing?"
        assert len(state["retrieved_docs"]) > 0
        assert isinstance(state["evidence_pack"], list)
        assert all("sid" in s and "text" in s for s in state["evidence_pack"])
        assert state["response_primary"] != ""
        assert state["confidence_result"] is not None
        assert state["policy_output"] is not None
        assert state["final_answer"] != ""
        assert state["policy_output"].action in {"suggest", "review", "abstain"}

# =============================================================================
# MCP Server
# =============================================================================


class TestMCPPipeline:
    """
    Tests for the TraceOpsPipeline wrapper used by the MCP server.
    Uses synthetic data so no real models or network calls are required.
    """

    @pytest.fixture(scope="class")
    def pipeline(self):
        """Initialised pipeline backed by synthetic data + mock LLM."""
        from src.mcp_server.pipeline import TraceOpsPipeline

        p = TraceOpsPipeline()
        # Bypass full init — inject components directly for speed.
        from src.ingestion.ingestor import load_or_generate
        from src.retrieval.hybrid_retriever import build_retriever
        from src.graph.knowledge_graph import LogKnowledgeGraph
        from src.agent.llm_wrapper import TraceOpsLLM
        from src.confidence.scorer import ConfidenceScorer
        from src.agent.graph_agent import build_traceops_graph, TraceOpsAgent

        docs = load_or_generate("/nonexistent", chunk_size=10, overlap=2)
        docs = docs[:30]
        p._documents = docs

        p.retriever = build_retriever(docs, reranker_model=None, enable_compression=False)
        p.kg = LogKnowledgeGraph()
        p.kg.build(docs)
        p.llm = TraceOpsLLM(provider="mock")
        p.scorer = ConfidenceScorer()

        compiled = build_traceops_graph(p.retriever, p.kg, p.llm, p.scorer)
        p.agent = TraceOpsAgent(compiled)
        p._ready = True
        return p

    # ── retrieve_logs ─────────────────────────────────────────────────────────

    def test_retrieve_logs_returns_valid_json(self, pipeline):
        import json
        raw = pipeline.retrieve_logs("IOException DataNode", top_k=3)
        data = json.loads(raw)
        assert "query" in data
        assert "results" in data
        assert len(data["results"]) <= 3
        for r in data["results"]:
            assert "rank" in r
            assert "score" in r
            assert "text" in r

    def test_retrieve_logs_top_k_respected(self, pipeline):
        import json
        raw = pipeline.retrieve_logs("block replication", top_k=1)
        data = json.loads(raw)
        assert len(data["results"]) <= 1

    # ── score_confidence ──────────────────────────────────────────────────────

    def test_score_confidence_structure(self, pipeline):
        import json
        ctx = ["081109 ERROR DataNode: IOException blk_123", "INFO NameNode: replication"]
        raw = pipeline.score_confidence(
            response1="The DataNode failed due to IOException.",
            response2="IOException caused DataNode failure.",
            context_docs=ctx,
        )
        data = json.loads(raw)
        assert "score" in data
        assert "verdict" in data
        assert data["verdict"] in {"suggest", "review", "abstain"}
        assert "breakdown" in data
        bd = data["breakdown"]
        assert all(k in bd for k in ("grounding", "consistency", "citation"))
        assert 0.0 <= data["score"] <= 1.0

    def test_score_confidence_empty_context(self, pipeline):
        import json
        raw = pipeline.score_confidence("a", "b", [])
        data = json.loads(raw)
        assert data["score"] == 0.0
        assert data["verdict"] == "abstain"

    # ── knowledge_graph_context ───────────────────────────────────────────────

    def test_kg_context_returns_json(self, pipeline):
        import json
        raw = pipeline.knowledge_graph_context("DataNode IOException")
        data = json.loads(raw)
        assert "query" in data
        assert "kg_summary" in data
        assert "context" in data

    # ── list_anomalies ────────────────────────────────────────────────────────

    def test_list_anomalies_structure(self, pipeline):
        import json
        raw = pipeline.list_anomalies(limit=5)
        data = json.loads(raw)
        assert "anomalies" in data
        assert "total_found" in data
        assert len(data["anomalies"]) <= 5

    # ── run_agent_query ───────────────────────────────────────────────────────

    def test_run_agent_query_full_pipeline(self, pipeline):
        import json
        raw = pipeline.run_agent_query("Why is the DataNode failing?")
        data = json.loads(raw)
        assert "query" in data
        assert "final_answer" in data
        assert "policy" in data
        assert data["policy"]["action"] in {"suggest", "review", "abstain"}
        assert 0.0 <= data["policy"]["confidence"] <= 1.0


class TestMCPToolSchemas:
    """Verify tool schemas are valid and match expected structure."""

    def test_tools_are_defined(self):
        from src.mcp_server.server import TOOLS
        assert len(TOOLS) == 6  # retrieve_logs, score_confidence, run_agent_query,
        #                          knowledge_graph_context, list_anomalies, pipeline_status

    def test_all_tools_have_required_fields(self):
        from src.mcp_server.server import TOOLS
        for tool in TOOLS:
            assert tool.name, f"Tool missing name: {tool}"
            assert tool.description, f"Tool {tool.name!r} missing description"
            assert tool.inputSchema, f"Tool {tool.name!r} missing inputSchema"

    def test_retrieve_logs_schema(self):
        from src.mcp_server.server import TOOLS
        tool = next(t for t in TOOLS if t.name == "retrieve_logs")
        props = tool.inputSchema["properties"]
        assert "query" in props
        assert "top_k" in props
        assert tool.inputSchema["required"] == ["query"]

    def test_score_confidence_schema(self):
        from src.mcp_server.server import TOOLS
        tool = next(t for t in TOOLS if t.name == "score_confidence")
        props = tool.inputSchema["properties"]
        assert all(k in props for k in ("response1", "response2", "context_docs"))

    def test_run_agent_query_schema(self):
        from src.mcp_server.server import TOOLS
        tool = next(t for t in TOOLS if t.name == "run_agent_query")
        assert "query" in tool.inputSchema["properties"]
        assert tool.inputSchema["required"] == ["query"]
