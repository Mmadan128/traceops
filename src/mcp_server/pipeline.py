
import json
import logging
import os
from typing import Optional

logger = logging.getLogger("traceops.mcp.pipeline")


class TraceOpsPipeline:

    def __init__(self):
        self.retriever = None
        self.kg = None
        self.llm = None
        self.scorer = None
        self.agent = None
        self._documents = []
        self._ready = False

    def init(
        self,
        dataset: str = "HDFS_v1",
        data_dir: str = "data",
        max_lines: int = int(os.getenv("TRACEOPS_MAX_LINES", "50000")),
        llm_provider: str = os.getenv("TRACEOPS_LLM_PROVIDER", "ollama"),
        llm_model: Optional[str] = os.getenv("TRACEOPS_LLM_MODEL") or None,
    ) -> None:
        if self._ready:
            return

        logger.info("Loading log corpus…")
        from src.ingestion.loghub_loader import LogHubLoader

        loader = LogHubLoader(data_dir=data_dir)
        try:
            self._documents = loader.load(
                dataset,
                chunk_size=20,
                overlap=5,
                max_lines=max_lines,
                session_chunking=True,
            )
        except Exception as exc:
            logger.warning(f"LogHub load failed ({exc}), using synthetic fallback.")
            self._documents = loader._synthetic_fallback(
                chunk_size=20, overlap=5, max_lines=5000
            )
        logger.info(f"Loaded {len(self._documents)} document chunks.")

        logger.info("Building hybrid retriever…")
        from src.retrieval.hybrid_retriever import build_retriever

        self.retriever = build_retriever(
            documents=self._documents,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
            enable_compression=True,
            compression_max_tokens=512,
            bm25_weight=0.4,
            dense_weight=0.6,
        )

        logger.info("Building knowledge graph…")
        from src.graph.knowledge_graph import LogKnowledgeGraph

        self.kg = LogKnowledgeGraph()
        self.kg.build(self._documents)

        logger.info(f"Loading LLM: {llm_provider}/{llm_model or 'default'}…")
        from src.agent.llm_wrapper import TraceOpsLLM

        self.llm = TraceOpsLLM(
            provider=llm_provider,
            model=llm_model,
            temperature_reason=0.3,
            temperature_consistency=0.7,
        )

        try:
            from src.confidence.berry_adapter import BerryEnhancedScorer

            self.scorer = BerryEnhancedScorer(
                weight_grounding=0.40,
                weight_consistency=0.35,
                weight_citation=0.25,
                threshold_suggest=0.75,
                threshold_review=0.40,
                embedder=self.retriever.faiss_index.model,
            )
        except ImportError:
            from src.confidence.scorer import ConfidenceScorer

            self.scorer = ConfidenceScorer(
                weight_grounding=0.40,
                weight_consistency=0.35,
                weight_citation=0.25,
                threshold_suggest=0.75,
                threshold_review=0.40,
                embedder=self.retriever.faiss_index.model,
            )

        logger.info("Compiling LangGraph agent…")
        from src.agent.graph_agent import build_traceops_graph, TraceOpsAgent

        compiled = build_traceops_graph(
            retriever=self.retriever,
            kg=self.kg,
            llm=self.llm,
            scorer=self.scorer,
            threshold_suggest=0.75,
            threshold_review=0.40,
            top_k=5,
        )
        self.agent = TraceOpsAgent(compiled)
        self._ready = True
        logger.info("TraceOps pipeline ready.")

    def retrieve_logs(self, query: str, top_k: int = 5) -> str:
        results = self.retriever.retrieve(query, final_k=top_k)
        payload = []
        for rank, (doc, score) in enumerate(results):
            payload.append(
                {
                    "rank": rank + 1,
                    "score": round(float(score), 4),
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "label": doc.metadata.get("label", "unknown"),
                    "session": doc.metadata.get("session_id"),
                    "text": doc.page_content[:800],
                }
            )
        return json.dumps({"query": query, "results": payload}, indent=2)

    def score_confidence(
        self,
        response1: str,
        response2: str,
        context_docs: list[str],
    ) -> str:
        result = self.scorer.score(
            response1=response1,
            response2=response2,
            context_docs=context_docs,
        )
        return json.dumps(
            {
                "score": round(result.score, 4),
                "verdict": result.verdict,
                "breakdown": {
                    "grounding": round(result.grounding, 4),
                    "consistency": round(result.consistency, 4),
                    "citation": round(result.citation, 4),
                },
                "weights": result.weights,
            },
            indent=2,
        )

    def run_agent_query(self, query: str) -> str:
        state = self.agent.run(query)
        po = state.get("policy_output")
        conf = state.get("confidence_result")
        output: dict = {
            "query": query,
            "final_answer": state.get("final_answer", ""),
            "n_docs_retrieved": len(state.get("retrieved_docs", [])),
            "error": state.get("error"),
        }
        if po:
            output["policy"] = {
                "action": po.action,
                "confidence": round(po.confidence, 4),
                "requires_human_review": po.requires_human_review,
                "confidence_breakdown": po.confidence_breakdown,
                "citations": po.citations,
            }
        if conf:
            output["confidence_score"] = round(conf.score, 4)
        return json.dumps(output, indent=2)

    def knowledge_graph_context(self, query: str) -> str:
        ctx = self.kg.context_for_query(query)
        summary = self.kg.summary()
        return json.dumps(
            {"query": query, "kg_summary": summary, "context": ctx[:2000]},
            indent=2,
        )

    def list_anomalies(self, limit: int = 10) -> str:
        anomalies = [
            d
            for d in self._documents
            if str(d.metadata.get("label", "")).lower() in ("anomaly", "1", "true")
        ][:limit]
        payload = [
            {
                "chunk_id": d.metadata.get("chunk_id"),
                "session": d.metadata.get("session_id"),
                "label": d.metadata.get("label"),
                "text": d.page_content[:600],
            }
            for d in anomalies
        ]
        return json.dumps(
            {"total_found": len(payload), "limit": limit, "anomalies": payload},
            indent=2,
        )
