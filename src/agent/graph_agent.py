# src/agent/graph_agent.py
# LangGraph state machine: retrieve → reason → confidence → policy → output

import logging
from typing import TypedDict, List, Optional, Any
from dataclasses import asdict

from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from src.retrieval.hybrid_retriever import HybridRetriever
from src.graph.knowledge_graph import LogKnowledgeGraph
from src.agent.llm_wrapper import TraceOpsLLM
from src.confidence.scorer import ConfidenceScorer, ConfidenceResult
from src.policy.branching import apply_policy, PolicyOutput

# Berry/Strawberry scorer is optional — imported lazily in make_confidence_node

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    # Input
    query: str

    # After Retrieve
    retrieved_docs: List[Document]
    kg_context: str
    context_text: str        # Flattened text from retrieved docs
    evidence_pack: List      # Strawberry Evidence Pack: [{"sid": "S0", "text": "..."}]

    # After Reason
    response_primary: str
    response_secondary: str  # second sample for self-consistency

    # After Confidence_Estimation
    confidence_result: Optional[Any]   # BerryConfidenceResult or ConfidenceResult

    # After Policy_Decision
    policy_output: Optional[Any]       # PolicyOutput dataclass

    # Final
    final_answer: str
    error: Optional[str]


def make_retrieve_node(retriever: HybridRetriever, kg: LogKnowledgeGraph, top_k: int = 5):
    def retrieve(state: AgentState) -> AgentState:
        query = state["query"]
        logger.info(f"[RETRIEVE] query={query[:80]}")

        try:
            results = retriever.retrieve(query, final_k=top_k)
            docs = [doc for doc, _ in results]
            context_text = "\n\n---\n\n".join(
                f"[S{i}] {doc.page_content}"   # span-indexed for Strawberry
                for i, doc in enumerate(docs)
            )
            kg_context = kg.context_for_query(query)

            # Build Strawberry Evidence Pack up front so confidence node can use it
            from src.confidence.berry_adapter import build_evidence_pack
            evidence_pack = build_evidence_pack([d.page_content for d in docs])

        except Exception as e:
            logger.error(f"[RETRIEVE] failed: {e}")
            docs = []
            context_text = ""
            kg_context = ""
            evidence_pack = []
            return {**state, "retrieved_docs": docs, "context_text": context_text,
                    "kg_context": kg_context, "evidence_pack": evidence_pack,
                    "error": str(e)}

        logger.info(f"[RETRIEVE] {len(docs)} docs, {len(evidence_pack)} spans, KG={len(kg_context)}c")
        return {
            **state,
            "retrieved_docs": docs,
            "context_text": context_text,
            "kg_context": kg_context,
            "evidence_pack": evidence_pack,
            "error": None,
        }
    return retrieve


def make_reason_node(llm: TraceOpsLLM, temp_primary: float = 0.3, temp_secondary: float = 0.7):
    def reason(state: AgentState) -> AgentState:
        query = state["query"]
        context = state["context_text"]
        kg_context = state["kg_context"]
        logger.info(f"[REASON] generating primary + secondary responses")

        if not context.strip():
            logger.warning("[REASON] no context — responses will be low-confidence")

        try:
            r1, r2 = llm.self_consistency_pair(
                query=query,
                context=context or "No relevant logs found.",
                temp_primary=temp_primary,
                temp_secondary=temp_secondary,
            )
        except Exception as e:
            logger.error(f"[REASON] failed: {e}")
            r1 = r2 = f"[LLM ERROR: {e}]"

        return {**state, "response_primary": r1, "response_secondary": r2}
    return reason


def make_confidence_node(scorer):
    def estimate_confidence(state: AgentState) -> AgentState:
        logger.info("[CONFIDENCE] computing score")
        doc_texts = [d.page_content for d in state["retrieved_docs"]]
        try:
            result = scorer.score(
                response1=state["response_primary"],
                response2=state["response_secondary"],
                context_docs=doc_texts,
            )
        except Exception as e:
            logger.error(f"[CONFIDENCE] failed: {e}")
            from src.confidence.scorer import ConfidenceResult
            result = ConfidenceResult(
                score=0.0, grounding=0.0, consistency=0.0, citation=0.0,
                weights={"grounding": 0.4, "consistency": 0.35, "citation": 0.25},
                verdict="abstain",
            )

        logger.info(f"[CONFIDENCE] score={result.score:.3f}, verdict={result.verdict}")
        return {**state, "confidence_result": result}
    return estimate_confidence


def make_policy_node(threshold_suggest: float = 0.75, threshold_review: float = 0.40):
    def policy_decision(state: AgentState) -> AgentState:
        result: ConfidenceResult = state["confidence_result"]
        logger.info(f"[POLICY] score={result.score:.3f} → {result.verdict}")

        output = apply_policy(
            confidence_result=result,
            primary_response=state["response_primary"],
            query=state["query"],
            threshold_suggest=threshold_suggest,
            threshold_review=threshold_review,
            metadata={"n_docs": len(state["retrieved_docs"])},
        )
        return {**state, "policy_output": output}
    return policy_decision


def output_suggest(state: AgentState) -> AgentState:
    po: PolicyOutput = state["policy_output"]
    logger.info("[OUTPUT] SUGGEST")
    return {**state, "final_answer": str(po)}


def output_review(state: AgentState) -> AgentState:
    po: PolicyOutput = state["policy_output"]
    logger.info("[OUTPUT] REVIEW (human validation required)")
    return {**state, "final_answer": str(po)}


def output_abstain(state: AgentState) -> AgentState:
    po: PolicyOutput = state["policy_output"]
    logger.info("[OUTPUT] ABSTAIN")
    return {**state, "final_answer": str(po)}


def policy_router(state: AgentState) -> str:
    """
    Conditional edge: routes to one of three output nodes based on verdict.
    This is the single branching point in the state machine.
    """
    result: ConfidenceResult = state["confidence_result"]
    return result.verdict  # "suggest" | "review" | "abstain"


def build_traceops_graph(
    retriever: HybridRetriever,
    kg: LogKnowledgeGraph,
    llm: TraceOpsLLM,
    scorer: ConfidenceScorer,
    threshold_suggest: float = 0.75,
    threshold_review: float = 0.40,
    top_k: int = 5,
) -> StateGraph:
    """Compile and return the LangGraph state machine."""
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", make_retrieve_node(retriever, kg, top_k))
    graph.add_node("reason", make_reason_node(llm))
    graph.add_node("confidence_estimation", make_confidence_node(scorer))
    graph.add_node("policy_decision", make_policy_node(threshold_suggest, threshold_review))
    graph.add_node("output_suggest", output_suggest)
    graph.add_node("output_review", output_review)
    graph.add_node("output_abstain", output_abstain)

    graph.add_edge("retrieve", "reason")
    graph.add_edge("reason", "confidence_estimation")
    graph.add_edge("confidence_estimation", "policy_decision")
    graph.add_conditional_edges(
        "policy_decision",
        policy_router,
        {"suggest": "output_suggest", "review": "output_review", "abstain": "output_abstain"},
    )
    graph.add_edge("output_suggest", END)
    graph.add_edge("output_review", END)
    graph.add_edge("output_abstain", END)
    graph.set_entry_point("retrieve")

    return graph.compile()


class TraceOpsAgent:

    def __init__(self, compiled_graph):
        self.graph = compiled_graph

    def run(self, query: str) -> AgentState:
        """Run the full pipeline, returning the final state."""
        initial_state: AgentState = {
            "query": query,
            "retrieved_docs": [],
            "kg_context": "",
            "context_text": "",
            "evidence_pack": [],
            "response_primary": "",
            "response_secondary": "",
            "confidence_result": None,
            "policy_output": None,
            "final_answer": "",
            "error": None,
        }
        return self.graph.invoke(initial_state)

    def run_and_explain(self, query: str) -> str:
        """Run and return a human-readable explanation of all stages."""
        state = self.run(query)
        conf: ConfidenceResult = state.get("confidence_result")
        po: PolicyOutput = state.get("policy_output")

        parts = [
            f"=== TraceOps Agent Output ===",
            f"Query: {query}",
            f"",
            f"--- Retrieved {len(state['retrieved_docs'])} chunks ---",
            f"",
            f"--- Confidence ---",
        ]

        if conf:
            from src.confidence.scorer import ConfidenceScorer
            tmp_scorer = ConfidenceScorer()
            parts.append(tmp_scorer.explain(conf))

        parts.append(f"--- Final Answer ---")
        parts.append(state.get("final_answer", ""))

        if state.get("error"):
            parts.append(f"\n[ERROR] {state['error']}")

        return "\n".join(parts)
