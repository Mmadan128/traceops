# config.py — all tunable parameters in one place

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RetrievalConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    faiss_index_path: str = "data/faiss.index"
    top_k_dense: int = 10
    bm25_top_k: int = 10
    bm25_weight: float = 0.4
    dense_weight: float = 0.6
    reranker_model: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_k: int = 5
    compression_max_tokens: int = 512


@dataclass
class LLMConfig:
    # provider: ollama | google | huggingface | openai | anthropic | lmstudio
    provider: str = "ollama"
    # model name — each provider has a default, override as needed
    model: str = "mistral"
    temperature_reason: float = 0.3
    temperature_consistency: float = 0.7


@dataclass
class ConfidenceConfig:
    # weights must sum to 1.0
    weight_grounding: float = 0.40
    weight_consistency: float = 0.35
    weight_citation: float = 0.25
    threshold_suggest: float = 0.75
    threshold_review: float = 0.40


@dataclass
class KnowledgeGraphConfig:
    graph_path: str = "data/kg.gpickle"
    max_hops: int = 2


@dataclass
class DataConfig:
    dataset: str = "HDFS_v1"
    data_dir: str = "data"
    hdfs_log_path: str = "data/HDFS_v1/HDFS.log"
    hdfs_label_path: str = "data/HDFS_v1/anomaly_label.csv"
    extra_datasets: list = field(default_factory=list)
    auto_download: bool = False
    session_chunking: bool = True
    chunk_size: int = 20
    chunk_overlap: int = 5
    max_lines: int = 100_000


@dataclass
class EvaluationConfig:
    k_values: list = field(default_factory=lambda: [1, 3, 5, 10])
    calibration_bins: int = 10


@dataclass
class TraceOpsConfig:
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    kg: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


# Singleton
CONFIG = TraceOpsConfig()
