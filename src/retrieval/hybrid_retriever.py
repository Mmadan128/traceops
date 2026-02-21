# src/retrieval/hybrid_retriever.py
# BM25 + FAISS hybrid retrieval with RRF fusion, cross-encoder reranking, and context compression.

import logging
import pickle
import os
from typing import List, Tuple, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    """Simple whitespace + lowercase tokeniser. Log-appropriate."""
    return text.lower().split()


# ---------------------------------------------------------------------------
# FAISS Index
# ---------------------------------------------------------------------------

class FAISSIndex:
    """FAISS flat L2 index backed by sentence-transformers embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index: Optional[faiss.IndexFlatL2] = None
        self.documents: List[Document] = []
        self.dim: int = 0

    def build(self, documents: List[Document]) -> None:
        """Encode all documents and build FAISS index."""
        logger.info(f"Building FAISS index for {len(documents)} documents...")
        self.documents = documents
        texts = [d.page_content for d in documents]
        embeddings = self.model.encode(texts, show_progress_bar=True, batch_size=64)
        embeddings = np.array(embeddings, dtype="float32")
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(embeddings)
        logger.info(f"FAISS index built: {self.index.ntotal} vectors, dim={self.dim}")

    def save(self, index_path: str, docs_path: str) -> None:
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(self.index, index_path)
        with open(docs_path, "wb") as f:
            pickle.dump(self.documents, f)

    def load(self, index_path: str, docs_path: str) -> None:
        self.index = faiss.read_index(index_path)
        with open(docs_path, "rb") as f:
            self.documents = pickle.load(f)
        self.dim = self.index.d
        logger.info(f"Loaded FAISS index: {self.index.ntotal} vectors")

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """Returns [(doc, l2_distance), ...]"""
        if self.index is None:
            raise RuntimeError("FAISS index not built/loaded.")
        q_emb = np.array(self.model.encode([query]), dtype="float32")
        distances, indices = self.index.search(q_emb, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0:
                results.append((self.documents[idx], float(dist)))
        return results

    def add_documents(self, documents: List[Document]) -> None:
        """
        Incrementally add new documents to an already-built FAISS index.
        Assigns chunk_ids starting after the current highest id to avoid collisions.
        """
        if not documents:
            return
        # Offset new chunk IDs so they don't collide with existing ones
        existing_ids = {d.metadata.get("chunk_id", -1) for d in self.documents}
        next_id = max(existing_ids, default=-1) + 1
        for i, doc in enumerate(documents):
            if doc.metadata.get("chunk_id") is None or doc.metadata["chunk_id"] in existing_ids:
                doc.metadata["chunk_id"] = next_id + i

        texts = [d.page_content for d in documents]
        embeddings = self.model.encode(texts, show_progress_bar=False, batch_size=64)
        embeddings = np.array(embeddings, dtype="float32")
        self.index.add(embeddings)
        self.documents.extend(documents)
        logger.debug(f"[FAISSIndex] added {len(documents)} docs → total {self.index.ntotal}")

    def embed_query(self, query: str) -> np.ndarray:
        return np.array(self.model.encode([query]), dtype="float32")[0]


# ---------------------------------------------------------------------------
# BM25 Index
# ---------------------------------------------------------------------------

class BM25Index:
    """Wraps rank-bm25 BM25Okapi with document storage."""

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Document] = []
        self.tokenized_corpus: List[List[str]] = []

    def build(self, documents: List[Document]) -> None:
        logger.info(f"Building BM25 index for {len(documents)} documents...")
        self.documents = documents
        self.tokenized_corpus = [tokenize(d.page_content) for d in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info("BM25 index built.")

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump((self.bm25, self.documents, self.tokenized_corpus), f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.bm25, self.documents, self.tokenized_corpus = pickle.load(f)

    def add_documents(self, documents: List[Document]) -> None:
        """
        Incrementally add new documents by appending and rebuilding the BM25 index.
        BM25Okapi does not support online updates; a full rebuild is required,
        but it is fast — O(N) where N is total corpus size.
        """
        if not documents:
            return
        self.documents.extend(documents)
        self.tokenized_corpus.extend(tokenize(d.page_content) for d in documents)
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.debug(f"[BM25Index] rebuilt with {len(self.documents)} docs")

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """Returns [(doc, bm25_score), ...]"""
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built/loaded.")
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.documents[i], float(scores[i])) for i in top_indices]


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[Document, float]]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[Tuple[Document, float]]:
    """Fuse ranked lists via RRF (Cormack et al., 2009). k=60 is the standard constant."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict = {}   # doc_id -> rrf_score
    doc_map: dict = {}  # doc_id -> Document

    for ranked, w in zip(ranked_lists, weights):
        for rank, (doc, _) in enumerate(ranked):
            doc_id = doc.metadata.get("chunk_id", id(doc))
            rrf = w / (k + rank + 1)
            scores[doc_id] = scores.get(doc_id, 0.0) + rrf
            doc_map[doc_id] = doc

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc_map[did], score) for did, score in fused]


# ---------------------------------------------------------------------------
# Cross-Encoder Reranker
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """Second-pass reranking with a cross-encoder (query, doc) scorer."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        if not candidates:
            return []
        pairs = [(query, doc.page_content[:512]) for doc, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(
            zip([doc for doc, _ in candidates], scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(doc, float(score)) for doc, score in ranked[:top_k]]


# ---------------------------------------------------------------------------
# Context Compressor
# ---------------------------------------------------------------------------

class ContextCompressor:
    """Trims each retrieved chunk to the most query-relevant lines within a token budget."""

    def __init__(self, max_tokens: int = 512):
        self.max_tokens = max_tokens

    def compress(self, query: str, documents: List[Tuple[Document, float]]) -> List[Document]:
        query_tokens = set(tokenize(query))
        compressed = []
        for doc, score in documents:
            lines = doc.page_content.split("\n")
            scored_lines = []
            for line in lines:
                line_tokens = set(tokenize(line))
                overlap = len(query_tokens & line_tokens) / max(len(query_tokens), 1)
                scored_lines.append((line, overlap))
            scored_lines.sort(key=lambda x: x[1], reverse=True)

            # Keep top lines up to token budget
            kept = []
            token_count = 0
            for line, _ in scored_lines:
                n = len(line.split())
                if token_count + n > self.max_tokens:
                    break
                kept.append(line)
                token_count += n

            compressed_text = "\n".join(kept)
            new_doc = Document(
                page_content=compressed_text,
                metadata={**doc.metadata, "compressed": True, "retrieval_score": score},
            )
            compressed.append(new_doc)
        return compressed


# ---------------------------------------------------------------------------
# HybridRetriever — public interface
# ---------------------------------------------------------------------------

class HybridRetriever:
    """
    Main retrieval interface: BM25 + FAISS → RRF → reranker → compressor.
    """

    def __init__(
        self,
        faiss_index: FAISSIndex,
        bm25_index: BM25Index,
        reranker: Optional[CrossEncoderReranker] = None,
        compressor: Optional[ContextCompressor] = None,
        bm25_weight: float = 0.4,
        dense_weight: float = 0.6,
        bm25_top_k: int = 10,
        dense_top_k: int = 10,
        rerank_top_k: int = 5,
    ):
        self.faiss_index = faiss_index
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.compressor = compressor
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k
        self.rerank_top_k = rerank_top_k

    def retrieve(self, query: str, final_k: int = 5) -> List[Tuple[Document, float]]:
        """Full pipeline: BM25 + FAISS → RRF → rerank → compress. Returns top-k."""
        bm25_results = self.bm25_index.search(query, self.bm25_top_k)
        faiss_results = self.faiss_index.search(query, self.dense_top_k)
        logger.debug(f"BM25={len(bm25_results)}, FAISS={len(faiss_results)}")

        fused = reciprocal_rank_fusion(
            [bm25_results, faiss_results],
            weights=[self.bm25_weight, self.dense_weight],
        )

        if self.reranker and fused:
            fused = self.reranker.rerank(query, fused[:20], top_k=self.rerank_top_k)

        top_results = fused[:final_k]

        if self.compressor and top_results:
            compressed = self.compressor.compress(query, top_results)
            return [(doc, score) for doc, (_, score) in zip(compressed, top_results)]

        return top_results

    def get_raw_documents(self, query: str, final_k: int = 5) -> List[Document]:
        """Convenience: return just the Document objects."""
        return [doc for doc, _ in self.retrieve(query, final_k)]

    def add_documents(self, documents: List[Document]) -> None:
        """
        Incrementally index new documents into both FAISS and BM25.
        Call this after `LogStreamWatcher.get_new_chunks()` yields new data.
        """
        if not documents:
            return
        self.faiss_index.add_documents(documents)
        self.bm25_index.add_documents(documents)
        logger.info(f"[HybridRetriever] indexed {len(documents)} new docs "
                    f"→ corpus size={len(self.faiss_index.documents)}")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_retriever(
    documents: List[Document],
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    reranker_model: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    enable_compression: bool = True,
    compression_max_tokens: int = 512,
    bm25_weight: float = 0.4,
    dense_weight: float = 0.6,
) -> HybridRetriever:
    """Build and return a fully configured HybridRetriever from documents."""
    faiss_idx = FAISSIndex(embedding_model)
    faiss_idx.build(documents)

    bm25_idx = BM25Index()
    bm25_idx.build(documents)

    reranker = CrossEncoderReranker(reranker_model) if reranker_model else None
    compressor = ContextCompressor(compression_max_tokens) if enable_compression else None

    return HybridRetriever(
        faiss_index=faiss_idx,
        bm25_index=bm25_idx,
        reranker=reranker,
        compressor=compressor,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
    )
