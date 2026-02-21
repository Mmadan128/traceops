# src/graph/knowledge_graph.py
# NetworkX knowledge graph built from log chunks: entities as nodes, co-occurrence as edges.

import re
import logging
import pickle
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional

import networkx as nx
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Patterns for extracting entities
BLOCK_RE = re.compile(r"blk_-?\d+")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
COMPONENT_RE = re.compile(r"\b(?:dfs|hadoop|hdfs)\.\S+", re.IGNORECASE)


def extract_entities(text: str) -> Dict[str, List[str]]:
    """
    Extract typed entities from a log chunk.
    Returns: {entity_type: [value, ...]}
    """
    return {
        "block": list(set(BLOCK_RE.findall(text))),
        "ip": list(set(IP_RE.findall(text))),
        "component": list(set(COMPONENT_RE.findall(text))),
        "level": list(set(
            w for w in text.split()
            if w in {"INFO", "WARN", "ERROR", "FATAL", "DEBUG"}
        )),
    }


class LogKnowledgeGraph:
    """
    Directed weighted graph from log chunks.
    Nodes: blocks, IPs, components, log levels, chunk references.
    Edges: contains (chunk→entity) and co_occurrence (entity→entity).
    """

    def __init__(self):
        self.G = nx.DiGraph()
        self._chunk_nodes: Dict[int, str] = {}  # chunk_id -> node_id
        self._component_nodes: List[str] = []   # cached for fast keyword lookup
        self._level_nodes: List[str] = []        # cached for fast keyword lookup

    def build(self, documents: List[Document]) -> None:
        """Construct graph from document chunks."""
        logger.info(f"Building knowledge graph from {len(documents)} chunks...")
        edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)

        for doc in documents:
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            chunk_node = f"chunk_{chunk_id}"
            self._chunk_nodes[chunk_id] = chunk_node

            self.G.add_node(chunk_node, node_type="chunk", chunk_id=chunk_id,
                            label=doc.metadata.get("label", "Unknown"))

            entities = extract_entities(doc.page_content)

            for etype, values in entities.items():
                for val in values:
                    node_id = f"{etype}:{val}"
                    if not self.G.has_node(node_id):
                        self.G.add_node(node_id, node_type=etype, frequency=0)
                    self.G.nodes[node_id]["frequency"] = self.G.nodes[node_id].get("frequency", 0) + 1

                    # chunk -> entity edge
                    self.G.add_edge(chunk_node, node_id, relation="contains")

                    # entity co-occurrence edges within chunk
                    all_values = [f"{et}:{v}" for et, vs in entities.items() for v in vs]
                    for other in all_values:
                        if other != node_id:
                            edge_counts[(node_id, other)] += 1

        # Add co-occurrence edges with weights
        for (src, dst), count in edge_counts.items():
            if self.G.has_edge(src, dst):
                self.G[src][dst]["weight"] = self.G[src][dst].get("weight", 0) + count
            else:
                self.G.add_edge(src, dst, relation="co_occurrence", weight=count)

        # Cache typed node lists for fast lookup in context_for_query
        self._component_nodes = [
            n for n, d in self.G.nodes(data=True) if d.get("node_type") == "component"
        ]
        self._level_nodes = [
            n for n, d in self.G.nodes(data=True) if d.get("node_type") == "level"
        ]

        logger.info(
            f"Knowledge graph: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges"
        )

    def query_neighbors(
        self,
        entity: str,
        max_hops: int = 2,
        top_n: int = 10,
    ) -> List[Dict]:
        """BFS from entity, ranked by edge weight. Used to build LLM context."""
        if entity not in self.G:
            # fuzzy match: entity as substring
            matches = [n for n in self.G.nodes if entity.lower() in n.lower()]
            if not matches:
                return []
            entity = matches[0]

        neighbors = []
        visited: Set[str] = {entity}
        frontier = [(entity, 0)]

        while frontier:
            node, depth = frontier.pop(0)
            if depth >= max_hops:
                continue
            for nbr in self.G.successors(node):
                if nbr in visited:
                    continue
                visited.add(nbr)
                edge_data = self.G.edges[node, nbr]
                neighbors.append({
                    "node": nbr,
                    "node_type": self.G.nodes[nbr].get("node_type", "unknown"),
                    "relation": edge_data.get("relation", ""),
                    "weight": edge_data.get("weight", 1),
                    "depth": depth + 1,
                })
                frontier.append((nbr, depth + 1))

        # Rank by weight descending
        neighbors.sort(key=lambda x: x["weight"], reverse=True)
        return neighbors[:top_n]

    def get_anomaly_subgraph(self) -> nx.DiGraph:
        """Return subgraph containing only anomaly-labeled chunk nodes and their entities."""
        anomaly_chunks = [
            n for n, d in self.G.nodes(data=True)
            if d.get("node_type") == "chunk" and d.get("label") == "Anomaly"
        ]
        nodes = set(anomaly_chunks)
        for chunk in anomaly_chunks:
            nodes.update(self.G.successors(chunk))
        return self.G.subgraph(nodes).copy()

    def context_for_query(self, query: str, max_hops: int = 2) -> str:
        """Extract KG context for query text. Matches block IDs and IPs directly;
        falls back to component/level keyword matching."""
        blocks = BLOCK_RE.findall(query)
        ips = IP_RE.findall(query)
        entities = [f"block:{b}" for b in blocks] + [f"ip:{ip}" for ip in ips]

        # keyword fallback when no explicit IDs in query
        if not entities:
            query_tokens = [
                t.lower().rstrip("s")
                for t in query.split()
                if len(t) > 4
            ]
            # Component nodes (e.g. "component:dfs.DataNode$PacketResponder")
            for node in self._component_nodes:
                label = node.split(":", 1)[-1].lower()  # e.g. "dfs.datanode$packetresponder"
                if any(tok in label for tok in query_tokens):
                    entities.append(node)
                    if len(entities) >= 3:
                        break
            # Level nodes (e.g. "level:WARN") — match explicit level mentions
            for node in self._level_nodes:
                label = node.split(":", 1)[-1].lower()  # e.g. "warn"
                if label in query.lower():
                    entities.append(node)
                    if len(entities) >= 3:
                        break

        if not entities:
            return ""

        context_parts = []
        for entity in entities[:3]:  # cap at 3 to avoid context bloat
            neighbors = self.query_neighbors(entity, max_hops=max_hops)
            if neighbors:
                lines = [f"  [{n['relation']}] {n['node']} (weight={n['weight']})"
                         for n in neighbors[:5]]
                context_parts.append(f"KG context for {entity}:\n" + "\n".join(lines))

        return "\n\n".join(context_parts)

    def update(self, documents: List[Document]) -> None:
        """
        Incrementally add new document chunks to an already-built KG.
        New nodes are inserted and existing edge weights are incremented,
        so the graph grows monotonically without a full rebuild.
        """
        if not documents:
            return
        edge_counts: Dict[Tuple[str, str], int] = defaultdict(int)

        for doc in documents:
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            chunk_node = f"chunk_{chunk_id}"
            self._chunk_nodes[chunk_id] = chunk_node

            self.G.add_node(chunk_node, node_type="chunk", chunk_id=chunk_id,
                            label=doc.metadata.get("label", "Unknown"))

            entities = extract_entities(doc.page_content)

            for etype, values in entities.items():
                for val in values:
                    node_id = f"{etype}:{val}"
                    if not self.G.has_node(node_id):
                        self.G.add_node(node_id, node_type=etype, frequency=0)
                    self.G.nodes[node_id]["frequency"] = (
                        self.G.nodes[node_id].get("frequency", 0) + 1
                    )
                    self.G.add_edge(chunk_node, node_id, relation="contains")
                    all_values = [f"{et}:{v}" for et, vs in entities.items() for v in vs]
                    for other in all_values:
                        if other != node_id:
                            edge_counts[(node_id, other)] += 1

        for (src, dst), count in edge_counts.items():
            if self.G.has_edge(src, dst):
                self.G[src][dst]["weight"] = self.G[src][dst].get("weight", 0) + count
            else:
                self.G.add_edge(src, dst, relation="co_occurrence", weight=count)

        # Refresh caches
        self._component_nodes = [
            n for n, d in self.G.nodes(data=True) if d.get("node_type") == "component"
        ]
        self._level_nodes = [
            n for n, d in self.G.nodes(data=True) if d.get("node_type") == "level"
        ]
        logger.debug(
            f"[KG] updated: {self.G.number_of_nodes()} nodes, "
            f"{self.G.number_of_edges()} edges (+{len(documents)} docs)"
        )

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.G, f)
        logger.info(f"KG saved to {path}")

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.G = pickle.load(f)
        logger.info(f"KG loaded from {path}: {self.G.number_of_nodes()} nodes")

    def summary(self) -> Dict:
        node_types = defaultdict(int)
        for _, d in self.G.nodes(data=True):
            node_types[d.get("node_type", "unknown")] += 1
        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "node_types": dict(node_types),
            "density": nx.density(self.G),
        }
