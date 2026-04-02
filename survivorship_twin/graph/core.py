"""Graph-based models: knowledge graphs, patient similarity, GNNs, DDI graphs."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class GraphNode:
    """Node in a biomedical graph."""
    node_id: str
    node_type: str  # gene / drug / disease / patient / concept
    features: np.ndarray = field(default_factory=lambda: np.zeros(0))
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    """Edge in a biomedical graph."""
    source: str
    target: str
    edge_type: str  # treats / causes / interacts / similar_to
    weight: float = 1.0


# ── Biomedical Knowledge Graph ───────────────────────────────────

class BiomedicalKnowledgeGraph:
    """Knowledge graph for biomedical entities and relationships."""

    def __init__(self):
        self._nodes: dict[str, GraphNode] = {}
        self._edges: list[GraphEdge] = []
        self._adjacency: dict[str, list[tuple[str, str, float]]] = {}

    def add_node(self, node_id: str, node_type: str, **attrs):
        self._nodes[node_id] = GraphNode(node_id, node_type, attributes=attrs)
        self._adjacency.setdefault(node_id, [])

    def add_edge(self, source: str, target: str, edge_type: str, weight: float = 1.0):
        self._edges.append(GraphEdge(source, target, edge_type, weight))
        self._adjacency.setdefault(source, []).append((target, edge_type, weight))
        self._adjacency.setdefault(target, []).append((source, edge_type, weight))

    def neighbours(self, node_id: str, edge_type: Optional[str] = None) -> list[str]:
        edges = self._adjacency.get(node_id, [])
        if edge_type:
            return [t for t, et, _ in edges if et == edge_type]
        return [t for t, _, _ in edges]

    def shortest_path(self, source: str, target: str) -> list[str]:
        """BFS shortest path."""
        visited = {source}
        queue = [(source, [source])]
        while queue:
            current, path = queue.pop(0)
            if current == target:
                return path
            for nbr in self.neighbours(current):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, path + [nbr]))
        return []

    def subgraph(self, node_ids: set[str]) -> list[GraphEdge]:
        return [e for e in self._edges if e.source in node_ids and e.target in node_ids]

    @property
    def n_nodes(self) -> int:
        return len(self._nodes)

    @property
    def n_edges(self) -> int:
        return len(self._edges)


# ── Patient Similarity Network ───────────────────────────────────

class PatientSimilarityNetwork:
    """Construct and query patient similarity graph."""

    def __init__(self, similarity_threshold: float = 0.7):
        self.threshold = similarity_threshold

    def build(self, features: np.ndarray, patient_ids: list[str]) -> list[GraphEdge]:
        """Build similarity network from patient feature vectors."""
        n = len(patient_ids)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        normalised = features / norms
        sim_matrix = normalised @ normalised.T

        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if sim_matrix[i, j] >= self.threshold:
                    edges.append(GraphEdge(
                        patient_ids[i], patient_ids[j],
                        "similar_to", float(sim_matrix[i, j])))
        return edges

    def k_nearest(self, features: np.ndarray, query: np.ndarray,
                  patient_ids: list[str], k: int = 5) -> list[tuple[str, float]]:
        """Find k most similar patients."""
        norms = np.linalg.norm(features, axis=1)
        q_norm = np.linalg.norm(query) + 1e-8
        sims = (features @ query) / (norms * q_norm + 1e-8)
        top_k = np.argsort(sims)[-k:][::-1]
        return [(patient_ids[i], float(sims[i])) for i in top_k]


# ── Comorbidity GNN ──────────────────────────────────────────────

class ComorbidityGNN:
    """Graph Neural Network for comorbidity-aware prediction."""

    def __init__(self, feature_dim: int = 32, hidden_dim: int = 16):
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(42)
        self._W = rng.standard_normal((feature_dim, hidden_dim)) * 0.01

    def message_pass(
        self,
        node_features: dict[str, np.ndarray],
        edges: list[GraphEdge],
        n_iterations: int = 2,
    ) -> dict[str, np.ndarray]:
        """Simple GCN-style message passing."""
        features = {k: v.copy() for k, v in node_features.items()}

        for _ in range(n_iterations):
            new_features = {}
            for node_id, feat in features.items():
                # Aggregate neighbour features
                neighbour_sum = np.zeros_like(feat)
                degree = 0
                for edge in edges:
                    if edge.source == node_id and edge.target in features:
                        neighbour_sum += edge.weight * features[edge.target]
                        degree += 1
                    elif edge.target == node_id and edge.source in features:
                        neighbour_sum += edge.weight * features[edge.source]
                        degree += 1
                if degree > 0:
                    neighbour_sum /= degree
                combined = feat + neighbour_sum
                # Transform
                d = min(len(combined), self.feature_dim)
                padded = np.zeros(self.feature_dim)
                padded[:d] = combined[:d]
                new_features[node_id] = np.maximum(0, padded @ self._W)
            features = new_features

        return features


# ── Drug-Drug Interaction Graph ──────────────────────────────────

class DDIGraph:
    """Drug-drug interaction graph with severity levels."""

    _KNOWN_DDI: list[tuple[str, str, str, str]] = [
        ("tamoxifen", "paroxetine", "CYP2D6_inhibition", "major"),
        ("tamoxifen", "fluoxetine", "CYP2D6_inhibition", "major"),
        ("warfarin", "aspirin", "bleeding_risk", "major"),
        ("methotrexate", "NSAIDs", "nephrotoxicity", "moderate"),
        ("5FU", "leucovorin", "synergy", "beneficial"),
        ("cisplatin", "aminoglycosides", "ototoxicity", "moderate"),
    ]

    def __init__(self):
        self._graph = BiomedicalKnowledgeGraph()
        for d1, d2, mechanism, severity in self._KNOWN_DDI:
            self._graph.add_node(d1, "drug")
            self._graph.add_node(d2, "drug")
            self._graph.add_edge(d1, d2, mechanism)

    def check_interactions(self, medications: list[str]) -> list[dict[str, str]]:
        """Check all pairwise DDIs for a medication list."""
        meds_lower = [m.lower() for m in medications]
        interactions = []
        for d1, d2, mechanism, severity in self._KNOWN_DDI:
            if d1.lower() in meds_lower and d2.lower() in meds_lower:
                interactions.append({
                    "drug1": d1, "drug2": d2,
                    "mechanism": mechanism, "severity": severity,
                })
        return interactions


# ── Treatment Pathway Graph ──────────────────────────────────────

class TreatmentPathwayGraph:
    """Model treatment sequences as a graph for pathway analysis."""

    def __init__(self):
        self._graph = BiomedicalKnowledgeGraph()
        self._transition_counts: dict[tuple[str, str], int] = {}

    def add_pathway(self, treatments: list[str]):
        """Record a treatment sequence."""
        for i, t in enumerate(treatments):
            self._graph.add_node(t, "treatment")
            if i > 0:
                key = (treatments[i - 1], t)
                self._transition_counts[key] = self._transition_counts.get(key, 0) + 1
                self._graph.add_edge(treatments[i - 1], t, "followed_by",
                                     float(self._transition_counts[key]))

    def most_common_next(self, treatment: str, top_k: int = 3) -> list[tuple[str, int]]:
        """Return most common next treatments."""
        candidates = [(t, c) for (s, t), c in self._transition_counts.items()
                      if s == treatment]
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]


# ── Ontology Embedder ────────────────────────────────────────────

class OntologyEmbedder:
    """Embed ontology concepts (SNOMED, ICD) into vector space."""

    def __init__(self, embed_dim: int = 32):
        self.embed_dim = embed_dim
        self._embeddings: dict[str, np.ndarray] = {}

    def fit(self, graph: BiomedicalKnowledgeGraph):
        """Simple random-walk-based embedding (DeepWalk-inspired)."""
        rng = np.random.default_rng(42)
        for node_id in list(graph._nodes.keys()):
            self._embeddings[node_id] = rng.standard_normal(self.embed_dim) * 0.1

        # Refine by averaging with neighbours (simplified)
        for _ in range(10):
            new_emb = {}
            for node_id, emb in self._embeddings.items():
                nbrs = graph.neighbours(node_id)
                if nbrs:
                    nbr_embs = [self._embeddings[n] for n in nbrs if n in self._embeddings]
                    if nbr_embs:
                        new_emb[node_id] = 0.5 * emb + 0.5 * np.mean(nbr_embs, axis=0)
                    else:
                        new_emb[node_id] = emb
                else:
                    new_emb[node_id] = emb
            self._embeddings = new_emb

    def embed(self, concept_id: str) -> np.ndarray:
        return self._embeddings.get(concept_id, np.zeros(self.embed_dim))

    def similarity(self, a: str, b: str) -> float:
        ea, eb = self.embed(a), self.embed(b)
        na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(ea, eb) / (na * nb))


# ── Graph Explainer ──────────────────────────────────────────────

class GraphExplainer:
    """Explain GNN predictions via subgraph identification."""

    def explain_node(
        self,
        target_node: str,
        graph: BiomedicalKnowledgeGraph,
        node_features: dict[str, np.ndarray],
        hops: int = 2,
    ) -> dict[str, Any]:
        """Return important subgraph around target node."""
        # Collect k-hop neighbourhood
        visited = {target_node}
        frontier = {target_node}
        for _ in range(hops):
            new_frontier = set()
            for n in frontier:
                for nbr in graph.neighbours(n):
                    if nbr not in visited:
                        visited.add(nbr)
                        new_frontier.add(nbr)
            frontier = new_frontier

        subgraph_edges = graph.subgraph(visited)

        # Feature importance: magnitude-based
        importance = {}
        for nid in visited:
            feat = node_features.get(nid, np.zeros(1))
            importance[nid] = float(np.linalg.norm(feat))

        return {
            "target": target_node,
            "neighbourhood_size": len(visited),
            "edges": len(subgraph_edges),
            "node_importance": importance,
        }
