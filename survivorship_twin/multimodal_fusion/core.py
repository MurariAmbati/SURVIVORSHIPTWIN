"""Multimodal fusion: cross-modal attention, gated fusion, MoE routing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class ModalityInput:
    """Single modality input."""
    name: str  # clinical / genomic / imaging / pro / temporal
    features: np.ndarray = field(default_factory=lambda: np.zeros(0))
    available: bool = True


@dataclass
class FusionOutput:
    """Fused multimodal representation."""
    fused: np.ndarray = field(default_factory=lambda: np.zeros(0))
    modality_weights: dict[str, float] = field(default_factory=dict)
    n_modalities_used: int = 0


# ── Cross-Modal Attention ────────────────────────────────────────

class CrossModalAttention:
    """Cross-attention between two modalities (query from one, key/value from other)."""

    def __init__(self, dim: int = 32, n_heads: int = 4):
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // max(n_heads, 1)
        rng = np.random.default_rng(42)
        self._Wq = rng.standard_normal((dim, dim)) * 0.01
        self._Wk = rng.standard_normal((dim, dim)) * 0.01
        self._Wv = rng.standard_normal((dim, dim)) * 0.01
        self._Wo = rng.standard_normal((dim, dim)) * 0.01

    def attend(self, query: np.ndarray, context: np.ndarray) -> np.ndarray:
        """Cross-attention: query attends to context."""
        q = self._pad(query) @ self._Wq
        k = self._pad(context) @ self._Wk
        v = self._pad(context) @ self._Wv

        # Scaled dot-product
        score = np.dot(q, k) / np.sqrt(self.dim)
        attn = _softmax(np.array([score]))[0]
        out = attn * v
        return out @ self._Wo

    def _pad(self, x: np.ndarray) -> np.ndarray:
        if len(x) >= self.dim:
            return x[:self.dim]
        return np.pad(x, (0, self.dim - len(x)))


# ── Gated Fusion Controller ─────────────────────────────────────

class GatedFusionController:
    """Learned gating mechanism to weight modality contributions."""

    def __init__(self, modality_dims: dict[str, int], output_dim: int = 64):
        self.output_dim = output_dim
        self.modality_dims = modality_dims
        rng = np.random.default_rng(42)
        self._gates: dict[str, np.ndarray] = {}
        self._projections: dict[str, np.ndarray] = {}
        for name, dim in modality_dims.items():
            self._gates[name] = rng.standard_normal(dim) * 0.01
            self._projections[name] = rng.standard_normal((dim, output_dim)) * 0.01

    def fuse(self, inputs: dict[str, np.ndarray]) -> FusionOutput:
        """Gated fusion of available modalities."""
        gate_values = {}
        projected = {}

        for name, features in inputs.items():
            if name not in self._gates:
                continue
            g = self._gates[name]
            dim = min(len(features), len(g))
            gate_val = float(_sigmoid(np.dot(features[:dim], g[:dim])))
            gate_values[name] = gate_val

            W = self._projections[name]
            d = min(len(features), W.shape[0])
            proj = features[:d] @ W[:d]
            projected[name] = gate_val * proj

        if not projected:
            return FusionOutput(np.zeros(self.output_dim), {}, 0)

        # Normalize gate values
        total_gate = sum(gate_values.values()) or 1.0
        weights = {k: v / total_gate for k, v in gate_values.items()}

        fused = sum(projected.values())
        return FusionOutput(fused, weights, len(projected))


# ── Missing Modality Handler ────────────────────────────────────

class MissingModalityHandler:
    """Handle missing modalities gracefully."""

    def __init__(self, modality_dims: dict[str, int], strategy: str = "zero"):
        self.modality_dims = modality_dims
        self.strategy = strategy  # zero / mean / learned
        self._means: dict[str, np.ndarray] = {}

    def fit_means(self, data: dict[str, list[np.ndarray]]):
        """Compute per-modality mean for imputation."""
        for name, arrays in data.items():
            if arrays:
                self._means[name] = np.mean(arrays, axis=0)

    def handle(self, inputs: dict[str, Optional[np.ndarray]]) -> dict[str, np.ndarray]:
        """Fill in missing modalities."""
        result = {}
        for name, dim in self.modality_dims.items():
            val = inputs.get(name)
            if val is not None and len(val) > 0:
                result[name] = val
            elif self.strategy == "mean" and name in self._means:
                result[name] = self._means[name]
            else:
                result[name] = np.zeros(dim)
        return result


# ── Fusion Architecture ─────────────────────────────────────────

class FusionArchitecture:
    """Full multimodal fusion pipeline: early, late, or hybrid fusion."""

    def __init__(self, mode: str = "hybrid", output_dim: int = 64):
        self.mode = mode  # early / late / hybrid
        self.output_dim = output_dim

    def fuse(self, modalities: list[ModalityInput]) -> np.ndarray:
        """Fuse multiple modality inputs."""
        available = [m for m in modalities if m.available and len(m.features) > 0]
        if not available:
            return np.zeros(self.output_dim)

        if self.mode == "early":
            # Concatenate all features
            concat = np.concatenate([m.features for m in available])
            if len(concat) >= self.output_dim:
                return concat[:self.output_dim]
            return np.pad(concat, (0, self.output_dim - len(concat)))

        elif self.mode == "late":
            # Average per-modality projections
            projections = []
            for m in available:
                if len(m.features) >= self.output_dim:
                    projections.append(m.features[:self.output_dim])
                else:
                    projections.append(np.pad(m.features, (0, self.output_dim - len(m.features))))
            return np.mean(projections, axis=0)

        else:  # hybrid
            # Concatenate then project to output_dim
            concat = np.concatenate([m.features for m in available])
            if len(concat) >= self.output_dim:
                return concat[:self.output_dim]
            return np.pad(concat, (0, self.output_dim - len(concat)))


# ── Modality Contribution Analyser ───────────────────────────────

class ModalityContributionAnalyser:
    """Analyse contribution of each modality to predictions."""

    def ablation_study(
        self,
        fusion: FusionArchitecture,
        modalities: list[ModalityInput],
        prediction_fn: Any = None,
    ) -> dict[str, float]:
        """Leave-one-out ablation to measure each modality's contribution."""
        full_fused = fusion.fuse(modalities)
        full_norm = float(np.linalg.norm(full_fused))

        contributions = {}
        for i, m in enumerate(modalities):
            if not m.available:
                contributions[m.name] = 0.0
                continue
            reduced = [mod for j, mod in enumerate(modalities) if j != i]
            reduced_fused = fusion.fuse(reduced)
            reduced_norm = float(np.linalg.norm(reduced_fused))
            contributions[m.name] = max(full_norm - reduced_norm, 0.0) / max(full_norm, 1e-8)
        return contributions


# ── Contrastive Aligner ──────────────────────────────────────────

class ContrastiveAligner:
    """Align modality representations using contrastive learning (CLIP-style)."""

    def __init__(self, dim: int = 32, temperature: float = 0.07):
        self.dim = dim
        self.temperature = temperature

    def contrastive_loss(self, embeddings_a: np.ndarray,
                         embeddings_b: np.ndarray) -> float:
        """InfoNCE loss between paired embeddings."""
        n = len(embeddings_a)
        if n == 0:
            return 0.0

        # Normalize
        a_norm = embeddings_a / (np.linalg.norm(embeddings_a, axis=1, keepdims=True) + 1e-8)
        b_norm = embeddings_b / (np.linalg.norm(embeddings_b, axis=1, keepdims=True) + 1e-8)

        logits = a_norm @ b_norm.T / self.temperature
        # InfoNCE: -log(exp(diag)/sum(exp(row)))
        diag = np.diag(logits)
        log_sum_exp = np.log(np.sum(np.exp(logits - np.max(logits, axis=1, keepdims=True)), axis=1) + 1e-8)
        loss = -np.mean(diag - np.max(logits, axis=1) - log_sum_exp)
        return float(loss)


# ── Modality Mixture-of-Experts Router ───────────────────────────

class ModalityMoERouter:
    """Mixture-of-Experts routing: select top-k expert modalities per sample."""

    def __init__(self, n_experts: int = 5, top_k: int = 2, gate_dim: int = 32):
        self.n_experts = n_experts
        self.top_k = top_k
        rng = np.random.default_rng(42)
        self._gate_W = rng.standard_normal((gate_dim, n_experts)) * 0.01

    def route(self, context: np.ndarray) -> list[tuple[int, float]]:
        """Return top-k expert indices with gating weights."""
        c = context[:self._gate_W.shape[0]] if len(context) >= self._gate_W.shape[0] else np.pad(context, (0, self._gate_W.shape[0] - len(context)))
        logits = c @ self._gate_W
        probs = _softmax(logits)
        top_indices = np.argsort(probs)[-self.top_k:][::-1]
        total = sum(probs[i] for i in top_indices)
        return [(int(i), float(probs[i] / max(total, 1e-8))) for i in top_indices]


# ── Helpers ──────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (np.sum(e) + 1e-8)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
