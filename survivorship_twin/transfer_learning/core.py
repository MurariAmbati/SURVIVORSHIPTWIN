"""Transfer learning: domain adaptation, few-shot, progressive unfreezing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class TransferResult:
    """Result of a transfer learning operation."""
    source_domain: str
    target_domain: str
    method: str
    source_performance: float = 0.0
    target_performance: float = 0.0
    negative_transfer: bool = False


# ── Domain Adapter ───────────────────────────────────────────────

class DomainAdapter:
    """Domain adaptation via feature alignment (MMD-based)."""

    def __init__(self, feature_dim: int = 64, adapted_dim: int = 32):
        self.feature_dim = feature_dim
        self.adapted_dim = adapted_dim
        rng = np.random.default_rng(42)
        self._W = rng.standard_normal((feature_dim, adapted_dim)) * 0.01

    def adapt(self, source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project source and target features to aligned space."""
        s_proj = source @ self._W[:source.shape[1], :]
        t_proj = target @ self._W[:target.shape[1], :]
        return s_proj, t_proj

    def mmd(self, source: np.ndarray, target: np.ndarray, sigma: float = 1.0) -> float:
        """Maximum Mean Discrepancy between source and target."""
        def rbf_kernel(X, Y):
            d = np.sum(X ** 2, axis=1)[:, None] + np.sum(Y ** 2, axis=1)[None, :] - 2 * X @ Y.T
            return np.exp(-d / (2 * sigma ** 2))

        Kss = rbf_kernel(source, source)
        Ktt = rbf_kernel(target, target)
        Kst = rbf_kernel(source, target)
        mmd = float(np.mean(Kss) + np.mean(Ktt) - 2 * np.mean(Kst))
        return max(mmd, 0.0)


# ── Few-Shot Finetuner ──────────────────────────────────────────

class FewShotFinetuner:
    """MAML-style few-shot fine-tuning for small target datasets."""

    def __init__(self, inner_lr: float = 0.01, inner_steps: int = 5):
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps

    def finetune(
        self, base_params: np.ndarray,
        support_X: np.ndarray, support_y: np.ndarray,
    ) -> np.ndarray:
        """Few gradient steps on support set from base parameters."""
        params = base_params.copy()
        for _ in range(self.inner_steps):
            # Simple linear gradient
            pred = support_X @ params[:support_X.shape[1]]
            if len(pred.shape) == 0:
                pred = np.array([pred])
            error = pred - support_y[:len(pred)]
            grad = support_X.T @ error / max(len(support_y), 1)
            # Update relevant portion
            params[:len(grad)] -= self.inner_lr * grad
        return params


# ── Progressive Unfreezer ────────────────────────────────────────

class ProgressiveUnfreezer:
    """Gradually unfreeze layers during fine-tuning (ULMFiT-style)."""

    def __init__(self, n_layers: int = 6, warmup_epochs_per_layer: int = 2):
        self.n_layers = n_layers
        self.warmup_epochs_per_layer = warmup_epochs_per_layer
        self._frozen: list[bool] = [True] * n_layers

    def get_unfrozen_layers(self, epoch: int) -> list[int]:
        """Return indices of layers that should be trainable at given epoch."""
        layers_to_unfreeze = min(
            epoch // max(self.warmup_epochs_per_layer, 1) + 1,
            self.n_layers,
        )
        # Unfreeze from last layer backwards
        unfrozen = list(range(self.n_layers - layers_to_unfreeze, self.n_layers))
        return unfrozen

    def layer_lr_multipliers(self, epoch: int, base_lr: float = 0.001) -> list[float]:
        """Discriminative learning rates: deeper layers get smaller LR."""
        unfrozen = set(self.get_unfrozen_layers(epoch))
        multipliers = []
        for i in range(self.n_layers):
            if i not in unfrozen:
                multipliers.append(0.0)
            else:
                depth_factor = 2.6 ** (i - self.n_layers + 1)
                multipliers.append(base_lr * depth_factor)
        return multipliers


# ── Subspace Aligner ─────────────────────────────────────────────

class SubspaceAligner:
    """Subspace Alignment (SA) for domain adaptation."""

    def __init__(self, subspace_dim: int = 16):
        self.subspace_dim = subspace_dim

    def align(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Align source subspace to target subspace via PCA + rotation."""
        # PCA on source and target
        S_centered = source - source.mean(axis=0)
        T_centered = target - target.mean(axis=0)

        U_s, _, _ = np.linalg.svd(S_centered, full_matrices=False)
        U_t, _, _ = np.linalg.svd(T_centered, full_matrices=False)

        d = min(self.subspace_dim, U_s.shape[1], U_t.shape[1])
        P_s = U_s[:, :d]
        P_t = U_t[:, :d]

        # Alignment matrix
        M = P_s.T @ P_t
        aligned = S_centered @ P_s @ M
        return aligned


# ── Multi-Source Transfer ────────────────────────────────────────

class MultiSourceTransfer:
    """Weighted combination of multiple source domains."""

    def __init__(self):
        self._source_weights: dict[str, float] = {}

    def compute_weights(
        self, source_performances: dict[str, float],
        target_sample: np.ndarray,
        source_samples: dict[str, np.ndarray],
    ) -> dict[str, float]:
        """Weight sources by performance and domain similarity."""
        adapter = DomainAdapter()
        weights = {}
        for name, perf in source_performances.items():
            sample = source_samples.get(name)
            if sample is not None:
                mmd = adapter.mmd(
                    sample[:, :adapter.feature_dim],
                    target_sample[:, :adapter.feature_dim])
                similarity = 1.0 / (1.0 + mmd)
            else:
                similarity = 0.5
            weights[name] = perf * similarity

        total = sum(weights.values()) or 1.0
        self._source_weights = {k: v / total for k, v in weights.items()}
        return self._source_weights

    def combine(self, source_predictions: dict[str, np.ndarray]) -> np.ndarray:
        """Weighted combination of source predictions."""
        result = None
        for name, pred in source_predictions.items():
            w = self._source_weights.get(name, 1.0 / len(source_predictions))
            if result is None:
                result = w * pred
            else:
                result = result + w * pred
        return result if result is not None else np.array([])


# ── Negative Transfer Detector ───────────────────────────────────

class NegativeTransferDetector:
    """Detect and prevent negative transfer."""

    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold

    def detect(
        self,
        baseline_performance: float,
        transfer_performance: float,
    ) -> TransferResult:
        """Check if transfer hurts target performance."""
        negative = transfer_performance < baseline_performance - self.threshold
        return TransferResult(
            source_domain="source",
            target_domain="target",
            method="comparison",
            target_performance=transfer_performance,
            negative_transfer=negative,
        )


# ── Curriculum Transfer Engine ───────────────────────────────────

class CurriculumTransferEngine:
    """Curriculum learning for smooth domain transition."""

    def __init__(self, n_stages: int = 5):
        self.n_stages = n_stages

    def get_curriculum(
        self,
        source_data: np.ndarray,
        target_data: np.ndarray,
    ) -> list[tuple[float, float]]:
        """Return curriculum: [(source_weight, target_weight)] per stage."""
        schedule = []
        for stage in range(self.n_stages):
            target_frac = (stage + 1) / self.n_stages
            source_frac = 1.0 - target_frac
            schedule.append((source_frac, target_frac))
        return schedule

    def mix_batch(
        self,
        source: np.ndarray,
        target: np.ndarray,
        stage: int,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Create mixed batch according to curriculum stage."""
        fracs = self.get_curriculum(source, target)
        if stage >= len(fracs):
            stage = len(fracs) - 1
        s_frac, t_frac = fracs[stage]

        rng = np.random.default_rng()
        n_source = max(1, int(batch_size * s_frac))
        n_target = max(1, batch_size - n_source)

        s_idx = rng.choice(len(source), min(n_source, len(source)), replace=True)
        t_idx = rng.choice(len(target), min(n_target, len(target)), replace=True)

        return np.vstack([source[s_idx], target[t_idx]])
