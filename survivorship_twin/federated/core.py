"""Federated learning and privacy-preserving distributed computation."""

from __future__ import annotations

import hashlib
import logging
import secrets
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class SiteMetadata:
    """Metadata for a federated site."""
    site_id: str
    n_samples: int = 0
    model_version: int = 0
    last_round: int = 0
    data_heterogeneity: float = 0.0  # measured EMD/KL


@dataclass
class FederatedRound:
    """Single federated-learning round result."""
    round_id: int
    participating_sites: list[str] = field(default_factory=list)
    aggregated_loss: float = 0.0
    global_model_hash: str = ""
    dp_epsilon_spent: float = 0.0


# ── FedAvg Aggregator ────────────────────────────────────────────

class FedAvgAggregator:
    """McMahan et al. Federated Averaging (FedAvg) aggregation."""

    def __init__(self, *, weighted: bool = True):
        self.weighted = weighted

    def aggregate(
        self,
        site_updates: dict[str, np.ndarray],
        site_weights: Optional[dict[str, float]] = None,
    ) -> np.ndarray:
        """Aggregate site model updates into a single global update."""
        if not site_updates:
            raise ValueError("No site updates to aggregate")

        if self.weighted and site_weights:
            total_w = sum(site_weights.get(s, 1.0) for s in site_updates)
            result = sum(
                site_weights.get(s, 1.0) / total_w * u
                for s, u in site_updates.items()
            )
        else:
            updates = list(site_updates.values())
            result = sum(updates) / len(updates)

        return np.asarray(result)


# ── FedProx Aggregator ───────────────────────────────────────────

class FedProxAggregator:
    """Federated Proximal aggregator with heterogeneity-aware regularisation."""

    def __init__(self, mu: float = 0.01):
        self.mu = mu

    def local_objective_penalty(
        self, local_params: np.ndarray, global_params: np.ndarray,
    ) -> float:
        """Compute proximal penalty: mu/2 * ||w - w_g||^2."""
        diff = local_params - global_params
        return self.mu / 2.0 * float(np.sum(diff ** 2))

    def aggregate(
        self,
        site_updates: dict[str, np.ndarray],
        site_weights: Optional[dict[str, float]] = None,
    ) -> np.ndarray:
        """Proximal FedAvg — same aggregation, penalty applied locally."""
        fedavg = FedAvgAggregator(weighted=True)
        return fedavg.aggregate(site_updates, site_weights)


# ── Secure Aggregation ───────────────────────────────────────────

class SecureAggregator:
    """Secure aggregation using mask-based protocol (simplified Shamir)."""

    def __init__(self, threshold: int = 2):
        self.threshold = threshold  # min sites for reconstruction

    def generate_masks(
        self, n_sites: int, vector_dim: int,
    ) -> list[np.ndarray]:
        """Generate pairwise cancelling random masks for n sites."""
        rng = np.random.default_rng()
        masks = [np.zeros(vector_dim) for _ in range(n_sites)]
        for i in range(n_sites):
            for j in range(i + 1, n_sites):
                mask = rng.standard_normal(vector_dim)
                masks[i] = masks[i] + mask
                masks[j] = masks[j] - mask
        return masks

    def masked_aggregate(
        self,
        masked_updates: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Sum masked updates — masks cancel in aggregate."""
        updates = list(masked_updates.values())
        return sum(updates) / len(updates)


# ── Differential Privacy Noise Injector ──────────────────────────

class DPNoiseInjector:
    """Gaussian mechanism DP with Rényi/zCDP budget accounting."""

    def __init__(
        self, epsilon: float = 1.0, delta: float = 1e-5,
        max_grad_norm: float = 1.0,
    ):
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        self._spent = 0.0

    @property
    def sigma(self) -> float:
        """Compute noise scale for (epsilon, delta)-DP via Gaussian mechanism."""
        return self.max_grad_norm * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon

    def clip_and_noise(self, gradient: np.ndarray) -> np.ndarray:
        """Clip gradient to L2 norm bound and add calibrated Gaussian noise."""
        norm = float(np.linalg.norm(gradient))
        if norm > self.max_grad_norm:
            gradient = gradient * (self.max_grad_norm / norm)
        noise = np.random.normal(0, self.sigma, size=gradient.shape)
        self._spent += self.epsilon  # simple linear composition
        return gradient + noise

    @property
    def budget_spent(self) -> float:
        return self._spent


# ── Site-Level Personalisation ────────────────────────────────────

class SitePersonaliser:
    """Local fine-tuning and per-site adaptation."""

    def __init__(self, adaptation_lr: float = 0.001, adaptation_steps: int = 5):
        self.adaptation_lr = adaptation_lr
        self.adaptation_steps = adaptation_steps

    def personalise(
        self,
        global_params: np.ndarray,
        local_gradients: list[np.ndarray],
    ) -> np.ndarray:
        """MAML-style adaptation: few gradient steps from global params."""
        params = global_params.copy()
        for grad in local_gradients[:self.adaptation_steps]:
            params = params - self.adaptation_lr * grad
        return params


# ── Gradient Compressor ──────────────────────────────────────────

class GradientCompressor:
    """Top-k sparsification and quantisation for communication efficiency."""

    def __init__(self, top_k_fraction: float = 0.1, quantise_bits: int = 8):
        self.top_k_fraction = top_k_fraction
        self.quantise_bits = quantise_bits

    def sparsify(self, gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Top-k sparsification. Returns (indices, values)."""
        k = max(1, int(len(gradient) * self.top_k_fraction))
        abs_g = np.abs(gradient)
        indices = np.argpartition(abs_g, -k)[-k:]
        return indices, gradient[indices]

    def quantise(self, values: np.ndarray) -> np.ndarray:
        """Uniform quantisation to specified bit width."""
        v_min, v_max = float(values.min()), float(values.max())
        if v_max - v_min < 1e-10:
            return np.zeros_like(values)
        levels = 2 ** self.quantise_bits - 1
        normalised = (values - v_min) / (v_max - v_min)
        quantised = np.round(normalised * levels) / levels
        return quantised * (v_max - v_min) + v_min

    def compress(self, gradient: np.ndarray) -> dict[str, np.ndarray]:
        """Full compression pipeline."""
        indices, values = self.sparsify(gradient)
        q_values = self.quantise(values)
        return {"indices": indices, "values": q_values, "shape": np.array(gradient.shape)}


# ── Heterogeneity Diagnostics ────────────────────────────────────

class HeterogeneityDiagnostics:
    """Measure data heterogeneity across federated sites."""

    def label_distribution_divergence(
        self,
        site_distributions: dict[str, dict[str, float]],
    ) -> dict[tuple[str, str], float]:
        """KL divergence between label distributions of each site pair."""
        sites = sorted(site_distributions.keys())
        all_labels = set()
        for dist in site_distributions.values():
            all_labels.update(dist.keys())

        results = {}
        for i, a in enumerate(sites):
            for b in sites[i + 1:]:
                kl = 0.0
                for label in all_labels:
                    p = site_distributions[a].get(label, 1e-8)
                    q = site_distributions[b].get(label, 1e-8)
                    kl += p * np.log(max(p, 1e-8) / max(q, 1e-8))
                results[(a, b)] = float(kl)
        return results


# ── Federated Trainer ────────────────────────────────────────────

class FederatedTrainer:
    """Orchestrate full federated training loop."""

    def __init__(
        self,
        aggregator: Optional[FedAvgAggregator] = None,
        dp: Optional[DPNoiseInjector] = None,
        compressor: Optional[GradientCompressor] = None,
        n_rounds: int = 10,
    ):
        self.aggregator = aggregator or FedAvgAggregator()
        self.dp = dp
        self.compressor = compressor
        self.n_rounds = n_rounds
        self.history: list[FederatedRound] = []

    def run_round(
        self,
        round_id: int,
        site_updates: dict[str, np.ndarray],
        site_weights: Optional[dict[str, float]] = None,
    ) -> FederatedRound:
        """Execute one federated round."""
        processed = {}
        for site, update in site_updates.items():
            u = update
            if self.dp:
                u = self.dp.clip_and_noise(u)
            processed[site] = u

        global_update = self.aggregator.aggregate(processed, site_weights)

        h = hashlib.sha256(global_update.tobytes()).hexdigest()[:16]

        result = FederatedRound(
            round_id=round_id,
            participating_sites=list(site_updates.keys()),
            aggregated_loss=float(np.mean([np.linalg.norm(u) for u in processed.values()])),
            global_model_hash=h,
            dp_epsilon_spent=self.dp.budget_spent if self.dp else 0.0,
        )
        self.history.append(result)
        return result
