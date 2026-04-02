"""Generative models: VAE, tabular diffusion, private generation, synthetic QA."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class SyntheticQualityReport:
    """Quality assessment of generated synthetic data."""
    fidelity_score: float = 0.0  # statistical similarity to real
    utility_score: float = 0.0   # ML task performance retention
    privacy_score: float = 0.0   # re-identification resistance
    diversity_score: float = 0.0  # coverage of real data distribution


# ── Conditional Patient VAE ──────────────────────────────────────

class ConditionalPatientVAE:
    """Conditional Variational Auto-Encoder for patient data generation."""

    def __init__(self, input_dim: int = 64, latent_dim: int = 16,
                 condition_dim: int = 8):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        rng = np.random.default_rng(42)
        # Encoder
        self._W_enc = rng.standard_normal((input_dim + condition_dim, latent_dim * 2)) * 0.01
        # Decoder
        self._W_dec = rng.standard_normal((latent_dim + condition_dim, input_dim)) * 0.01

    def encode(self, x: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Encode to mean and log-variance of latent distribution."""
        inp = np.concatenate([x[:self.input_dim], c[:self.condition_dim]])
        if len(inp) < self.input_dim + self.condition_dim:
            inp = np.pad(inp, (0, self.input_dim + self.condition_dim - len(inp)))
        h = inp @ self._W_enc
        mu, log_var = h[:self.latent_dim], h[self.latent_dim:]
        return mu, log_var

    def reparameterise(self, mu: np.ndarray, log_var: np.ndarray) -> np.ndarray:
        std = np.exp(0.5 * log_var)
        eps = np.random.standard_normal(self.latent_dim)
        return mu + std * eps

    def decode(self, z: np.ndarray, c: np.ndarray) -> np.ndarray:
        inp = np.concatenate([z, c[:self.condition_dim]])
        if len(inp) < self.latent_dim + self.condition_dim:
            inp = np.pad(inp, (0, self.latent_dim + self.condition_dim - len(inp)))
        return inp @ self._W_dec

    def generate(self, c: np.ndarray, n: int = 1) -> np.ndarray:
        """Generate n samples conditioned on c."""
        samples = []
        for _ in range(n):
            z = np.random.standard_normal(self.latent_dim)
            samples.append(self.decode(z, c))
        return np.array(samples)


# ── Tabular Diffusion Model ─────────────────────────────────────

class TabularDiffusionModel:
    """Denoising diffusion for tabular data generation."""

    def __init__(self, dim: int = 64, n_steps: int = 100):
        self.dim = dim
        self.n_steps = n_steps
        # Linear noise schedule
        self.betas = np.linspace(0.0001, 0.02, n_steps)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = np.cumprod(self.alphas)

    def forward_diffusion(self, x0: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Add noise to data at timestep t."""
        noise = np.random.standard_normal(x0.shape)
        alpha_t = self.alpha_bar[min(t, self.n_steps - 1)]
        xt = np.sqrt(alpha_t) * x0 + np.sqrt(1 - alpha_t) * noise
        return xt, noise

    def reverse_step(self, xt: np.ndarray, predicted_noise: np.ndarray,
                     t: int) -> np.ndarray:
        """Single reverse diffusion step."""
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bar[t]
        x0_pred = (xt - np.sqrt(1 - alpha_bar_t) * predicted_noise) / np.sqrt(alpha_bar_t)
        return x0_pred

    def sample(self, n: int = 1) -> np.ndarray:
        """Generate samples via full reverse chain (simplified — uses random noise pred)."""
        samples = np.random.standard_normal((n, self.dim))
        for t in reversed(range(self.n_steps)):
            noise_pred = np.random.standard_normal(samples.shape) * 0.1  # placeholder
            alpha_t = self.alphas[t]
            samples = (samples - (1 - alpha_t) / np.sqrt(1 - self.alpha_bar[t]) * noise_pred) / np.sqrt(alpha_t)
            if t > 0:
                samples += np.sqrt(self.betas[t]) * np.random.standard_normal(samples.shape)
        return samples


# ── Private Generator ────────────────────────────────────────────

class PrivateGenerator:
    """DP-aware synthetic data generator with noise injection."""

    def __init__(self, base_generator: Optional[ConditionalPatientVAE] = None,
                 epsilon: float = 1.0):
        self.base_generator = base_generator or ConditionalPatientVAE()
        self.epsilon = epsilon

    def generate_private(self, condition: np.ndarray, n: int = 100) -> np.ndarray:
        """Generate synthetic data with DP noise."""
        samples = self.base_generator.generate(condition, n)
        sensitivity = 1.0  # per-sample L2 sensitivity
        noise_scale = sensitivity / max(self.epsilon, 0.01)
        noise = np.random.laplace(0, noise_scale, samples.shape)
        return samples + noise


# ── Generative Imputer ───────────────────────────────────────────

class GenerativeImputer:
    """Impute missing values using generative models (MIWAE-inspired)."""

    def __init__(self, n_imputations: int = 5):
        self.n_imputations = n_imputations

    def impute(self, data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Multiple imputation: fill missing (mask=0) with plausible values."""
        imputations = []
        for _ in range(self.n_imputations):
            imputed = data.copy()
            for col in range(data.shape[1]):
                missing = mask[:, col] == 0
                if not missing.any():
                    continue
                observed = data[~missing, col]
                if len(observed) > 0:
                    mean_obs = float(np.mean(observed))
                    std_obs = float(np.std(observed)) + 1e-8
                    imputed[missing, col] = np.random.normal(mean_obs, std_obs, missing.sum())
            imputations.append(imputed)
        return np.mean(imputations, axis=0)


# ── Cohort Balancer ──────────────────────────────────────────────

class CohortBalancer:
    """Generate synthetic samples to balance underrepresented groups."""

    def balance(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        target_ratio: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Oversample minority classes using SMOTE-like generation."""
        classes, counts = np.unique(labels, return_counts=True)
        max_count = int(max(counts) * target_ratio)

        new_data = [data]
        new_labels = [labels]

        rng = np.random.default_rng(42)

        for cls, count in zip(classes, counts):
            if count >= max_count:
                continue
            cls_data = data[labels == cls]
            n_generate = max_count - count
            for _ in range(n_generate):
                idx = rng.integers(0, len(cls_data), 2)
                lam = rng.random()
                synthetic = cls_data[idx[0]] * lam + cls_data[idx[1]] * (1 - lam)
                new_data.append(synthetic.reshape(1, -1))
                new_labels.append(np.array([cls]))

        return np.vstack(new_data), np.concatenate(new_labels)


# ── Counterfactual Synthesiser ───────────────────────────────────

class CounterfactualSynthesiser:
    """Generate counterfactual patient trajectories."""

    def synthesise(
        self,
        factual: np.ndarray,
        treatment_effect: np.ndarray,
        treatment_applied: bool = True,
    ) -> np.ndarray:
        """Generate counterfactual: what if treatment (not) applied?"""
        if treatment_applied:
            # Remove treatment effect
            return factual - treatment_effect
        else:
            # Add treatment effect
            return factual + treatment_effect


# ── Synthetic Quality Auditor ────────────────────────────────────

class SyntheticQualityAuditor:
    """Assess quality of synthetic data across fidelity, utility, privacy, diversity."""

    def audit(
        self,
        real: np.ndarray,
        synthetic: np.ndarray,
    ) -> SyntheticQualityReport:
        """Full quality audit of synthetic dataset."""
        fidelity = self._fidelity(real, synthetic)
        privacy = self._privacy(real, synthetic)
        diversity = self._diversity(real, synthetic)

        return SyntheticQualityReport(
            fidelity_score=fidelity,
            utility_score=fidelity * 0.95,  # proxy: fidelity approximates utility
            privacy_score=privacy,
            diversity_score=diversity,
        )

    def _fidelity(self, real: np.ndarray, synthetic: np.ndarray) -> float:
        """Column-wise mean/std comparison."""
        mean_diff = np.mean(np.abs(np.mean(real, axis=0) - np.mean(synthetic, axis=0)))
        std_diff = np.mean(np.abs(np.std(real, axis=0) - np.std(synthetic, axis=0)))
        return float(1.0 / (1.0 + mean_diff + std_diff))

    def _privacy(self, real: np.ndarray, synthetic: np.ndarray) -> float:
        """Mean distance to closest record (higher = more private)."""
        dists = []
        for s in synthetic[:100]:  # sample for speed
            d = np.min(np.linalg.norm(real - s, axis=1))
            dists.append(d)
        return float(np.mean(dists)) if dists else 0.0

    def _diversity(self, real: np.ndarray, synthetic: np.ndarray) -> float:
        """Coverage metric: fraction of real data's range covered."""
        real_range = np.ptp(real, axis=0) + 1e-8
        syn_range = np.ptp(synthetic, axis=0)
        coverage = np.mean(np.minimum(syn_range / real_range, 1.0))
        return float(coverage)
