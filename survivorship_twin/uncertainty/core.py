"""Uncertainty quantification: MC dropout, ensembles, calibration, OOD detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class UncertaintyEstimate:
    """Prediction with uncertainty bounds."""
    mean: float = 0.0
    std: float = 0.0
    aleatoric: float = 0.0
    epistemic: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0


@dataclass
class CalibrationResult:
    """Calibration assessment result."""
    ece: float = 0.0  # Expected Calibration Error
    mce: float = 0.0  # Maximum Calibration Error
    brier: float = 0.0  # Brier score
    n_bins: int = 10
    bin_accuracies: list[float] = field(default_factory=list)
    bin_confidences: list[float] = field(default_factory=list)


# ── MC Dropout Estimator ─────────────────────────────────────────

class MCDropoutEstimator:
    """Monte Carlo dropout for epistemic uncertainty estimation."""

    def __init__(self, n_forward_passes: int = 50, dropout_rate: float = 0.1):
        self.n_forward_passes = n_forward_passes
        self.dropout_rate = dropout_rate

    def estimate(
        self,
        model_fn: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
    ) -> UncertaintyEstimate:
        """Run multiple stochastic forward passes."""
        rng = np.random.default_rng()
        predictions = []
        for _ in range(self.n_forward_passes):
            # Apply dropout mask
            mask = rng.binomial(1, 1 - self.dropout_rate, x.shape).astype(float)
            x_dropped = x * mask / (1 - self.dropout_rate)
            pred = model_fn(x_dropped)
            predictions.append(float(pred.mean()) if pred.ndim > 0 else float(pred))

        preds = np.array(predictions)
        mean_pred = float(np.mean(preds))
        epistemic = float(np.var(preds))

        return UncertaintyEstimate(
            mean=mean_pred,
            std=float(np.std(preds)),
            epistemic=epistemic,
            ci_lower=float(np.percentile(preds, 2.5)),
            ci_upper=float(np.percentile(preds, 97.5)),
        )


# ── Deep Ensemble Trainer ────────────────────────────────────────

class DeepEnsembleTrainer:
    """Train and aggregate predictions from an ensemble of models."""

    def __init__(self, n_members: int = 5, hidden_dim: int = 32):
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self._members: list[dict[str, np.ndarray]] = []

    def init_ensemble(self, input_dim: int):
        """Initialize ensemble members with different random seeds."""
        self._members = []
        for i in range(self.n_members):
            rng = np.random.default_rng(i * 1000)
            self._members.append({
                "W1": rng.standard_normal((input_dim, self.hidden_dim)) * 0.01,
                "b1": np.zeros(self.hidden_dim),
                "W2": rng.standard_normal((self.hidden_dim, 1)) * 0.01,
            })

    def predict_member(self, x: np.ndarray, member_idx: int) -> float:
        m = self._members[member_idx]
        d = min(len(x), m["W1"].shape[0])
        x_pad = np.zeros(m["W1"].shape[0])
        x_pad[:d] = x[:d]
        h = np.maximum(0, x_pad @ m["W1"] + m["b1"])
        return float(h @ m["W2"])

    def predict(self, x: np.ndarray) -> UncertaintyEstimate:
        """Ensemble prediction with uncertainty."""
        preds = [self.predict_member(x, i) for i in range(len(self._members))]
        arr = np.array(preds)
        return UncertaintyEstimate(
            mean=float(np.mean(arr)),
            std=float(np.std(arr)),
            epistemic=float(np.var(arr)),
            ci_lower=float(np.percentile(arr, 2.5)),
            ci_upper=float(np.percentile(arr, 97.5)),
        )


# ── Evidential Head ─────────────────────────────────────────────

class EvidentialHead:
    """Evidential deep learning: Dirichlet / NIG output head for direct uncertainty."""

    def __init__(self, n_classes: int = 2):
        self.n_classes = n_classes

    def dirichlet_uncertainty(self, alpha: np.ndarray) -> dict[str, float]:
        """Compute uncertainty from Dirichlet parameters."""
        S = float(np.sum(alpha))
        probabilities = alpha / S
        # Vacuity (epistemic uncertainty): k/S
        vacuity = float(self.n_classes / S)
        # Dissonance (aleatoric): entropy of expected probabilities
        entropy = float(-np.sum(probabilities * np.log(probabilities + 1e-8)))
        return {
            "predicted_class": int(np.argmax(probabilities)),
            "probabilities": probabilities.tolist(),
            "vacuity": vacuity,
            "dissonance": entropy,
            "total_evidence": S,
        }

    def nig_uncertainty(self, gamma: float, v: float, alpha: float,
                        beta: float) -> dict[str, float]:
        """Normal-Inverse-Gamma for regression uncertainty."""
        aleatoric = float(beta / (alpha - 1)) if alpha > 1 else float("inf")
        epistemic = float(beta / (v * (alpha - 1))) if alpha > 1 and v > 0 else float("inf")
        return {
            "mean": gamma,
            "aleatoric": aleatoric,
            "epistemic": epistemic,
            "total_uncertainty": aleatoric + epistemic,
        }


# ── Calibration Metrics ─────────────────────────────────────────

class CalibrationMetrics:
    """Compute calibration metrics: ECE, MCE, Brier score, reliability diagram."""

    def compute(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
    ) -> CalibrationResult:
        """Compute expected calibration error and related metrics."""
        bins = np.linspace(0, 1, n_bins + 1)
        bin_accs = []
        bin_confs = []
        bin_counts = []

        for i in range(n_bins):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
            if i == n_bins - 1:
                mask = mask | (y_prob == bins[i + 1])
            count = mask.sum()
            bin_counts.append(int(count))
            if count > 0:
                bin_accs.append(float(np.mean(y_true[mask])))
                bin_confs.append(float(np.mean(y_prob[mask])))
            else:
                bin_accs.append(0.0)
                bin_confs.append(0.0)

        total = sum(bin_counts)
        ece = sum(c / max(total, 1) * abs(a - conf)
                  for a, conf, c in zip(bin_accs, bin_confs, bin_counts))
        mce = max(abs(a - conf) for a, conf in zip(bin_accs, bin_confs)) if bin_accs else 0.0
        brier = float(np.mean((y_prob - y_true) ** 2))

        return CalibrationResult(
            ece=float(ece), mce=float(mce), brier=brier,
            n_bins=n_bins, bin_accuracies=bin_accs, bin_confidences=bin_confs,
        )


# ── Post-Hoc Calibrator ─────────────────────────────────────────

class PostHocCalibrator:
    """Temperature scaling and Platt scaling for post-hoc calibration."""

    def __init__(self, method: str = "temperature"):
        self.method = method
        self._temperature: float = 1.0
        self._platt_a: float = 1.0
        self._platt_b: float = 0.0

    def fit(self, y_true: np.ndarray, logits: np.ndarray):
        """Fit calibrator on validation set."""
        if self.method == "temperature":
            # Grid search for optimal temperature
            best_t = 1.0
            best_ece = float("inf")
            cal = CalibrationMetrics()
            for t in np.arange(0.1, 5.0, 0.1):
                probs = _sigmoid_vec(logits / t)
                result = cal.compute(y_true, probs)
                if result.ece < best_ece:
                    best_ece = result.ece
                    best_t = t
            self._temperature = best_t
        else:
            # Platt scaling: logistic regression
            from numpy.linalg import lstsq
            X = np.c_[logits, np.ones(len(logits))]
            beta, *_ = lstsq(X, y_true, rcond=None)
            self._platt_a = float(beta[0])
            self._platt_b = float(beta[1]) if len(beta) > 1 else 0.0

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Apply learned calibration."""
        if self.method == "temperature":
            return _sigmoid_vec(logits / self._temperature)
        return _sigmoid_vec(self._platt_a * logits + self._platt_b)


# ── Selective Predictor ──────────────────────────────────────────

class SelectivePredictor:
    """Abstain from prediction when uncertainty exceeds threshold."""

    def __init__(self, uncertainty_threshold: float = 0.5,
                 coverage_target: float = 0.9):
        self.uncertainty_threshold = uncertainty_threshold
        self.coverage_target = coverage_target

    def predict_or_abstain(
        self,
        predictions: list[float],
        uncertainties: list[float],
    ) -> list[Optional[float]]:
        """Return prediction or None (abstain) based on uncertainty."""
        return [
            pred if unc <= self.uncertainty_threshold else None
            for pred, unc in zip(predictions, uncertainties)
        ]

    def compute_coverage(self, results: list[Optional[float]]) -> float:
        """Fraction of non-abstained predictions."""
        n_total = len(results)
        n_predicted = sum(1 for r in results if r is not None)
        return n_predicted / max(n_total, 1)

    def auto_threshold(
        self,
        uncertainties: list[float],
    ) -> float:
        """Find threshold that achieves target coverage."""
        sorted_u = sorted(uncertainties)
        idx = int(self.coverage_target * len(sorted_u))
        idx = min(idx, len(sorted_u) - 1)
        self.uncertainty_threshold = sorted_u[idx] if sorted_u else 0.5
        return self.uncertainty_threshold


# ── OOD Detector ─────────────────────────────────────────────────

class OODDetector:
    """Out-of-distribution detection via energy score and Mahalanobis distance."""

    def __init__(self, training_mean: Optional[np.ndarray] = None,
                 training_cov_inv: Optional[np.ndarray] = None):
        self.training_mean = training_mean
        self.training_cov_inv = training_cov_inv

    def fit(self, training_features: np.ndarray):
        """Compute training distribution statistics."""
        self.training_mean = np.mean(training_features, axis=0)
        cov = np.cov(training_features.T)
        cov += 1e-6 * np.eye(cov.shape[0])
        self.training_cov_inv = np.linalg.inv(cov)

    def mahalanobis_score(self, x: np.ndarray) -> float:
        """Mahalanobis distance to training distribution."""
        if self.training_mean is None or self.training_cov_inv is None:
            return 0.0
        d = min(len(x), len(self.training_mean))
        diff = x[:d] - self.training_mean[:d]
        return float(np.sqrt(diff @ self.training_cov_inv[:d, :d] @ diff))

    def energy_score(self, logits: np.ndarray, temperature: float = 1.0) -> float:
        """Energy-based OOD score: -T*log(sum(exp(logits/T)))."""
        log_sum_exp = np.log(np.sum(np.exp(logits / temperature)) + 1e-8)
        return float(-temperature * log_sum_exp)

    def is_ood(self, x: np.ndarray, threshold: float = 3.0) -> bool:
        """Detect if input is out-of-distribution."""
        return self.mahalanobis_score(x) > threshold


# ── Helpers ──────────────────────────────────────────────────────

def _sigmoid_vec(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
