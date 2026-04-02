"""Temporal modelling: Neural CDEs, change-points, Hawkes processes, continuous-time survival."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class TimeSeries:
    """Irregular time series with observation times and values."""
    times: list[float] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)  # [time_steps, features]
    mask: Optional[list[list[bool]]] = None  # observation mask


@dataclass
class ChangePoint:
    """Detected change point in a time series."""
    time: float
    index: int
    magnitude: float
    direction: str = "increase"  # increase / decrease
    confidence: float = 0.0


# ── Neural CDE Model ────────────────────────────────────────────

class NeuralCDEModel:
    """Neural Controlled Differential Equation for irregular time series.

    Simplified implementation: uses step-wise Euler integration of
    dh/dt = f_theta(h) * dX/dt where X is the data-driven control path.
    """

    def __init__(self, hidden_dim: int = 32, n_layers: int = 2):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        rng = np.random.default_rng(42)
        self._W = rng.standard_normal((hidden_dim, hidden_dim)) * 0.01
        self._b = np.zeros(hidden_dim)

    def _vector_field(self, h: np.ndarray, dx_dt: np.ndarray) -> np.ndarray:
        """f(h) * dX/dt — single-layer tanh vector field."""
        return np.tanh(self._W @ h + self._b) * dx_dt[:self.hidden_dim]

    def forward(self, ts: TimeSeries) -> np.ndarray:
        """Integrate CDE over irregular observations. Returns final hidden state."""
        if not ts.times or not ts.values:
            return np.zeros(self.hidden_dim)

        h = np.zeros(self.hidden_dim)
        for i in range(1, len(ts.times)):
            dt = ts.times[i] - ts.times[i - 1]
            if dt <= 0:
                continue
            val = np.array(ts.values[i])
            prev = np.array(ts.values[i - 1])
            dx_dt = (val - prev) / dt
            # Pad or truncate to hidden_dim
            dx_dt_padded = np.zeros(self.hidden_dim)
            dx_dt_padded[:min(len(dx_dt), self.hidden_dim)] = dx_dt[:self.hidden_dim]
            # Euler step
            h = h + dt * self._vector_field(h, dx_dt_padded)
        return h


# ── Change Point Detector ────────────────────────────────────────

class ChangePointDetector:
    """CUSUM / PELT-inspired change point detection on irregular time series."""

    def __init__(self, threshold: float = 2.0, min_segment: int = 3):
        self.threshold = threshold
        self.min_segment = min_segment

    def detect(self, values: list[float], times: Optional[list[float]] = None) -> list[ChangePoint]:
        """Detect change points using CUSUM-like statistics."""
        if len(values) < 2 * self.min_segment:
            return []

        times = times or list(range(len(values)))
        arr = np.array(values)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr)) + 1e-8

        cusum_pos = np.zeros(len(arr))
        cusum_neg = np.zeros(len(arr))
        change_points = []

        for i in range(1, len(arr)):
            z = (arr[i] - mean_val) / std_val
            cusum_pos[i] = max(0, cusum_pos[i - 1] + z - 0.5)
            cusum_neg[i] = max(0, cusum_neg[i - 1] - z - 0.5)

            if cusum_pos[i] > self.threshold and i >= self.min_segment:
                magnitude = float(cusum_pos[i])
                change_points.append(ChangePoint(
                    times[i], i, magnitude, "increase",
                    confidence=min(magnitude / (self.threshold * 2), 1.0)))
                cusum_pos[i] = 0

            if cusum_neg[i] > self.threshold and i >= self.min_segment:
                magnitude = float(cusum_neg[i])
                change_points.append(ChangePoint(
                    times[i], i, magnitude, "decrease",
                    confidence=min(magnitude / (self.threshold * 2), 1.0)))
                cusum_neg[i] = 0

        return change_points


# ── Temporal Attention Layer ─────────────────────────────────────

class TemporalAttentionLayer:
    """Time-aware attention: weight observations by recency and relevance."""

    def __init__(self, dim: int = 32, decay_rate: float = 0.1):
        self.dim = dim
        self.decay_rate = decay_rate
        rng = np.random.default_rng(0)
        self._Wq = rng.standard_normal((dim, dim)) * 0.01
        self._Wk = rng.standard_normal((dim, dim)) * 0.01
        self._Wv = rng.standard_normal((dim, dim)) * 0.01

    def attend(
        self, query_time: float, times: list[float],
        values: np.ndarray,
    ) -> np.ndarray:
        """Time-decayed attention over historical observations."""
        n = len(times)
        if n == 0:
            return np.zeros(self.dim)

        # Pad/truncate values to dim
        V = np.zeros((n, self.dim))
        d = min(values.shape[1] if values.ndim > 1 else values.shape[0], self.dim)
        if values.ndim == 1:
            V[0, :d] = values[:d]
        else:
            V[:, :d] = values[:, :d]

        Q = V @ self._Wq
        K = V @ self._Wk
        Vp = V @ self._Wv

        # Scaled dot-product + time decay
        scores = Q @ K.T / np.sqrt(self.dim)
        time_diffs = np.array([abs(query_time - t) for t in times])
        decay = np.exp(-self.decay_rate * time_diffs)
        scores = scores * decay[np.newaxis, :]

        # Softmax
        exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attn = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + 1e-8)

        out = attn @ Vp
        return out.mean(axis=0)


# ── Hawkes Process Model ─────────────────────────────────────────

class HawkesProcessModel:
    """Self-exciting Hawkes process for clinical event modelling."""

    def __init__(self, mu: float = 0.1, alpha: float = 0.5, beta: float = 1.0):
        self.mu = mu      # base intensity
        self.alpha = alpha  # excitation magnitude
        self.beta = beta   # decay rate

    def intensity(self, t: float, history: list[float]) -> float:
        """Compute conditional intensity at time t."""
        lam = self.mu
        for t_i in history:
            if t_i < t:
                lam += self.alpha * np.exp(-self.beta * (t - t_i))
        return float(lam)

    def simulate(self, T: float = 100.0) -> list[float]:
        """Thinning algorithm to simulate event times."""
        rng = np.random.default_rng()
        events: list[float] = []
        t = 0.0
        while t < T:
            lam_star = self.intensity(t, events) + self.alpha  # upper bound
            dt = -np.log(max(rng.random(), 1e-10)) / max(lam_star, 1e-10)
            t += dt
            if t >= T:
                break
            lam_t = self.intensity(t, events)
            if rng.random() < lam_t / max(lam_star, 1e-10):
                events.append(t)
        return events


# ── Temporal Interpolator ────────────────────────────────────────

class TemporalInterpolator:
    """Interpolate irregular time series to regular grid."""

    def linear_interpolate(
        self, times: list[float], values: list[float],
        target_times: list[float],
    ) -> list[float]:
        return list(np.interp(target_times, times, values))

    def forward_fill(
        self, times: list[float], values: list[float],
        target_times: list[float],
    ) -> list[float]:
        """Last observation carried forward."""
        result = []
        for t in target_times:
            val = 0.0
            for ti, vi in zip(times, values):
                if ti <= t:
                    val = vi
            result.append(val)
        return result

    def gaussian_process(
        self, times: list[float], values: list[float],
        target_times: list[float], length_scale: float = 1.0,
    ) -> tuple[list[float], list[float]]:
        """GP interpolation with RBF kernel — returns (means, stds)."""
        X = np.array(times).reshape(-1, 1)
        y = np.array(values)
        X_star = np.array(target_times).reshape(-1, 1)

        # RBF kernel
        def rbf(x1, x2, ls=length_scale):
            d = x1 - x2.T
            return np.exp(-0.5 * d ** 2 / ls ** 2)

        K = rbf(X, X) + 1e-6 * np.eye(len(X))
        K_star = rbf(X_star, X)
        K_ss = rbf(X_star, X_star)

        K_inv = np.linalg.inv(K)
        mu = K_star @ K_inv @ y
        cov = K_ss - K_star @ K_inv @ K_star.T
        std = np.sqrt(np.maximum(np.diag(cov), 0))

        return list(mu), list(std)


# ── Multi-Resolution Fuser ───────────────────────────────────────

class MultiResolutionFuser:
    """Fuse time series at different sampling rates."""

    def align_and_fuse(
        self,
        series: dict[str, tuple[list[float], list[float]]],
        target_times: list[float],
    ) -> dict[str, list[float]]:
        """Align multiple series to common time grid via interpolation."""
        interp = TemporalInterpolator()
        result = {}
        for name, (times, values) in series.items():
            result[name] = interp.linear_interpolate(times, values, target_times)
        return result


# ── Continuous-Time Survival ─────────────────────────────────────

class ContinuousTimeSurvival:
    """Continuous-time survival model with neural hazard function."""

    def __init__(self, n_features: int = 16):
        self.n_features = n_features
        rng = np.random.default_rng(1)
        self._beta = rng.standard_normal(n_features) * 0.01

    def hazard(self, t: float, x: np.ndarray) -> float:
        """Compute instantaneous hazard h(t|x) = h0(t) * exp(beta'x)."""
        # Weibull baseline: h0(t) = k/lambda * (t/lambda)^(k-1)
        k, lam = 1.5, 50.0
        h0 = (k / lam) * (max(t, 0.01) / lam) ** (k - 1)
        x_trunc = x[:self.n_features] if len(x) >= self.n_features else np.pad(x, (0, self.n_features - len(x)))
        return float(h0 * np.exp(np.dot(self._beta, x_trunc)))

    def survival(self, t: float, x: np.ndarray, n_steps: int = 100) -> float:
        """Numerical integration of survival: S(t) = exp(-∫h(s)ds)."""
        dt = t / max(n_steps, 1)
        cum_hazard = sum(self.hazard(i * dt, x) * dt for i in range(1, n_steps + 1))
        return float(np.exp(-cum_hazard))
