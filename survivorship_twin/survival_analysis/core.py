"""Survival analysis: competing risks, cure-rate, multi-state, joint models."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class SurvivalCurve:
    """Estimated survival or CIF curve."""
    times: list[float] = field(default_factory=list)
    probabilities: list[float] = field(default_factory=list)
    ci_lower: list[float] = field(default_factory=list)
    ci_upper: list[float] = field(default_factory=list)
    label: str = ""


@dataclass
class SurvivalPrediction:
    """Individual survival prediction."""
    median_survival: float = 0.0
    survival_at_5yr: float = 0.0
    survival_at_10yr: float = 0.0
    risk_score: float = 0.0


# ── Competing Risks Model ────────────────────────────────────────

class CompetingRisksModel:
    """Fine-Gray subdistribution hazard model for competing risks."""

    def __init__(self, n_causes: int = 2):
        self.n_causes = n_causes
        self._betas: list[np.ndarray] = []

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray):
        """Fit cause-specific models. events: 0=censored, 1..n_causes."""
        rng = np.random.default_rng(42)
        self._betas = []
        for cause in range(1, self.n_causes + 1):
            # Simple pseudo-likelihood: weighted Cox-like beta
            event_mask = events == cause
            if event_mask.sum() < 2:
                self._betas.append(np.zeros(X.shape[1]))
                continue
            # Solve weighted least squares as approximation
            X_e = X[event_mask]
            t_e = times[event_mask]
            from numpy.linalg import lstsq
            beta, *_ = lstsq(X_e, np.log(t_e + 1), rcond=None)
            self._betas.append(beta)

    def cumulative_incidence(
        self, X: np.ndarray, cause: int, times: list[float],
    ) -> SurvivalCurve:
        """Estimate cumulative incidence function for a specific cause."""
        if cause < 1 or cause > len(self._betas):
            return SurvivalCurve(times=times, probabilities=[0.0] * len(times))

        beta = self._betas[cause - 1]
        d = min(len(X), len(beta))
        risk = float(np.dot(X[:d], beta[:d]))

        # Simple parametric CIF: 1 - exp(-baseline * exp(risk))
        probs = []
        for t in times:
            baseline_cif = 1 - np.exp(-(t / 50.0) ** 1.5)  # Weibull-ish
            cif = 1 - (1 - baseline_cif) ** np.exp(risk * 0.1)
            probs.append(float(np.clip(cif, 0, 1)))
        return SurvivalCurve(times=times, probabilities=probs, label=f"cause_{cause}")


# ── Cure-Rate Model ──────────────────────────────────────────────

class CureRateModel:
    """Mixture cure-rate model: fraction cured + survival among uncured."""

    def __init__(self, cure_fraction: float = 0.3):
        self.cure_fraction = cure_fraction

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray):
        """Estimate cure fraction from long-term survivors."""
        # Simple: proportion censored at last time
        late_censored = (events == 0) & (times > np.percentile(times, 75))
        self.cure_fraction = float(np.clip(late_censored.mean() * 1.5, 0.05, 0.95))

    def survival(self, t: float, risk_score: float = 0.0) -> float:
        """S(t) = cure_fraction + (1 - cure_fraction) * S_u(t)."""
        # Weibull for uncured
        k, lam = 1.5, 30.0
        s_uncured = np.exp(-(t / lam) ** k * np.exp(risk_score * 0.1))
        return float(self.cure_fraction + (1 - self.cure_fraction) * s_uncured)

    def is_cured_probability(self, t: float, risk_score: float = 0.0) -> float:
        """P(cured | survived to t)."""
        s_t = self.survival(t, risk_score)
        if s_t < 1e-8:
            return 0.0
        return float(self.cure_fraction / s_t)


# ── Multi-State Model ───────────────────────────────────────────

class MultiStateModel:
    """Multi-state survival model (illness-death, cancer progression)."""

    def __init__(self, states: list[str], transitions: list[tuple[str, str]]):
        self.states = states
        self.transitions = transitions
        self._state_idx = {s: i for i, s in enumerate(states)}
        n = len(states)
        self._intensity_matrix = np.zeros((n, n))

    def set_intensity(self, from_state: str, to_state: str, rate: float):
        i, j = self._state_idx[from_state], self._state_idx[to_state]
        self._intensity_matrix[i, j] = rate
        self._intensity_matrix[i, i] = -sum(
            self._intensity_matrix[i, k] for k in range(len(self.states)) if k != i
        )

    def transition_probabilities(self, t: float) -> np.ndarray:
        """Compute P(t) = exp(Q*t) via matrix exponential approximation."""
        # Padé approximation: exp(Qt) ≈ (I + Qt/n)^n
        n_steps = max(int(t * 10), 1)
        dt = t / n_steps
        step = np.eye(len(self.states)) + self._intensity_matrix * dt
        result = np.eye(len(self.states))
        for _ in range(n_steps):
            result = result @ step
        return np.clip(result, 0, 1)

    def state_occupancy(self, initial_state: str, times: list[float]) -> dict[str, list[float]]:
        """Compute probability of being in each state at each time."""
        idx = self._state_idx[initial_state]
        init = np.zeros(len(self.states))
        init[idx] = 1.0

        occupancy = {s: [] for s in self.states}
        for t in times:
            P = self.transition_probabilities(t)
            probs = init @ P
            for s, p in zip(self.states, probs):
                occupancy[s].append(float(p))
        return occupancy


# ── Landmark Predictor ───────────────────────────────────────────

class LandmarkPredictor:
    """Landmark analysis: dynamic predictions conditional on surviving to landmark."""

    def predict(
        self,
        X: np.ndarray,
        landmark_time: float,
        prediction_horizon: float,
        base_survival_fn: Any = None,
    ) -> SurvivalPrediction:
        """Predict survival at horizon conditional on surviving to landmark."""
        # Simple Cox-like risk score
        risk = float(np.sum(X[:8] * np.array([0.1, -0.05, 0.08, -0.03, 0.06, -0.02, 0.04, -0.01])[:min(8, len(X))]))

        # Conditional survival
        k, lam = 1.5, 50.0
        s_landmark = np.exp(-(landmark_time / lam) ** k * np.exp(risk))
        s_horizon = np.exp(-((landmark_time + prediction_horizon) / lam) ** k * np.exp(risk))
        cond_survival = s_horizon / max(s_landmark, 1e-8)

        return SurvivalPrediction(
            survival_at_5yr=float(np.clip(cond_survival, 0, 1)),
            risk_score=risk,
        )


# ── RMST Estimator ───────────────────────────────────────────────

class RMSTEstimator:
    """Restricted Mean Survival Time estimation."""

    def estimate(
        self,
        times: np.ndarray,
        events: np.ndarray,
        tau: float = 60.0,
    ) -> dict[str, float]:
        """Compute RMST via Kaplan-Meier integration up to tau."""
        # Simple KM
        unique_times = np.sort(np.unique(times[events == 1]))
        unique_times = unique_times[unique_times <= tau]
        n = len(times)
        survival = 1.0
        km_times = [0.0]
        km_surv = [1.0]

        for t in unique_times:
            at_risk = np.sum(times >= t)
            events_at_t = np.sum((times == t) & (events == 1))
            if at_risk > 0:
                survival *= (1 - events_at_t / at_risk)
            km_times.append(float(t))
            km_surv.append(float(survival))

        km_times.append(float(tau))
        km_surv.append(float(survival))

        # Trapezoidal integration
        rmst = sum(
            (km_times[i + 1] - km_times[i]) * km_surv[i]
            for i in range(len(km_times) - 1)
        )
        return {"rmst": float(rmst), "tau": tau}


# ── AFT Model ────────────────────────────────────────────────────

class AFTModel:
    """Accelerated Failure Time model (log-normal / log-logistic)."""

    def __init__(self, distribution: str = "log_normal"):
        self.distribution = distribution
        self._beta: Optional[np.ndarray] = None
        self._sigma: float = 1.0

    def fit(self, X: np.ndarray, log_times: np.ndarray):
        """Fit AFT via OLS on log(T) = X*beta + sigma*epsilon."""
        from numpy.linalg import lstsq
        X_aug = np.c_[np.ones(len(X)), X]
        beta, *_ = lstsq(X_aug, log_times, rcond=None)
        self._beta = beta
        residuals = log_times - X_aug @ beta
        self._sigma = float(np.std(residuals)) + 1e-8

    def predict_median(self, X: np.ndarray) -> float:
        """Predict median survival time."""
        if self._beta is None:
            return 0.0
        x_aug = np.concatenate([[1.0], X])
        d = min(len(x_aug), len(self._beta))
        log_t = float(np.dot(x_aug[:d], self._beta[:d]))
        return float(np.exp(log_t))

    def acceleration_factor(self, X: np.ndarray) -> float:
        """Compute acceleration factor: exp(X*beta)."""
        if self._beta is None:
            return 1.0
        x_aug = np.concatenate([[1.0], X])
        d = min(len(x_aug), len(self._beta))
        return float(np.exp(np.dot(x_aug[:d], self._beta[:d])))


# ── Time-Varying Cox Model ───────────────────────────────────────

class TimeVaryingCoxModel:
    """Cox PH model with time-varying covariates."""

    def __init__(self):
        self._beta: Optional[np.ndarray] = None

    def fit(self, X_intervals: list[tuple[float, float, np.ndarray, int]]):
        """Fit from interval data: [(t_start, t_stop, covariates, event)]."""
        # Collect all intervals
        if not X_intervals:
            return
        dim = len(X_intervals[0][2])
        X_all = np.array([x[2] for x in X_intervals])
        events = np.array([x[3] for x in X_intervals])

        # Simple approximation: logistic regression on events
        from numpy.linalg import lstsq
        X_aug = np.c_[np.ones(len(X_all)), X_all]
        beta, *_ = lstsq(X_aug, events.astype(float), rcond=None)
        self._beta = beta[1:]  # drop intercept

    def hazard_ratio(self, X: np.ndarray) -> float:
        if self._beta is None:
            return 1.0
        d = min(len(X), len(self._beta))
        return float(np.exp(np.dot(X[:d], self._beta[:d])))


# ── Joint Model ──────────────────────────────────────────────────

class JointModel:
    """Joint model for longitudinal + survival outcomes."""

    def __init__(self, n_longitudinal_features: int = 4):
        self.n_features = n_longitudinal_features
        self._alpha: Optional[np.ndarray] = None  # longitudinal → survival link
        self._gamma: Optional[np.ndarray] = None  # survival baseline covariates

    def fit(
        self,
        longitudinal: np.ndarray,  # (n_patients, n_timepoints, n_features)
        survival_times: np.ndarray,
        events: np.ndarray,
    ):
        """Simplified two-stage fit: (1) longitudinal model, (2) survival model."""
        n_patients = longitudinal.shape[0]
        # Use last observation as summary
        last_obs = longitudinal[:, -1, :]  # (n_patients, n_features)

        from numpy.linalg import lstsq
        X = np.c_[np.ones(n_patients), last_obs]
        beta, *_ = lstsq(X, np.log(survival_times + 1), rcond=None)
        self._alpha = beta[1:]

    def dynamic_prediction(
        self,
        longitudinal_history: np.ndarray,
        current_time: float,
        horizon: float,
    ) -> SurvivalPrediction:
        """Predict survival given longitudinal history up to current time."""
        # Use latest measurements
        latest = longitudinal_history[-1] if len(longitudinal_history) > 0 else np.zeros(self.n_features)

        if self._alpha is not None:
            d = min(len(latest), len(self._alpha))
            risk = float(np.dot(latest[:d], self._alpha[:d]))
        else:
            risk = 0.0

        # Weibull baseline
        k, lam = 1.5, 50.0
        s_now = np.exp(-(current_time / lam) ** k * np.exp(risk * 0.1))
        s_horizon = np.exp(-((current_time + horizon) / lam) ** k * np.exp(risk * 0.1))
        cond_surv = float(s_horizon / max(s_now, 1e-8))

        return SurvivalPrediction(
            survival_at_5yr=float(np.clip(cond_surv, 0, 1)),
            risk_score=risk,
            median_survival=float(lam * (-np.log(0.5)) ** (1 / k) * np.exp(-risk * 0.1 / k)),
        )
