"""Causal inference: structural causal models, ATE/CATE, counterfactuals."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class CausalEdge:
    """Directed edge in a causal DAG."""
    source: str
    target: str
    weight: float = 1.0
    edge_type: str = "direct"  # direct / confounded / mediated


@dataclass
class CausalEffect:
    """Estimated causal effect."""
    treatment: str
    outcome: str
    estimate: float
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    p_value: float = 1.0
    method: str = ""


# ── Structural Causal Model ──────────────────────────────────────

class StructuralCausalModel:
    """Structural Causal Model (SCM) with variable assignments and noise."""

    def __init__(self):
        self._variables: dict[str, dict[str, Any]] = {}
        self._edges: list[CausalEdge] = []

    def add_variable(self, name: str, parents: Optional[list[str]] = None,
                     noise_std: float = 0.1):
        self._variables[name] = {"parents": parents or [], "noise_std": noise_std}

    def add_edge(self, source: str, target: str, weight: float = 1.0):
        self._edges.append(CausalEdge(source, target, weight))
        if target in self._variables:
            if source not in self._variables[target]["parents"]:
                self._variables[target]["parents"].append(source)

    def sample(self, n: int = 100, interventions: Optional[dict[str, float]] = None) -> dict[str, np.ndarray]:
        """Sample from SCM, optionally with do-interventions."""
        rng = np.random.default_rng()
        data: dict[str, np.ndarray] = {}
        interventions = interventions or {}

        # Topological sort
        order = self._topological_sort()

        for var in order:
            if var in interventions:
                data[var] = np.full(n, interventions[var])
                continue
            info = self._variables[var]
            noise = rng.normal(0, info["noise_std"], n)
            val = noise
            for edge in self._edges:
                if edge.target == var and edge.source in data:
                    val = val + edge.weight * data[edge.source]
            data[var] = val
        return data

    def _topological_sort(self) -> list[str]:
        visited: set[str] = set()
        order: list[str] = []

        def dfs(v: str):
            if v in visited:
                return
            visited.add(v)
            for p in self._variables.get(v, {}).get("parents", []):
                dfs(p)
            order.append(v)

        for v in self._variables:
            dfs(v)
        return order


# ── DAG Discoverer ───────────────────────────────────────────────

class DAGDiscoverer:
    """Constraint-based causal DAG discovery (PC-algorithm inspired)."""

    def discover(self, data: np.ndarray, variable_names: list[str],
                 alpha: float = 0.05) -> list[CausalEdge]:
        """Discover causal edges from observational data using partial correlations."""
        n_vars = data.shape[1]
        edges: list[CausalEdge] = []

        # Correlation-based skeleton
        corr = np.corrcoef(data.T)
        n_samples = data.shape[0]

        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                r = corr[i, j]
                # Fisher z-test for significance
                z = 0.5 * np.log((1 + abs(r) + 1e-10) / (1 - abs(r) + 1e-10))
                se = 1.0 / np.sqrt(max(n_samples - 3, 1))
                p_val = 2 * (1 - _norm_cdf(abs(z) / se))

                if p_val < alpha:
                    edges.append(CausalEdge(
                        variable_names[i], variable_names[j], float(abs(r))))
        return edges


# ── ATE Estimator ────────────────────────────────────────────────

class ATEEstimator:
    """Average Treatment Effect estimation via IPW and outcome regression."""

    def ipw_estimate(
        self,
        treatment: np.ndarray,
        outcome: np.ndarray,
        propensity: np.ndarray,
    ) -> CausalEffect:
        """Inverse Probability Weighting ATE estimate."""
        # Clip propensity for stability
        ps = np.clip(propensity, 0.01, 0.99)

        treated = treatment == 1
        control = treatment == 0

        ate = (float(np.mean(outcome[treated] / ps[treated])) -
               float(np.mean(outcome[control] / (1 - ps[control]))))

        # Bootstrap CI
        boot_ates = []
        rng = np.random.default_rng(42)
        for _ in range(200):
            idx = rng.choice(len(treatment), len(treatment), replace=True)
            t_b, o_b, p_b = treatment[idx], outcome[idx], ps[idx]
            tr = t_b == 1
            ct = t_b == 0
            if tr.sum() > 0 and ct.sum() > 0:
                b_ate = (np.mean(o_b[tr] / p_b[tr]) - np.mean(o_b[ct] / (1 - p_b[ct])))
                boot_ates.append(float(b_ate))

        boots = np.array(boot_ates) if boot_ates else np.array([ate])
        return CausalEffect(
            treatment="binary_treatment", outcome="outcome",
            estimate=ate,
            ci_lower=float(np.percentile(boots, 2.5)),
            ci_upper=float(np.percentile(boots, 97.5)),
            method="IPW",
        )


# ── CATE Estimator ───────────────────────────────────────────────

class CATEEstimator:
    """Conditional Average Treatment Effect (heterogeneous effects)."""

    def t_learner(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
    ) -> np.ndarray:
        """T-learner: separate models for treated/control. Returns CATE per sample."""
        from numpy.linalg import lstsq

        treated = treatment == 1
        control = treatment == 0

        # Simple linear models
        if treated.sum() < 2 or control.sum() < 2:
            return np.zeros(len(X))

        X1 = np.c_[np.ones(treated.sum()), X[treated]]
        X0 = np.c_[np.ones(control.sum()), X[control]]

        beta1, *_ = lstsq(X1, outcome[treated], rcond=None)
        beta0, *_ = lstsq(X0, outcome[control], rcond=None)

        X_full = np.c_[np.ones(len(X)), X]
        mu1 = X_full @ beta1
        mu0 = X_full @ beta0
        return mu1 - mu0


# ── Instrumental Variable Engine ─────────────────────────────────

class InstrumentalVariableEngine:
    """Two-stage least squares IV estimation."""

    def estimate(
        self,
        instrument: np.ndarray,
        treatment: np.ndarray,
        outcome: np.ndarray,
    ) -> CausalEffect:
        """2SLS IV estimate."""
        n = len(instrument)
        # Stage 1: regress treatment on instrument
        Z = np.c_[np.ones(n), instrument]
        from numpy.linalg import lstsq
        beta1, *_ = lstsq(Z, treatment, rcond=None)
        treatment_hat = Z @ beta1

        # Stage 2: regress outcome on predicted treatment
        T_hat = np.c_[np.ones(n), treatment_hat]
        beta2, *_ = lstsq(T_hat, outcome, rcond=None)

        iv_estimate = float(beta2[1]) if len(beta2) > 1 else 0.0

        return CausalEffect(
            treatment="instrumented", outcome="outcome",
            estimate=iv_estimate, method="2SLS",
        )


# ── Counterfactual Predictor ────────────────────────────────────

class CounterfactualPredictor:
    """Generate counterfactual predictions under alternative treatments."""

    def predict(
        self,
        scm: StructuralCausalModel,
        observed: dict[str, float],
        intervention: dict[str, float],
        target: str,
        n_samples: int = 500,
    ) -> dict[str, float]:
        """Estimate counterfactual outcome under intervention."""
        # Factual (no intervention)
        factual = scm.sample(n_samples)
        # Counterfactual (with intervention)
        cf = scm.sample(n_samples, interventions=intervention)

        return {
            "factual_mean": float(np.mean(factual.get(target, [0]))),
            "counterfactual_mean": float(np.mean(cf.get(target, [0]))),
            "treatment_effect": float(np.mean(cf.get(target, [0])) -
                                      np.mean(factual.get(target, [0]))),
        }


# ── Mediation Analyser ──────────────────────────────────────────

class MediationAnalyser:
    """Causal mediation analysis (Baron & Kenny + product method)."""

    def analyse(
        self,
        treatment: np.ndarray,
        mediator: np.ndarray,
        outcome: np.ndarray,
    ) -> dict[str, float]:
        """Decompose total effect into direct + indirect (mediated) effects."""
        from numpy.linalg import lstsq
        n = len(treatment)
        ones = np.ones(n)

        # Path a: treatment → mediator
        X_a = np.c_[ones, treatment]
        beta_a, *_ = lstsq(X_a, mediator, rcond=None)
        a = float(beta_a[1])

        # Path b: mediator → outcome (controlling for treatment)
        X_b = np.c_[ones, treatment, mediator]
        beta_b, *_ = lstsq(X_b, outcome, rcond=None)
        c_prime = float(beta_b[1])  # direct effect
        b = float(beta_b[2])

        # Total effect
        X_c = np.c_[ones, treatment]
        beta_c, *_ = lstsq(X_c, outcome, rcond=None)
        total = float(beta_c[1])

        indirect = a * b
        return {
            "total_effect": total,
            "direct_effect": c_prime,
            "indirect_effect": indirect,
            "mediated_proportion": indirect / max(abs(total), 1e-8),
        }


# ── Causal Sensitivity Analyser ──────────────────────────────────

class CausalSensitivityAnalyser:
    """Sensitivity analysis for unmeasured confounding (E-value, Rosenbaum bounds)."""

    def e_value(self, risk_ratio: float) -> float:
        """Compute E-value: minimum confounding strength that could explain away effect."""
        rr = max(risk_ratio, 1.0 / max(risk_ratio, 1e-8))
        return float(rr + np.sqrt(rr * (rr - 1)))

    def rosenbaum_bounds(
        self,
        treatment: np.ndarray,
        outcome: np.ndarray,
        gammas: Optional[list[float]] = None,
    ) -> dict[float, float]:
        """Rosenbaum sensitivity bounds for matched pairs."""
        gammas = gammas or [1.0, 1.5, 2.0, 3.0]
        treated = treatment == 1
        n_t = treated.sum()
        mean_diff = float(np.mean(outcome[treated]) - np.mean(outcome[~treated]))

        results = {}
        for gamma in gammas:
            # Upper bound on p-value under Gamma confounding
            critical_value = abs(mean_diff) / max(np.sqrt(n_t + 1e-8) * (1 + gamma) / (2 * gamma), 1e-8)
            p_bound = 2 * (1 - _norm_cdf(critical_value))
            results[gamma] = float(p_bound)
        return results


# ── Helpers ──────────────────────────────────────────────────────

def _norm_cdf(x: float) -> float:
    """Standard normal CDF approximation."""
    return float(0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))))
