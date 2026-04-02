"""Cost-effectiveness analysis: QALY, DALY, Markov models, ICER, budget impact."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class HealthState:
    """Health state for Markov / microsimulation models."""
    name: str
    utility: float = 1.0  # 0 = death, 1 = perfect health
    annual_cost: float = 0.0
    is_absorbing: bool = False


@dataclass
class CEAResult:
    """Cost-effectiveness analysis result."""
    strategy: str
    total_cost: float = 0.0
    total_qaly: float = 0.0
    total_daly: float = 0.0
    icer: float = 0.0  # vs comparator
    dominated: bool = False


# ── QALY Estimator ───────────────────────────────────────────────

class QALYEstimator:
    """Quality-Adjusted Life Year estimation using EQ-5D / utility mapping."""

    _EQ5D_VALUES: dict[str, float] = {
        "perfect_health": 1.0,
        "post_surgery_recovery": 0.75,
        "on_chemotherapy": 0.55,
        "long_term_survivorship": 0.85,
        "recurrence_treatment": 0.50,
        "palliative_care": 0.35,
        "death": 0.0,
    }

    def estimate(
        self,
        health_states: list[tuple[str, float]],
        discount_rate: float = 0.03,
    ) -> float:
        """Compute discounted QALY from (state, duration_years) pairs."""
        qaly = 0.0
        years_elapsed = 0.0
        for state, duration in health_states:
            utility = self._EQ5D_VALUES.get(state, 0.7)
            for year in range(int(np.ceil(duration))):
                yr_frac = min(1.0, duration - year)
                discount = 1.0 / (1 + discount_rate) ** (years_elapsed + year)
                qaly += utility * yr_frac * discount
            years_elapsed += duration
        return float(qaly)

    def utility_decrement(self, base_utility: float, adverse_events: list[str]) -> float:
        """Apply utility decrements for adverse events."""
        decrements = {
            "fatigue": 0.05, "nausea": 0.08, "neuropathy": 0.10,
            "lymphedema": 0.07, "cognitive_impairment": 0.06,
            "depression": 0.09, "pain": 0.08,
        }
        total_dec = sum(decrements.get(ae, 0.03) for ae in adverse_events)
        return max(base_utility - total_dec, 0.0)


# ── DALY Estimator ───────────────────────────────────────────────

class DALYEstimator:
    """Disability-Adjusted Life Year estimation."""

    def estimate(
        self,
        years_life_lost: float,
        years_lived_with_disability: float,
        disability_weight: float = 0.3,
    ) -> float:
        """DALY = YLL + YLD."""
        yld = years_lived_with_disability * disability_weight
        return float(years_life_lost + yld)


# ── Markov Cost Model ───────────────────────────────────────────

class MarkovCostModel:
    """Markov cohort model for cost-effectiveness evaluation."""

    def __init__(self, states: list[HealthState], cycle_length: float = 1.0):
        self.states = {s.name: s for s in states}
        self.cycle_length = cycle_length
        self._transition_matrix: Optional[np.ndarray] = None
        self._state_names: list[str] = [s.name for s in states]

    def set_transitions(self, matrix: np.ndarray):
        """Set transition probability matrix (row-stochastic)."""
        self._transition_matrix = matrix

    def simulate(
        self,
        initial_distribution: np.ndarray,
        n_cycles: int = 20,
        discount_rate: float = 0.03,
    ) -> CEAResult:
        """Run Markov trace and compute total cost + QALY."""
        if self._transition_matrix is None:
            raise ValueError("Transition matrix not set")

        dist = initial_distribution.copy()
        total_cost = 0.0
        total_qaly = 0.0

        for cycle in range(n_cycles):
            discount = 1.0 / (1 + discount_rate) ** (cycle * self.cycle_length)
            for i, name in enumerate(self._state_names):
                state = self.states[name]
                cost = dist[i] * state.annual_cost * self.cycle_length * discount
                qaly = dist[i] * state.utility * self.cycle_length * discount
                total_cost += cost
                total_qaly += qaly
            dist = dist @ self._transition_matrix

        return CEAResult(
            strategy="markov", total_cost=total_cost, total_qaly=total_qaly,
        )


# ── Twin Microsimulator ─────────────────────────────────────────

class TwinMicrosimulator:
    """Individual-level microsimulation using digital twin predictions."""

    def __init__(self, n_patients: int = 1000, n_years: int = 10):
        self.n_patients = n_patients
        self.n_years = n_years

    def simulate(
        self,
        initial_features: np.ndarray,
        transition_fn: Any = None,
        cost_fn: Any = None,
    ) -> list[CEAResult]:
        """Run microsimulation for n patients."""
        rng = np.random.default_rng(42)
        results = []

        for i in range(min(self.n_patients, len(initial_features))):
            total_cost = 0.0
            total_qaly = 0.0
            state = initial_features[i].copy()

            for year in range(self.n_years):
                utility = float(np.clip(0.8 - 0.01 * np.abs(state).sum(), 0, 1))
                cost = float(5000 + 1000 * np.abs(state[:3]).sum()) if len(state) >= 3 else 5000.0
                total_qaly += utility / (1.03 ** year)
                total_cost += cost / (1.03 ** year)
                # Simple state transition
                state = state + rng.standard_normal(state.shape) * 0.05

            results.append(CEAResult(
                strategy=f"patient_{i}",
                total_cost=total_cost,
                total_qaly=total_qaly,
            ))
        return results


# ── ICER Calculator ──────────────────────────────────────────────

class ICERCalculator:
    """Incremental Cost-Effectiveness Ratio calculation."""

    def compute(
        self,
        intervention: CEAResult,
        comparator: CEAResult,
    ) -> float:
        """ICER = ΔCost / ΔQALY."""
        delta_cost = intervention.total_cost - comparator.total_cost
        delta_qaly = intervention.total_qaly - comparator.total_qaly
        if abs(delta_qaly) < 1e-8:
            return float("inf") if delta_cost > 0 else 0.0
        return float(delta_cost / delta_qaly)

    def is_cost_effective(self, icer: float, wtp_threshold: float = 50000.0) -> bool:
        """Check against willingness-to-pay threshold."""
        return icer <= wtp_threshold

    def frontier(self, strategies: list[CEAResult]) -> list[CEAResult]:
        """Compute cost-effectiveness frontier (non-dominated strategies)."""
        sorted_s = sorted(strategies, key=lambda s: s.total_qaly)
        frontier = [sorted_s[0]]
        for s in sorted_s[1:]:
            if s.total_cost <= frontier[-1].total_cost:
                s.dominated = False
                frontier.append(s)
            else:
                s.dominated = True
        return frontier


# ── Budget Impact Analyser ───────────────────────────────────────

class BudgetImpactAnalyser:
    """Budget impact analysis for adoption of new interventions."""

    def analyse(
        self,
        population_size: int,
        current_cost_per_patient: float,
        new_cost_per_patient: float,
        adoption_rate_by_year: list[float],
    ) -> dict[str, list[float]]:
        """Compute annual budget impact over adoption horizon."""
        annual_impact = []
        cumulative = []
        total = 0.0

        for year, rate in enumerate(adoption_rate_by_year):
            n_adopters = int(population_size * rate)
            n_current = population_size - n_adopters
            year_cost = n_adopters * new_cost_per_patient + n_current * current_cost_per_patient
            baseline = population_size * current_cost_per_patient
            impact = year_cost - baseline
            annual_impact.append(impact)
            total += impact
            cumulative.append(total)

        return {
            "annual_impact": annual_impact,
            "cumulative_impact": cumulative,
            "years": list(range(len(adoption_rate_by_year))),
        }


# ── Value of Information Engine ──────────────────────────────────

class ValueOfInformationEngine:
    """Expected Value of Perfect/Partial Information (EVPI/EVPPI)."""

    def evpi(
        self,
        net_benefits: np.ndarray,
    ) -> float:
        """EVPI = E[max(NB)] - max(E[NB]) over Monte Carlo PSA samples.
        net_benefits shape: (n_simulations, n_strategies)"""
        if net_benefits.ndim != 2:
            return 0.0
        e_max = float(np.mean(np.max(net_benefits, axis=1)))
        max_e = float(np.max(np.mean(net_benefits, axis=0)))
        return max(e_max - max_e, 0.0)

    def evppi(
        self,
        net_benefits: np.ndarray,
        parameter_values: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """Expected Value of Partial Perfect Information for a single parameter."""
        if net_benefits.ndim != 2 or parameter_values.ndim != 1:
            return 0.0
        bins = np.linspace(parameter_values.min(), parameter_values.max(), n_bins + 1)
        conditional_max = 0.0
        for i in range(n_bins):
            mask = (parameter_values >= bins[i]) & (parameter_values < bins[i + 1])
            if mask.sum() > 0:
                conditional_max += float(np.max(np.mean(net_benefits[mask], axis=0))) * mask.sum()
        conditional_max /= len(parameter_values)
        unconditional_max = float(np.max(np.mean(net_benefits, axis=0)))
        return max(conditional_max - unconditional_max, 0.0)
