"""
Cohort Analytics & Population-Level Views for SurvivorshipTwin.

Provides:
  - Cohort summary statistics (demographics, treatment patterns, outcomes)
  - Risk stratification: partition patients into risk tiers
  - Kaplan-Meier survival curves by subgroup
  - Population-level QoL trajectory clustering
  - Treatment pattern analysis
  - Outcome disparity detection across demographic groups
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════════

@dataclass
class CohortSummary:
    """Population-level summary statistics."""
    n_patients: int
    age_mean: float
    age_std: float
    age_median: float
    female_pct: float
    stage_distribution: dict[str, int]
    subtype_distribution: dict[str, int]
    treatment_patterns: dict[str, float]  # fraction receiving each modality
    median_follow_up_days: float
    recurrence_rate: float

@dataclass
class RiskStratum:
    """A risk-stratified subgroup."""
    tier: str  # low / intermediate / high
    n_patients: int
    patient_ids: list[str]
    mean_5yr_survival: float
    mean_recurrence_prob: float

@dataclass
class KaplanMeierCurve:
    """Kaplan-Meier estimates for a subgroup."""
    group_name: str
    time_points: list[float]
    survival_probs: list[float]
    n_at_risk: list[int]
    n_events: list[int]
    median_survival: float | None

@dataclass
class QoLCluster:
    """A cluster of patients with similar QoL trajectory shapes."""
    cluster_id: int
    n_patients: int
    label: str  # "improving", "stable", "declining", "U-shaped"
    centroid_values: list[float]
    patient_ids: list[str]

@dataclass
class DisparityResult:
    """Outcome disparity between demographic groups."""
    outcome: str
    group_a: str
    group_b: str
    mean_a: float
    mean_b: float
    absolute_difference: float
    p_value: float | None = None


# ═══════════════════════════════════════════════════════════════════
# Cohort Summariser
# ═══════════════════════════════════════════════════════════════════

class CohortSummariser:
    """Compute descriptive statistics for a survivorship cohort."""

    def summarise(self, records: list[dict[str, Any]]) -> CohortSummary:
        n = len(records)
        ages = [r.get("age_at_diagnosis", 60) or 60 for r in records]
        ages_arr = np.array(ages, dtype=np.float64)

        # Stage distribution
        stage_dist: dict[str, int] = {}
        for r in records:
            ds = r.get("disease") or {}
            stage = str(ds.get("stage_numeric", "unknown"))
            stage_dist[stage] = stage_dist.get(stage, 0) + 1

        # Subtype distribution
        subtype_dist: dict[str, int] = {}
        for r in records:
            ds = r.get("disease") or {}
            st = ds.get("subtype", "unknown") or "unknown"
            subtype_dist[st] = subtype_dist.get(st, 0) + 1

        # Treatment patterns
        tx_keys = [
            "had_surgery", "had_chemotherapy", "had_radiation",
            "had_endocrine_therapy", "had_targeted_therapy", "had_immunotherapy",
        ]
        tx_pats: dict[str, float] = {}
        for key in tx_keys:
            count = sum(1 for r in records
                        if (r.get("treatment") or {}).get(key, False))
            tx_pats[key] = count / max(n, 1)

        # Follow-up
        follow_ups = []
        for r in records:
            tx = r.get("treatment") or {}
            follow_ups.append(tx.get("total_treatment_days", 0) or 0)
        med_fu = float(np.median(follow_ups)) if follow_ups else 0.0

        return CohortSummary(
            n_patients=n,
            age_mean=float(ages_arr.mean()),
            age_std=float(ages_arr.std()),
            age_median=float(np.median(ages_arr)),
            female_pct=1.0,  # breast cancer cohort assumption
            stage_distribution=stage_dist,
            subtype_distribution=subtype_dist,
            treatment_patterns=tx_pats,
            median_follow_up_days=med_fu,
            recurrence_rate=0.0,
        )


# ═══════════════════════════════════════════════════════════════════
# Risk Stratification
# ═══════════════════════════════════════════════════════════════════

class RiskStratifier:
    """
    Stratify patients into risk tiers based on model predictions.
    """

    def __init__(self, thresholds: tuple[float, float] = (0.10, 0.25)):
        self.low_thresh, self.high_thresh = thresholds

    def stratify(
        self,
        predictions: list[dict[str, Any]],
    ) -> list[RiskStratum]:
        """
        Stratify from TwinPredictionResult dicts.

        Each dict should have:
          - patient_id: str
          - recurrence.composite_survival: list[float]
        """
        tiers: dict[str, list[dict]] = {"low": [], "intermediate": [], "high": []}

        for pred in predictions:
            pid = pred.get("patient_id", "?")
            surv = pred.get("recurrence", {}).get("composite_survival", [0.9])
            recurrence_prob = 1.0 - surv[-1]

            if recurrence_prob < self.low_thresh:
                tiers["low"].append({"pid": pid, "surv": surv[-1], "rp": recurrence_prob})
            elif recurrence_prob < self.high_thresh:
                tiers["intermediate"].append({"pid": pid, "surv": surv[-1], "rp": recurrence_prob})
            else:
                tiers["high"].append({"pid": pid, "surv": surv[-1], "rp": recurrence_prob})

        return [
            RiskStratum(
                tier=tier,
                n_patients=len(pats),
                patient_ids=[p["pid"] for p in pats],
                mean_5yr_survival=float(np.mean([p["surv"] for p in pats])) if pats else 0.0,
                mean_recurrence_prob=float(np.mean([p["rp"] for p in pats])) if pats else 0.0,
            )
            for tier, pats in tiers.items()
        ]


# ═══════════════════════════════════════════════════════════════════
# Kaplan-Meier Estimator
# ═══════════════════════════════════════════════════════════════════

class KaplanMeierEstimator:
    """
    Non-parametric Kaplan-Meier survival curve estimator.
    """

    def fit(
        self,
        times: np.ndarray,
        events: np.ndarray,
        group_name: str = "all",
    ) -> KaplanMeierCurve:
        """
        Estimate K-M curve from time-to-event data.

        Args:
            times: follow-up durations
            events: 1 = event observed, 0 = censored
            group_name: label for this subgroup
        """
        order = np.argsort(times)
        t_sorted = times[order]
        e_sorted = events[order]

        unique_times = np.unique(t_sorted[e_sorted == 1])
        surv_probs = []
        n_at_risk_list = []
        n_events_list = []
        surv = 1.0

        for t in unique_times:
            n_at_risk = int(np.sum(t_sorted >= t))
            n_ev = int(np.sum((t_sorted == t) & (e_sorted == 1)))
            surv *= (1.0 - n_ev / max(n_at_risk, 1))
            surv_probs.append(surv)
            n_at_risk_list.append(n_at_risk)
            n_events_list.append(n_ev)

        # Median survival
        med = None
        for i, s in enumerate(surv_probs):
            if s <= 0.5:
                med = float(unique_times[i])
                break

        return KaplanMeierCurve(
            group_name=group_name,
            time_points=unique_times.tolist(),
            survival_probs=surv_probs,
            n_at_risk=n_at_risk_list,
            n_events=n_events_list,
            median_survival=med,
        )

    def compare_groups(
        self,
        times: np.ndarray,
        events: np.ndarray,
        groups: np.ndarray,
    ) -> list[KaplanMeierCurve]:
        """Fit separate K-M curves per group."""
        curves = []
        for g in np.unique(groups):
            mask = groups == g
            curve = self.fit(times[mask], events[mask], group_name=str(g))
            curves.append(curve)
        return curves


# ═══════════════════════════════════════════════════════════════════
# QoL Trajectory Clustering
# ═══════════════════════════════════════════════════════════════════

class QoLClusterer:
    """
    Cluster patients by QoL trajectory shape using k-means.

    Identifies patterns like:
      - Steady improvers
      - Stable maintainers
      - Gradual decliners
      - U-shaped recovery
    """

    TRAJECTORY_LABELS = ["improving", "stable", "declining", "U-shaped"]

    def __init__(self, n_clusters: int = 4):
        self.n_clusters = n_clusters

    def cluster(
        self,
        patient_ids: list[str],
        trajectories: np.ndarray,  # (N, T) — one trajectory per patient
    ) -> list[QoLCluster]:
        """Cluster trajectories and label each cluster."""
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(trajectories)
        centroids = km.cluster_centers_

        clusters = []
        for ci in range(self.n_clusters):
            mask = labels == ci
            pids = [pid for pid, m in zip(patient_ids, mask) if m]
            centroid = centroids[ci]

            # Label by shape heuristic
            slope = centroid[-1] - centroid[0]
            mid = centroid[len(centroid) // 2]
            avg_end = (centroid[0] + centroid[-1]) / 2

            if slope > 2.0:
                label = "improving"
            elif slope < -2.0:
                label = "declining"
            elif mid < avg_end - 1.0:
                label = "U-shaped"
            else:
                label = "stable"

            clusters.append(QoLCluster(
                cluster_id=ci,
                n_patients=int(mask.sum()),
                label=label,
                centroid_values=centroid.tolist(),
                patient_ids=pids,
            ))

        return clusters


# ═══════════════════════════════════════════════════════════════════
# Disparity Detection
# ═══════════════════════════════════════════════════════════════════

class DisparityDetector:
    """
    Detect outcome disparities across demographic subgroups.

    Uses Welch's t-test for continuous outcomes and
    chi-squared test for categorical outcomes.
    """

    def detect(
        self,
        outcomes: np.ndarray,
        groups: np.ndarray,
        outcome_name: str = "5yr_survival",
    ) -> list[DisparityResult]:
        """Compare all pairs of groups."""
        from scipy import stats

        unique_groups = np.unique(groups)
        results = []

        for i in range(len(unique_groups)):
            for j in range(i + 1, len(unique_groups)):
                ga, gb = unique_groups[i], unique_groups[j]
                vals_a = outcomes[groups == ga]
                vals_b = outcomes[groups == gb]

                if len(vals_a) < 2 or len(vals_b) < 2:
                    continue

                mean_a = float(np.mean(vals_a))
                mean_b = float(np.mean(vals_b))
                _, p_val = stats.ttest_ind(vals_a, vals_b, equal_var=False)

                results.append(DisparityResult(
                    outcome=outcome_name,
                    group_a=str(ga),
                    group_b=str(gb),
                    mean_a=mean_a,
                    mean_b=mean_b,
                    absolute_difference=abs(mean_a - mean_b),
                    p_value=float(p_val),
                ))

        return results
