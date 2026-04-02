"""Health equity measurement, disparity algorithms, and bias-aware analytics."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class DisparityMetric:
    """Measured disparity between population subgroups."""
    metric_name: str
    group_a: str
    group_b: str
    value_a: float
    value_b: float
    absolute_difference: float = 0.0
    relative_ratio: float = 1.0
    statistically_significant: bool = False


@dataclass
class EquityDashboard:
    """Aggregate equity metrics for a cohort."""
    total_patients: int = 0
    demographic_distribution: dict[str, dict[str, int]] = field(default_factory=dict)
    disparities: list[DisparityMetric] = field(default_factory=list)
    equity_index: float = 1.0  # 1.0 = perfect equity


@dataclass
class BiasAuditResult:
    """Model fairness audit result."""
    model_name: str = ""
    protected_attribute: str = ""
    demographic_parity_diff: float = 0.0
    equalized_odds_diff: float = 0.0
    calibration_diff: float = 0.0
    passes_threshold: bool = True
    threshold: float = 0.1


# ── Disparity Calculator ──────────────────────────────────────────

class DisparityCalculator:
    """Compute absolute and relative disparities across subgroups."""

    def compute(
        self,
        metric_name: str,
        values_by_group: dict[str, list[float]],
    ) -> list[DisparityMetric]:
        """Compute pairwise disparities between all groups."""
        groups = sorted(values_by_group.keys())
        results: list[DisparityMetric] = []
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                mean_a = float(np.mean(values_by_group[a])) if values_by_group[a] else 0.0
                mean_b = float(np.mean(values_by_group[b])) if values_by_group[b] else 0.0
                abs_diff = abs(mean_a - mean_b)
                ratio = mean_a / max(mean_b, 1e-8)

                # Simple significance test (z-test approximation)
                n_a, n_b = len(values_by_group[a]), len(values_by_group[b])
                if n_a > 1 and n_b > 1:
                    se = np.sqrt(np.var(values_by_group[a]) / n_a +
                                 np.var(values_by_group[b]) / n_b)
                    z = abs_diff / max(se, 1e-8)
                    sig = z > 1.96
                else:
                    sig = False

                results.append(DisparityMetric(
                    metric_name, a, b, mean_a, mean_b, abs_diff, ratio, sig))
        return results


# ── Model Fairness Auditor ────────────────────────────────────────

class FairnessAuditor:
    """Audit ML model predictions for fairness across protected attributes."""

    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold

    def audit(
        self,
        model_name: str,
        protected_attribute: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        group_labels: np.ndarray,
    ) -> BiasAuditResult:
        """Compute demographic parity, equalized odds, calibration differences."""
        groups = np.unique(group_labels)
        if len(groups) < 2:
            return BiasAuditResult(model_name=model_name,
                                   protected_attribute=protected_attribute,
                                   passes_threshold=True, threshold=self.threshold)

        # Demographic parity: |P(Y_hat=1|A=0) - P(Y_hat=1|A=1)|
        pos_rates = []
        tpr_list = []
        for g in groups:
            mask = group_labels == g
            pos_rates.append(float(np.mean(y_pred[mask])))
            positive_mask = mask & (y_true == 1)
            if positive_mask.sum() > 0:
                tpr_list.append(float(np.mean(y_pred[positive_mask])))
            else:
                tpr_list.append(0.0)

        dp_diff = max(pos_rates) - min(pos_rates)
        eo_diff = max(tpr_list) - min(tpr_list) if tpr_list else 0.0

        # Calibration: |E[Y|Y_hat=1,A=0] - E[Y|Y_hat=1,A=1]|
        cal_rates = []
        for g in groups:
            mask = (group_labels == g) & (y_pred == 1)
            if mask.sum() > 0:
                cal_rates.append(float(np.mean(y_true[mask])))
        cal_diff = max(cal_rates) - min(cal_rates) if len(cal_rates) >= 2 else 0.0

        passes = dp_diff <= self.threshold and eo_diff <= self.threshold

        return BiasAuditResult(
            model_name=model_name,
            protected_attribute=protected_attribute,
            demographic_parity_diff=float(dp_diff),
            equalized_odds_diff=float(eo_diff),
            calibration_diff=float(cal_diff),
            passes_threshold=passes,
            threshold=self.threshold,
        )


# ── Equity-Adjusted Outcome Calculator ────────────────────────────

class EquityAdjustedCalculator:
    """Adjust outcome predictions for social determinants."""

    def __init__(self, sdoh_weight: float = 0.15):
        self.sdoh_weight = sdoh_weight

    def adjust(
        self,
        base_prediction: float,
        sdoh_composite_risk: float,
    ) -> float:
        """Apply SDoH adjustment to a base survival/outcome prediction."""
        adjustment = self.sdoh_weight * (sdoh_composite_risk - 0.5)
        return float(np.clip(base_prediction - adjustment, 0.0, 1.0))


# ── Representation Monitor ───────────────────────────────────────

class RepresentationMonitor:
    """Monitor demographic representation in datasets and models."""

    def compute_representation(
        self,
        demographics: dict[str, list[str]],
        reference_distribution: Optional[dict[str, dict[str, float]]] = None,
    ) -> dict[str, dict[str, float]]:
        """Compute representation ratios. Returns {attr: {group: ratio}}."""
        result = {}
        for attr, values in demographics.items():
            counts: dict[str, int] = {}
            for v in values:
                counts[v] = counts.get(v, 0) + 1
            total = len(values)
            proportions = {k: c / max(total, 1) for k, c in counts.items()}

            if reference_distribution and attr in reference_distribution:
                ref = reference_distribution[attr]
                ratios = {k: proportions.get(k, 0) / max(ref.get(k, 0.01), 0.01)
                          for k in set(proportions) | set(ref)}
                result[attr] = ratios
            else:
                result[attr] = proportions
        return result

    def underrepresented_groups(
        self, representation: dict[str, dict[str, float]], threshold: float = 0.5,
    ) -> list[tuple[str, str, float]]:
        """Return [(attribute, group, ratio)] for underrepresented groups."""
        under = []
        for attr, groups in representation.items():
            for group, ratio in groups.items():
                if ratio < threshold:
                    under.append((attr, group, ratio))
        return under


# ── Health Equity Feature Vector ──────────────────────────────────

class HealthEquityFeatureVector:
    """Encode equity-related features for the digital twin."""

    VECTOR_DIM = 8

    def encode(
        self,
        equity_index: float = 1.0,
        fairness_passes: bool = True,
        sdoh_risk: float = 0.0,
        underrepresented: bool = False,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        vec[0] = equity_index
        vec[1] = float(fairness_passes)
        vec[2] = sdoh_risk
        vec[3] = float(underrepresented)
        return vec
