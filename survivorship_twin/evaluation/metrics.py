"""
Evaluation metrics for SurvivorshipTwin.

Survival metrics, ordinal accuracy, trajectory quality, and composite scores.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from sksurv.metrics import concordance_index_censored, brier_score, cumulative_dynamic_auc
    SKSURV_AVAILABLE = True
except ImportError:
    SKSURV_AVAILABLE = False

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


# ═══════════════════════════════════════════════════════════════════
# Survival / Recurrence Metrics
# ═══════════════════════════════════════════════════════════════════

def concordance_index(
    event_times: np.ndarray,
    predicted_risk: np.ndarray,
    event_occurred: np.ndarray,
) -> float:
    """Compute Harrell's concordance index."""
    if SKSURV_AVAILABLE:
        c_index, _, _, _, _ = concordance_index_censored(
            event_occurred.astype(bool), event_times, predicted_risk
        )
        return c_index
    # Fallback: manual implementation
    n = len(event_times)
    concordant = 0
    discordant = 0
    tied = 0

    for i in range(n):
        for j in range(i + 1, n):
            if not event_occurred[i] and not event_occurred[j]:
                continue
            if event_occurred[i] and event_times[i] < event_times[j]:
                if predicted_risk[i] > predicted_risk[j]:
                    concordant += 1
                elif predicted_risk[i] < predicted_risk[j]:
                    discordant += 1
                else:
                    tied += 1
            elif event_occurred[j] and event_times[j] < event_times[i]:
                if predicted_risk[j] > predicted_risk[i]:
                    concordant += 1
                elif predicted_risk[j] < predicted_risk[i]:
                    discordant += 1
                else:
                    tied += 1

    total = concordant + discordant + tied
    return concordant / total if total > 0 else 0.5


def time_dependent_auc(
    event_times: np.ndarray,
    predicted_risk: np.ndarray,
    event_occurred: np.ndarray,
    horizons_days: list[int],
) -> dict[int, float]:
    """Compute time-dependent AUC at each horizon."""
    results = {}
    for horizon in horizons_days:
        # Binary label: event before horizon
        labels = (event_occurred.astype(bool)) & (event_times <= horizon)
        still_at_risk = (event_times >= horizon) | event_occurred.astype(bool)

        # Filter to relevant subjects
        mask = still_at_risk | labels
        if mask.sum() < 10 or labels[mask].sum() < 2:
            results[horizon] = float("nan")
            continue

        try:
            auc = roc_auc_score(labels[mask], predicted_risk[mask])
            results[horizon] = auc
        except ValueError:
            results[horizon] = float("nan")

    return results


def calibration_score(
    event_times: np.ndarray,
    predicted_survival: np.ndarray,
    event_occurred: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute calibration error (Hosmer-Lemeshow style)."""
    risk = 1 - predicted_survival
    bins = np.linspace(0, 1, n_bins + 1)
    calibration_error = 0.0
    n_total = 0

    for i in range(n_bins):
        mask = (risk >= bins[i]) & (risk < bins[i + 1])
        if mask.sum() == 0:
            continue
        predicted_rate = risk[mask].mean()
        observed_rate = event_occurred[mask].mean()
        calibration_error += mask.sum() * (predicted_rate - observed_rate) ** 2
        n_total += mask.sum()

    return np.sqrt(calibration_error / max(n_total, 1))


# ═══════════════════════════════════════════════════════════════════
# Late Effects Metrics
# ═══════════════════════════════════════════════════════════════════

def ordinal_accuracy(predicted_grades: np.ndarray, true_grades: np.ndarray) -> float:
    """Exact match accuracy for ordinal severity grades."""
    return accuracy_score(true_grades, np.round(predicted_grades).astype(int))


def ordinal_mae(predicted_grades: np.ndarray, true_grades: np.ndarray) -> float:
    """Mean absolute error for severity grades (captures near-misses)."""
    return mean_absolute_error(true_grades, predicted_grades)


def domain_macro_f1(predicted_grades: np.ndarray, true_grades: np.ndarray) -> float:
    """Macro F1 across severity levels."""
    return f1_score(true_grades, np.round(predicted_grades).astype(int), average="macro", zero_division=0)


def domain_auc(predicted_probs: np.ndarray, true_grades: np.ndarray) -> float:
    """One-vs-rest AUC for multi-class severity."""
    try:
        return roc_auc_score(
            true_grades, predicted_probs, multi_class="ovr", average="macro"
        )
    except ValueError:
        return float("nan")


# ═══════════════════════════════════════════════════════════════════
# QoL Trajectory Metrics
# ═══════════════════════════════════════════════════════════════════

def trajectory_rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    """RMSE over non-NaN timepoints in QoL trajectory."""
    mask = ~np.isnan(actual)
    if mask.sum() == 0:
        return float("nan")
    return np.sqrt(mean_squared_error(actual[mask], predicted[mask]))


def trajectory_r2(predicted: np.ndarray, actual: np.ndarray) -> float:
    """R² over non-NaN timepoints."""
    mask = ~np.isnan(actual)
    if mask.sum() < 2:
        return float("nan")
    return r2_score(actual[mask], predicted[mask])


def trajectory_correlation(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Pearson correlation between predicted and actual QoL trajectories."""
    mask = ~np.isnan(actual)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(predicted[mask], actual[mask])[0, 1])


# ═══════════════════════════════════════════════════════════════════
# Care Plan Metrics
# ═══════════════════════════════════════════════════════════════════

def precision_at_k(predicted_probs: np.ndarray, true_labels: np.ndarray, k: int = 5) -> float:
    """Precision at top-k priorities."""
    top_k = np.argsort(predicted_probs)[::-1][:k]
    return true_labels[top_k].mean()


def ndcg_at_k(predicted_probs: np.ndarray, true_labels: np.ndarray, k: int = 5) -> float:
    """NDCG at k for priority ranking."""
    ranked_idx = np.argsort(predicted_probs)[::-1][:k]
    dcg = sum(true_labels[idx] / np.log2(rank + 2) for rank, idx in enumerate(ranked_idx))

    ideal_idx = np.argsort(true_labels)[::-1][:k]
    idcg = sum(true_labels[idx] / np.log2(rank + 2) for rank, idx in enumerate(ideal_idx))

    return dcg / idcg if idcg > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════
# Composite Evaluation Report
# ═══════════════════════════════════════════════════════════════════

def full_evaluation_report(
    recurrence_preds: dict,
    late_effect_preds: dict,
    qol_preds: dict,
    functional_preds: dict,
    care_plan_preds: dict,
    targets: dict,
) -> dict:
    """
    Generate a comprehensive evaluation report across all prediction families.
    """
    report = {}

    # Recurrence
    if "recurrence" in targets:
        t = targets["recurrence"]
        r = recurrence_preds
        report["recurrence"] = {
            "concordance_index": concordance_index(
                t["event_time"], r["risk_score"], t["event_occurred"]
            ),
            "time_dependent_auc": time_dependent_auc(
                t["event_time"], r["risk_score"], t["event_occurred"],
                horizons_days=[365, 1095, 1825]
            ),
            "calibration": calibration_score(
                t["event_time"], r["survival_prob"], t["event_occurred"]
            ),
        }

    # Late effects
    if "late_effects" in targets:
        report["late_effects"] = {}
        for domain in late_effect_preds:
            report["late_effects"][domain] = {
                "accuracy": ordinal_accuracy(
                    late_effect_preds[domain]["grade"],
                    targets["late_effects"][domain]
                ),
                "mae": ordinal_mae(
                    late_effect_preds[domain]["grade"],
                    targets["late_effects"][domain]
                ),
                "macro_f1": domain_macro_f1(
                    late_effect_preds[domain]["grade"],
                    targets["late_effects"][domain]
                ),
            }

    # QoL trajectories
    if "qol" in targets:
        report["qol"] = {}
        for domain in ["physical", "mental", "social"]:
            if domain in qol_preds and domain in targets["qol"]:
                report["qol"][domain] = {
                    "rmse": trajectory_rmse(qol_preds[domain], targets["qol"][domain]),
                    "r2": trajectory_r2(qol_preds[domain], targets["qol"][domain]),
                    "correlation": trajectory_correlation(
                        qol_preds[domain], targets["qol"][domain]
                    ),
                }

    # Care plan
    if "care_plan" in targets:
        report["care_plan"] = {
            "precision_at_5": precision_at_k(
                care_plan_preds["probs"], targets["care_plan"]["labels"], k=5
            ),
            "ndcg_at_5": ndcg_at_k(
                care_plan_preds["probs"], targets["care_plan"]["labels"], k=5
            ),
        }

    return report
