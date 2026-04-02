"""
Baselines and Ablation Framework.

Implements the baselines and ablation studies described in the project plan:

Baselines:
  - Cox PH model (recurrence)
  - Gradient-boosted survival (recurrence)
  - Independent domain models (late effects)
  - Simple mixed-effects (QoL)
  - Last-observation-carried-forward (QoL)

Ablations:
  - no_treatment_timeline
  - no_pro_history
  - no_care_experience
  - no_disease_biology
  - no_instrument_harmonization
  - no_imaging
  - recurrence_only_baseline
  - independent_domain_baselines
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from lifelines import CoxPHFitter
    LIFELINES_AVAILABLE = True
except ImportError:
    LIFELINES_AVAILABLE = False

try:
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis
    SKSURV_AVAILABLE = True
except ImportError:
    SKSURV_AVAILABLE = False

from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from survivorship_twin.evaluation.metrics import (
    concordance_index,
    ordinal_accuracy,
    trajectory_rmse,
)

logger = logging.getLogger(__name__)


@dataclass
class BaselineResult:
    name: str
    metrics: dict[str, float]
    description: str


class CoxPHBaseline:
    """Standard Cox proportional hazards baseline for recurrence."""

    def __init__(self):
        self.model = CoxPHFitter(penalizer=0.1) if LIFELINES_AVAILABLE else None

    def fit_predict(
        self,
        features: np.ndarray,
        event_times: np.ndarray,
        event_occurred: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> BaselineResult:
        import pandas as pd

        if not LIFELINES_AVAILABLE:
            return BaselineResult("cox_ph", {"error": "lifelines not installed"}, "")

        names = feature_names or [f"f_{i}" for i in range(features.shape[1])]
        df = pd.DataFrame(features, columns=names)
        df["time"] = event_times
        df["event"] = event_occurred

        self.model.fit(df, duration_col="time", event_col="event")
        risk_scores = self.model.predict_partial_hazard(df[names]).values.flatten()

        c_index = concordance_index(event_times, risk_scores, event_occurred)

        return BaselineResult(
            name="cox_ph",
            metrics={"concordance_index": c_index},
            description="Standard Cox PH model on disease + treatment features",
        )


class GBSurvivalBaseline:
    """Gradient-boosted survival model baseline."""

    def fit_predict(
        self,
        features: np.ndarray,
        event_times: np.ndarray,
        event_occurred: np.ndarray,
    ) -> BaselineResult:
        if not SKSURV_AVAILABLE:
            return BaselineResult("gb_survival", {"error": "scikit-survival not installed"}, "")

        y = np.array(
            [(bool(e), t) for e, t in zip(event_occurred, event_times)],
            dtype=[("event", bool), ("time", float)],
        )
        model = GradientBoostingSurvivalAnalysis(
            n_estimators=100, max_depth=3, random_state=42
        )
        model.fit(features, y)
        risk_scores = model.predict(features)
        c_index = concordance_index(event_times, risk_scores, event_occurred)

        return BaselineResult(
            name="gb_survival",
            metrics={"concordance_index": c_index},
            description="Gradient-boosted survival analysis on structured features",
        )


class IndependentDomainBaseline:
    """Independent models for each late-effect domain (no joint modeling)."""

    def fit_predict(
        self,
        features: np.ndarray,
        targets: dict[str, np.ndarray],
    ) -> BaselineResult:
        results = {}
        for domain, y in targets.items():
            model = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42)
            model.fit(features, y.astype(int))
            preds = model.predict(features)
            results[domain] = {
                "accuracy": ordinal_accuracy(preds, y),
            }

        return BaselineResult(
            name="independent_domain",
            metrics=results,
            description="Independent GBM classifier per late-effect domain",
        )


class LastObservationBaseline:
    """LOCF baseline for QoL trajectory prediction."""

    def predict(
        self,
        trajectories: np.ndarray,
    ) -> BaselineResult:
        """
        Args:
            trajectories: (N, T, D) — N patients, T timepoints, D QoL domains
        """
        # LOCF: predict each future timepoint as the last observed value
        N, T, D = trajectories.shape
        predictions = np.zeros_like(trajectories)
        predictions[:, 0] = trajectories[:, 0]

        for t in range(1, T):
            mask = ~np.isnan(trajectories[:, t])
            predictions[:, t] = np.where(
                np.isnan(trajectories[:, t - 1, np.newaxis]).any(axis=-1, keepdims=True),
                predictions[:, t - 1],
                trajectories[:, t - 1],
            )

        rmses = {}
        for d in range(D):
            domain_name = ["physical", "mental", "social"][d] if d < 3 else f"domain_{d}"
            rmses[domain_name] = trajectory_rmse(predictions[:, :, d], trajectories[:, :, d])

        return BaselineResult(
            name="locf",
            metrics=rmses,
            description="Last-observation-carried-forward baseline for QoL",
        )


class AblationRunner:
    """
    Runs ablation experiments by selectively disabling input branches
    and comparing performance to the full model.
    """

    ABLATIONS = [
        "no_treatment_timeline",
        "no_pro_history",
        "no_care_experience",
        "no_disease_biology",
        "no_instrument_harmonization",
        "no_imaging",
    ]

    def __init__(self, model_class, base_config: dict):
        self.model_class = model_class
        self.base_config = base_config

    def get_ablation_config(self, ablation_name: str) -> dict:
        """Get a modified config with the specified branch disabled."""
        config = dict(self.base_config)

        if ablation_name == "no_treatment_timeline":
            config["treatment_timeline"] = None
        elif ablation_name == "no_pro_history":
            config["experience_timeline"] = None
        elif ablation_name == "no_care_experience":
            config["experience_summary"] = None
            config["experience_timeline"] = None
        elif ablation_name == "no_disease_biology":
            config["genomic_features"] = None
        elif ablation_name == "no_instrument_harmonization":
            config["harmonized_emb"] = None
        elif ablation_name == "no_imaging":
            config["use_imaging"] = False

        return config

    def run_all_ablations(
        self,
        train_fn,
        eval_fn,
    ) -> dict[str, Any]:
        """
        Run full model + all ablations and return comparative results.
        """
        results = {}

        # Full model
        logger.info("Running full model...")
        full_metrics = train_fn(self.base_config)
        results["full_model"] = full_metrics

        # Ablations
        for ablation in self.ABLATIONS:
            logger.info(f"Running ablation: {ablation}")
            abl_config = self.get_ablation_config(ablation)
            abl_metrics = train_fn(abl_config)
            results[ablation] = abl_metrics

            # Compute delta
            for metric_name in full_metrics:
                if isinstance(full_metrics[metric_name], (int, float)):
                    delta = full_metrics[metric_name] - abl_metrics.get(metric_name, 0)
                    results[f"{ablation}_delta_{metric_name}"] = delta

        return results
