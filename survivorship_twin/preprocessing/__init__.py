"""
Data Preprocessing ETL Pipeline for SurvivorshipTwin.

Provides:
  - Clinical feature normalisation (z-score, min-max, robust)
  - Missing data imputation (KNN, iterative, median)
  - Feature engineering (interaction terms, temporal features)
  - Outlier detection and capping
  - Data validation and quality checks
  - Pipeline orchestrator that chains steps
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Pipeline Step Interface
# ═══════════════════════════════════════════════════════════════════

class PipelineStep(ABC):
    """Base class for ETL pipeline steps."""

    @abstractmethod
    def fit(self, data: dict[str, np.ndarray]) -> "PipelineStep":
        """Learn parameters from training data."""
        ...

    @abstractmethod
    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Apply transformation."""
        ...

    def fit_transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.fit(data).transform(data)


# ═══════════════════════════════════════════════════════════════════
# Normalisation
# ═══════════════════════════════════════════════════════════════════

class Normaliser(PipelineStep):
    """
    Per-feature normalisation.

    Supports:
      - "zscore": (x - mean) / std
      - "minmax": (x - min) / (max - min)
      - "robust": (x - median) / IQR
    """

    def __init__(self, method: str = "robust", columns: list[str] | None = None):
        self.method = method
        self.columns = columns
        self.stats: dict[str, dict[str, float]] = {}

    def fit(self, data: dict[str, np.ndarray]) -> "Normaliser":
        cols = self.columns or list(data.keys())
        for col in cols:
            if col not in data:
                continue
            arr = data[col].astype(np.float64)
            if self.method == "zscore":
                self.stats[col] = {"center": float(np.nanmean(arr)), "scale": float(np.nanstd(arr) + 1e-8)}
            elif self.method == "minmax":
                mn, mx = float(np.nanmin(arr)), float(np.nanmax(arr))
                self.stats[col] = {"center": mn, "scale": max(mx - mn, 1e-8)}
            else:  # robust
                med = float(np.nanmedian(arr))
                q1, q3 = np.nanpercentile(arr, [25, 75])
                self.stats[col] = {"center": med, "scale": max(float(q3 - q1), 1e-8)}
        return self

    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = dict(data)
        for col, st in self.stats.items():
            if col in out:
                out[col] = (out[col].astype(np.float64) - st["center"]) / st["scale"]
        return out


# ═══════════════════════════════════════════════════════════════════
# Missing Data Imputation
# ═══════════════════════════════════════════════════════════════════

class Imputer(PipelineStep):
    """
    Missing data imputation.

    Supports:
      - "median": replace NaN with column median
      - "mean": replace NaN with column mean
      - "knn": K-nearest-neighbour imputation (via scikit-learn)
      - "iterative": iterative multivariate imputation
    """

    def __init__(self, method: str = "median", n_neighbors: int = 5):
        self.method = method
        self.n_neighbors = n_neighbors
        self.fill_values: dict[str, float] = {}
        self._sklearn_imputer: Any = None

    def fit(self, data: dict[str, np.ndarray]) -> "Imputer":
        if self.method in ("median", "mean"):
            for col, arr in data.items():
                arr_f = arr.astype(np.float64)
                if self.method == "median":
                    self.fill_values[col] = float(np.nanmedian(arr_f))
                else:
                    self.fill_values[col] = float(np.nanmean(arr_f))
        elif self.method == "knn":
            from sklearn.impute import KNNImputer
            self._sklearn_imputer = KNNImputer(n_neighbors=self.n_neighbors)
            matrix = np.column_stack([data[c].astype(np.float64) for c in sorted(data)])
            self._sklearn_imputer.fit(matrix)
            self._col_order = sorted(data.keys())
        elif self.method == "iterative":
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
            self._sklearn_imputer = IterativeImputer(max_iter=20, random_state=42)
            matrix = np.column_stack([data[c].astype(np.float64) for c in sorted(data)])
            self._sklearn_imputer.fit(matrix)
            self._col_order = sorted(data.keys())
        return self

    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = dict(data)
        if self.method in ("median", "mean"):
            for col, fill in self.fill_values.items():
                if col in out:
                    arr = out[col].astype(np.float64).copy()
                    mask = np.isnan(arr)
                    arr[mask] = fill
                    out[col] = arr
        elif self._sklearn_imputer is not None:
            matrix = np.column_stack([out[c].astype(np.float64) for c in self._col_order])
            filled = self._sklearn_imputer.transform(matrix)
            for i, col in enumerate(self._col_order):
                out[col] = filled[:, i]
        return out


# ═══════════════════════════════════════════════════════════════════
# Outlier Handling
# ═══════════════════════════════════════════════════════════════════

class OutlierCapper(PipelineStep):
    """
    Winsorise outliers using IQR-based fences.
    """

    def __init__(self, iqr_mult: float = 3.0, columns: list[str] | None = None):
        self.iqr_mult = iqr_mult
        self.columns = columns
        self.bounds: dict[str, tuple[float, float]] = {}

    def fit(self, data: dict[str, np.ndarray]) -> "OutlierCapper":
        cols = self.columns or list(data.keys())
        for col in cols:
            if col not in data:
                continue
            arr = data[col].astype(np.float64)
            q1, q3 = np.nanpercentile(arr, [25, 75])
            iqr = q3 - q1
            self.bounds[col] = (q1 - self.iqr_mult * iqr, q3 + self.iqr_mult * iqr)
        return self

    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = dict(data)
        for col, (lo, hi) in self.bounds.items():
            if col in out:
                out[col] = np.clip(out[col].astype(np.float64), lo, hi)
        return out


# ═══════════════════════════════════════════════════════════════════
# Feature Engineering
# ═══════════════════════════════════════════════════════════════════

class FeatureEngineer(PipelineStep):
    """
    Derive clinically meaningful features:
      - treatment_intensity: composite exposure score
      - nodal_ratio: nodes_positive / nodes_examined
      - time_since_treatment_end: days since last treatment
      - receptor_triple: combined ER/PR/HER2 category
    """

    def fit(self, data: dict[str, np.ndarray]) -> "FeatureEngineer":
        return self  # stateless

    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = dict(data)

        # Nodal ratio
        pos = data.get("nodes_positive", np.zeros(1))
        exam = data.get("nodes_examined", np.ones(1))
        safe_exam = np.where(exam > 0, exam, 1.0)
        out["nodal_ratio"] = pos.astype(np.float64) / safe_exam.astype(np.float64)

        # Treatment intensity composite
        chemo = data.get("chemo_cycles", np.zeros(1)).astype(np.float64) / 12.0
        rad = data.get("radiation_fractions", np.zeros(1)).astype(np.float64) / 40.0
        anthra = data.get("anthracycline_cumulative_mg_m2", np.zeros(1)).astype(np.float64) / 600.0
        out["treatment_intensity"] = (chemo + rad + anthra) / 3.0

        # Genomic-clinical interaction
        if "genomic_risk_score" in data and "stage_numeric" in data:
            grs = data["genomic_risk_score"].astype(np.float64)
            stage = data["stage_numeric"].astype(np.float64)
            out["genomic_stage_interaction"] = grs * stage / 400.0

        return out


# ═══════════════════════════════════════════════════════════════════
# Data Quality Validator
# ═══════════════════════════════════════════════════════════════════

@dataclass
class QualityIssue:
    column: str
    issue_type: str
    severity: str
    detail: str

@dataclass
class QualityReport:
    n_records: int
    n_columns: int
    issues: list[QualityIssue] = field(default_factory=list)
    missing_rates: dict[str, float] = field(default_factory=dict)
    passed: bool = True


class DataValidator(PipelineStep):
    """
    Validate clinical data quality before model ingestion.
    """

    # Known clinical ranges
    RANGES = {
        "age_at_diagnosis": (18, 100),
        "tumor_size_mm": (0, 500),
        "nodes_positive": (0, 100),
        "nodes_examined": (0, 100),
        "ki67_percent": (0, 100),
        "radiation_dose_gy": (0, 100),
        "chemo_cycles": (0, 30),
        "genomic_risk_score": (0, 100),
    }

    def fit(self, data: dict[str, np.ndarray]) -> "DataValidator":
        return self

    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return data  # validator does not modify data

    def validate(self, data: dict[str, np.ndarray]) -> QualityReport:
        """Run validation checks and return a quality report."""
        n = max((arr.shape[0] for arr in data.values()), default=0)
        report = QualityReport(n_records=n, n_columns=len(data))

        for col, arr in data.items():
            arr_f = arr.astype(np.float64) if arr.dtype.kind != 'U' else arr
            miss_rate = float(np.isnan(arr_f).mean()) if arr_f.dtype.kind == 'f' else 0.0
            report.missing_rates[col] = miss_rate

            if miss_rate > 0.5:
                report.issues.append(QualityIssue(
                    col, "high_missing", "warning",
                    f"{miss_rate:.1%} missing values"
                ))

            if miss_rate >= 1.0:
                report.issues.append(QualityIssue(
                    col, "all_missing", "error",
                    "Column is entirely missing"
                ))
                report.passed = False

            if col in self.RANGES and arr_f.dtype.kind == 'f':
                lo, hi = self.RANGES[col]
                valid = arr_f[~np.isnan(arr_f)]
                if len(valid) > 0:
                    if valid.min() < lo or valid.max() > hi:
                        report.issues.append(QualityIssue(
                            col, "out_of_range", "warning",
                            f"Values outside expected [{lo}, {hi}]: "
                            f"min={valid.min():.1f}, max={valid.max():.1f}"
                        ))

        return report


# ═══════════════════════════════════════════════════════════════════
# ETL Pipeline Orchestrator
# ═══════════════════════════════════════════════════════════════════

class ETLPipeline:
    """
    Chain multiple PipelineSteps into a reproducible ETL pipeline.

    Usage:
        pipeline = ETLPipeline([
            DataValidator(),
            OutlierCapper(iqr_mult=3.0),
            Imputer(method="median"),
            FeatureEngineer(),
            Normaliser(method="robust"),
        ])
        pipeline.fit(train_data)
        processed = pipeline.transform(test_data)
    """

    def __init__(self, steps: list[PipelineStep] | None = None):
        self.steps = steps or self._default_steps()

    @staticmethod
    def _default_steps() -> list[PipelineStep]:
        return [
            DataValidator(),
            OutlierCapper(iqr_mult=3.0),
            Imputer(method="median"),
            FeatureEngineer(),
            Normaliser(method="robust"),
        ]

    def fit(self, data: dict[str, np.ndarray]) -> "ETLPipeline":
        current = data
        for step in self.steps:
            step.fit(current)
            current = step.transform(current)
        return self

    def transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        current = data
        for step in self.steps:
            current = step.transform(current)
        return current

    def fit_transform(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.fit(data).transform(data)

    def validate(self, data: dict[str, np.ndarray]) -> QualityReport:
        """Run data quality validation without transformation."""
        for step in self.steps:
            if isinstance(step, DataValidator):
                return step.validate(data)
        return DataValidator().validate(data)
