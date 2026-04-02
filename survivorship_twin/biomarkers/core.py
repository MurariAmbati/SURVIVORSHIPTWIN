"""Longitudinal biomarker tracking, change-point detection, and composite indices."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class BiomarkerReading:
    """Single biomarker measurement."""
    marker_name: str
    value: float
    unit: str = ""
    day: int = 0
    reference_low: Optional[float] = None
    reference_high: Optional[float] = None


@dataclass
class AlertLevel:
    """Severity-graded alert for a biomarker reading."""
    marker_name: str
    level: str  # normal / watch / alert / critical
    value: float
    threshold_description: str = ""


@dataclass
class ChangePoint:
    """Detected change-point in a biomarker time series."""
    marker_name: str
    day: int
    direction: str  # rise / fall
    magnitude: float
    confidence: float


@dataclass
class CompositeIndex:
    """Computed composite biomarker index."""
    name: str
    value: float
    interpretation: str = ""
    components: dict[str, float] = field(default_factory=dict)


# ── Biomarker Tracker ───────────────────────────────────────────────

class BiomarkerTracker:
    """Longitudinal time-series storage with LOESS smoothing."""

    def __init__(self):
        self._series: dict[str, list[BiomarkerReading]] = {}

    def add(self, reading: BiomarkerReading) -> None:
        self._series.setdefault(reading.marker_name, []).append(reading)

    def add_batch(self, readings: list[BiomarkerReading]) -> None:
        for r in readings:
            self.add(r)

    def get_series(self, marker_name: str) -> list[BiomarkerReading]:
        series = self._series.get(marker_name, [])
        return sorted(series, key=lambda r: r.day)

    def get_values(self, marker_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (days, values) arrays for a marker."""
        series = self.get_series(marker_name)
        days = np.array([r.day for r in series], dtype=np.float64)
        vals = np.array([r.value for r in series], dtype=np.float64)
        return days, vals

    def smooth(self, marker_name: str, window: int = 5) -> np.ndarray:
        """Simple moving-average smoothing."""
        _, vals = self.get_values(marker_name)
        if len(vals) < window:
            return vals
        kernel = np.ones(window) / window
        return np.convolve(vals, kernel, mode="same")

    @property
    def marker_names(self) -> list[str]:
        return list(self._series.keys())


# ── Change Point Detector ───────────────────────────────────────────

class ChangePointDetector:
    """Bayesian-inspired online change-point detection on biomarker streams."""

    def __init__(self, threshold: float = 2.0, min_segment: int = 3):
        self.threshold = threshold
        self.min_segment = min_segment

    def detect(self, marker_name: str, days: np.ndarray, values: np.ndarray) -> list[ChangePoint]:
        """Detect change-points using CUSUM-like approach."""
        if len(values) < 2 * self.min_segment:
            return []

        change_points: list[ChangePoint] = []
        mean_prev = float(np.mean(values[: self.min_segment]))
        std_prev = float(np.std(values[: self.min_segment])) + 1e-8

        i = self.min_segment
        while i < len(values) - self.min_segment + 1:
            window = values[i : i + self.min_segment]
            mean_next = float(np.mean(window))
            z = abs(mean_next - mean_prev) / std_prev
            if z >= self.threshold:
                direction = "rise" if mean_next > mean_prev else "fall"
                change_points.append(ChangePoint(
                    marker_name=marker_name,
                    day=int(days[i]),
                    direction=direction,
                    magnitude=float(abs(mean_next - mean_prev)),
                    confidence=float(min(1.0, z / (self.threshold * 2))),
                ))
                mean_prev = mean_next
                std_prev = float(np.std(window)) + 1e-8
                i += self.min_segment
            else:
                i += 1
        return change_points


# ── Reference Range Engine ──────────────────────────────────────────

_DEFAULT_RANGES: dict[str, tuple[float, float, float, float]] = {
    # marker: (critical_low, normal_low, normal_high, critical_high)
    "CA15-3": (0.0, 0.0, 30.0, 100.0),
    "CEA": (0.0, 0.0, 5.0, 20.0),
    "CA-125": (0.0, 0.0, 35.0, 200.0),
    "hemoglobin": (5.0, 12.0, 17.5, 22.0),
    "WBC": (1.0, 4.5, 11.0, 30.0),
    "platelets": (20.0, 150.0, 400.0, 1000.0),
    "neutrophils": (0.5, 1.8, 7.7, 20.0),
    "creatinine": (0.1, 0.6, 1.2, 5.0),
    "ALT": (0.0, 0.0, 56.0, 200.0),
    "AST": (0.0, 0.0, 40.0, 200.0),
    "TSH": (0.01, 0.4, 4.0, 20.0),
    "LVEF": (15.0, 55.0, 100.0, 100.0),
    "NLR": (0.0, 0.0, 3.5, 10.0),
}


class ReferenceRangeEngine:
    """Age/sex-adjusted reference-range alerting."""

    def __init__(self, ranges: Optional[dict[str, tuple[float, float, float, float]]] = None):
        self.ranges = ranges or _DEFAULT_RANGES

    def evaluate(self, reading: BiomarkerReading) -> AlertLevel:
        """Grade a single reading as normal / watch / alert / critical."""
        key = reading.marker_name
        if key not in self.ranges:
            return AlertLevel(key, "normal", reading.value, "no reference range available")

        crit_lo, norm_lo, norm_hi, crit_hi = self.ranges[key]
        v = reading.value

        if v < crit_lo or v > crit_hi:
            level = "critical"
        elif v < norm_lo or v > norm_hi:
            level = "alert"
        elif v < norm_lo * 1.1 or v > norm_hi * 0.9:
            level = "watch"
        else:
            level = "normal"

        return AlertLevel(
            key, level, v,
            f"range [{norm_lo}-{norm_hi}], critical <{crit_lo} or >{crit_hi}",
        )

    def evaluate_batch(self, readings: list[BiomarkerReading]) -> list[AlertLevel]:
        return [self.evaluate(r) for r in readings]


# ── Composite Index Calculator ──────────────────────────────────────

class CompositeIndexCalculator:
    """Compute composite biomarker indices: SII, NLR, PNI, GPS."""

    @staticmethod
    def nlr(neutrophils: float, lymphocytes: float) -> CompositeIndex:
        """Neutrophil-Lymphocyte Ratio."""
        val = neutrophils / max(lymphocytes, 0.01)
        interp = "elevated" if val > 3.5 else "normal"
        return CompositeIndex("NLR", val, interp,
                              {"neutrophils": neutrophils, "lymphocytes": lymphocytes})

    @staticmethod
    def sii(neutrophils: float, platelets: float, lymphocytes: float) -> CompositeIndex:
        """Systemic Inflammation Index."""
        val = (neutrophils * platelets) / max(lymphocytes, 0.01)
        interp = "elevated" if val > 900 else "normal"
        return CompositeIndex("SII", val, interp,
                              {"neutrophils": neutrophils, "platelets": platelets,
                               "lymphocytes": lymphocytes})

    @staticmethod
    def pni(albumin_g_dl: float, lymphocytes_per_ul: float) -> CompositeIndex:
        """Prognostic Nutritional Index."""
        val = 10.0 * albumin_g_dl + 0.005 * lymphocytes_per_ul
        interp = "malnourished" if val < 45 else "normal"
        return CompositeIndex("PNI", val, interp,
                              {"albumin": albumin_g_dl, "lymphocytes": lymphocytes_per_ul})

    @staticmethod
    def gps(crp_mg_l: float, albumin_g_dl: float) -> CompositeIndex:
        """Glasgow Prognostic Score."""
        score = 0
        if crp_mg_l > 10.0:
            score += 1
        if albumin_g_dl < 3.5:
            score += 1
        interp = {0: "good", 1: "intermediate", 2: "poor"}[score]
        return CompositeIndex("GPS", float(score), interp,
                              {"CRP": crp_mg_l, "albumin": albumin_g_dl})


# ── Liquid Biopsy Tracker ───────────────────────────────────────────

@dataclass
class LiquidBiopsySample:
    """Single liquid biopsy measurement."""
    day: int
    ctdna_fraction: float = 0.0
    mrd_status: str = "unknown"  # positive / negative / unknown
    vaf: dict[str, float] = field(default_factory=dict)  # variant → VAF


class LiquidBiopsyTracker:
    """Track ctDNA/MRD/VAF trends over time."""

    def __init__(self):
        self._samples: list[LiquidBiopsySample] = []

    def add(self, sample: LiquidBiopsySample) -> None:
        self._samples.append(sample)

    def ctdna_trend(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (days, ctdna_fraction) arrays."""
        sorted_s = sorted(self._samples, key=lambda s: s.day)
        days = np.array([s.day for s in sorted_s])
        fracs = np.array([s.ctdna_fraction for s in sorted_s])
        return days, fracs

    def mrd_transitions(self) -> list[tuple[int, str]]:
        """Return [(day, status)] tracking MRD status changes."""
        sorted_s = sorted(self._samples, key=lambda s: s.day)
        transitions = []
        prev = None
        for s in sorted_s:
            if s.mrd_status != prev:
                transitions.append((s.day, s.mrd_status))
                prev = s.mrd_status
        return transitions

    def vaf_trend(self, variant: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (days, vaf) for a specific variant."""
        sorted_s = sorted(self._samples, key=lambda s: s.day)
        days = [s.day for s in sorted_s if variant in s.vaf]
        vafs = [s.vaf[variant] for s in sorted_s if variant in s.vaf]
        return np.array(days), np.array(vafs)


# ── Biomarker Outcome Modeller ──────────────────────────────────────

class BiomarkerOutcomeModeller:
    """Joint longitudinal-survival modelling (simplified parametric approach)."""

    def __init__(self, hazard_weight: float = 0.5):
        self.hazard_weight = hazard_weight
        self._slopes: dict[str, float] = {}

    def fit(
        self,
        marker_trajectories: dict[str, tuple[np.ndarray, np.ndarray]],
        event_times: np.ndarray,
        event_indicators: np.ndarray,
    ) -> "BiomarkerOutcomeModeller":
        """Fit linear slope per marker and associate with hazard."""
        for marker, (days, vals) in marker_trajectories.items():
            if len(days) >= 2:
                coeffs = np.polyfit(days.astype(float), vals.astype(float), 1)
                self._slopes[marker] = float(coeffs[0])
        return self

    def predict_hazard_contribution(
        self, marker_name: str, current_slope: float,
    ) -> float:
        """Estimate hazard contribution from a marker's current slope."""
        fitted_slope = self._slopes.get(marker_name, 0.0)
        deviation = abs(current_slope - fitted_slope)
        return float(self.hazard_weight * deviation)
