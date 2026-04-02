"""Physical activity monitoring, exercise prescription, and cardiorespiratory modelling."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class ActivityLog:
    """Single activity session record."""
    day: int = 0
    activity_type: str = "walking"  # walking / cycling / swimming / resistance / yoga
    duration_min: float = 0.0
    intensity: str = "moderate"  # light / moderate / vigorous
    heart_rate_avg: Optional[float] = None
    steps: int = 0
    mets: float = 3.0


@dataclass
class FitnessAssessment:
    """Cardiorespiratory fitness assessment."""
    vo2max_ml_kg_min: float = 0.0
    six_min_walk_m: float = 0.0
    grip_strength_kg: float = 0.0
    sit_to_stand_30s: int = 0
    fitness_category: str = "moderate"  # poor / low / moderate / good / excellent


@dataclass
class ExercisePrescription:
    """ACSM-guideline-based exercise prescription."""
    aerobic_min_per_week: int = 150
    aerobic_intensity: str = "moderate"
    resistance_sessions_per_week: int = 2
    flexibility_min_per_week: int = 30
    precautions: list[str] = field(default_factory=list)
    contraindications: list[str] = field(default_factory=list)


# ── Activity Tracker ───────────────────────────────────────────────

class ActivityTracker:
    """Track and aggregate weekly physical activity."""

    MET_MAP = {
        ("walking", "light"): 2.5, ("walking", "moderate"): 3.5, ("walking", "vigorous"): 5.0,
        ("cycling", "light"): 4.0, ("cycling", "moderate"): 6.0, ("cycling", "vigorous"): 10.0,
        ("swimming", "moderate"): 6.0, ("swimming", "vigorous"): 10.0,
        ("resistance", "moderate"): 5.0, ("resistance", "vigorous"): 8.0,
        ("yoga", "light"): 2.5, ("yoga", "moderate"): 3.5,
    }

    def __init__(self):
        self._logs: list[ActivityLog] = []

    def add(self, log: ActivityLog) -> None:
        log.mets = self.MET_MAP.get((log.activity_type, log.intensity), 3.0)
        self._logs.append(log)

    def weekly_minutes(self, week_start_day: int, week_end_day: int) -> dict[str, float]:
        """Summarise minutes by intensity within a date range."""
        result = {"light": 0.0, "moderate": 0.0, "vigorous": 0.0}
        for log in self._logs:
            if week_start_day <= log.day <= week_end_day:
                result[log.intensity] = result.get(log.intensity, 0.0) + log.duration_min
        return result

    def weekly_met_minutes(self, week_start_day: int, week_end_day: int) -> float:
        """Total MET-minutes for the week."""
        total = 0.0
        for log in self._logs:
            if week_start_day <= log.day <= week_end_day:
                total += log.mets * log.duration_min
        return total

    def meets_guidelines(self, week_start_day: int, week_end_day: int) -> bool:
        """Check if WHO/ACSM 150 min/wk moderate-equivalent met."""
        mins = self.weekly_minutes(week_start_day, week_end_day)
        equivalent = mins["moderate"] + mins["vigorous"] * 2  # vigorous counts double
        return equivalent >= 150


# ── Fitness Assessor ───────────────────────────────────────────────

class FitnessAssessor:
    """Cardiorespiratory fitness testing and classification."""

    # VO2max normative percentiles by age decade (female)
    _NORMS_FEMALE = {30: (26, 32, 38, 44), 40: (24, 30, 36, 42),
                     50: (22, 28, 34, 40), 60: (20, 26, 32, 38),
                     70: (18, 24, 30, 36)}

    def assess(
        self,
        vo2max: float = 0.0,
        six_min_walk: float = 0.0,
        grip_strength: float = 0.0,
        sit_to_stand: int = 0,
        age: int = 60,
    ) -> FitnessAssessment:
        # Classify VO2max using age-decade norms
        decade = min(70, max(30, (age // 10) * 10))
        norms = self._NORMS_FEMALE.get(decade, (20, 26, 32, 38))
        if vo2max >= norms[3]:
            cat = "excellent"
        elif vo2max >= norms[2]:
            cat = "good"
        elif vo2max >= norms[1]:
            cat = "moderate"
        elif vo2max >= norms[0]:
            cat = "low"
        else:
            cat = "poor"

        return FitnessAssessment(
            vo2max_ml_kg_min=vo2max,
            six_min_walk_m=six_min_walk,
            grip_strength_kg=grip_strength,
            sit_to_stand_30s=sit_to_stand,
            fitness_category=cat,
        )

    @staticmethod
    def estimate_vo2max_from_6mwt(distance_m: float, age: int, weight_kg: float, sex: str = "female") -> float:
        """Estimate VO2max from 6-minute walk test (Cahalin formula)."""
        return 0.03 * distance_m + 3.98 - 0.06 * weight_kg - 0.12 * age + (5.0 if sex == "male" else 0.0)


# ── Exercise Prescriber ────────────────────────────────────────────

class ExercisePrescriber:
    """ACSM-guideline exercise prescription for cancer survivors."""

    def prescribe(
        self,
        fitness: FitnessAssessment,
        cancer_type: str = "breast",
        treatment_phase: str = "post",  # active / post
        comorbidities: Optional[list[str]] = None,
    ) -> ExercisePrescription:
        """Generate individualized exercise prescription."""
        comorbidities = comorbidities or []
        precautions: list[str] = []
        contraindications: list[str] = []

        # Base: ACSM 150 min moderate or 75 min vigorous + 2 resistance sessions
        aerobic_min = 150
        intensity = "moderate"
        resistance = 2
        flex = 30

        # Adjustments by fitness
        if fitness.fitness_category in ("poor", "low"):
            aerobic_min = 90
            intensity = "light"
            precautions.append("gradual progression over 4-6 weeks")

        # Comorbidity adjustments
        if "lymphedema" in comorbidities:
            precautions.append("compression garment during exercise")
            precautions.append("avoid heavy resistance in affected limb initially")
        if "cardiotoxicity" in comorbidities:
            precautions.append("cardiac monitoring during vigorous exercise")
            intensity = "light" if intensity == "vigorous" else intensity
        if "bone_metastases" in comorbidities:
            contraindications.append("high-impact activities")
            precautions.append("avoid loaded flexion/rotation of spine")
        if "neuropathy" in comorbidities:
            precautions.append("balance training emphasis; fall prevention")

        return ExercisePrescription(
            aerobic_min_per_week=aerobic_min,
            aerobic_intensity=intensity,
            resistance_sessions_per_week=resistance,
            flexibility_min_per_week=flex,
            precautions=precautions,
            contraindications=contraindications,
        )


# ── Deconditioning Risk Estimator ──────────────────────────────────

class DeconditioningEstimator:
    """Model progressive deconditioning risk during and after treatment."""

    def estimate_vo2_decline(
        self,
        baseline_vo2: float,
        treatment_weeks: int,
        activity_level: str = "sedentary",
    ) -> float:
        """Estimate VO2max post-treatment. Declines ~7% per week of bed rest."""
        weekly_decline = {"sedentary": 0.03, "light": 0.01, "moderate": 0.005, "active": 0.002}
        rate = weekly_decline.get(activity_level, 0.03)
        return float(baseline_vo2 * (1 - rate) ** treatment_weeks)


# ── Physical Activity Feature Vector ──────────────────────────────

class PhysicalActivityFeatureVector:
    """Encode activity state into fixed-length vector."""

    VECTOR_DIM = 16

    def encode(
        self,
        weekly_met_min: float = 0.0,
        weekly_moderate_min: float = 0.0,
        weekly_vigorous_min: float = 0.0,
        fitness: Optional[FitnessAssessment] = None,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        vec[0] = min(weekly_met_min / 1500.0, 1.0)
        vec[1] = min(weekly_moderate_min / 300.0, 1.0)
        vec[2] = min(weekly_vigorous_min / 150.0, 1.0)
        vec[3] = 1.0 if (weekly_moderate_min + weekly_vigorous_min * 2) >= 150 else 0.0
        if fitness:
            vec[4] = fitness.vo2max_ml_kg_min / 60.0
            vec[5] = fitness.six_min_walk_m / 800.0
            vec[6] = fitness.grip_strength_kg / 50.0
            cat_map = {"poor": 0.0, "low": 0.25, "moderate": 0.5, "good": 0.75, "excellent": 1.0}
            vec[7] = cat_map.get(fitness.fitness_category, 0.5)
        return vec
