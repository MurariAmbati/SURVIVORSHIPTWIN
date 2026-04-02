"""Nutritional assessment, dietary tracking, and intervention planning."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class NutrientIntake:
    """Daily nutrient intake record."""
    day: int = 0
    calories_kcal: float = 0.0
    protein_g: float = 0.0
    carbohydrate_g: float = 0.0
    fat_g: float = 0.0
    fiber_g: float = 0.0
    fluid_ml: float = 0.0
    micronutrients: dict[str, float] = field(default_factory=dict)


@dataclass
class MalnutritionScreening:
    """PG-SGA Short Form result."""
    score: int = 0
    category: str = "well_nourished"  # well_nourished / moderate / severe
    triage_category: str = "A"  # A / B / C
    weight_change_pct: float = 0.0


@dataclass
class DietaryPlan:
    """Individualized nutritional plan."""
    calorie_target: float = 0.0
    protein_target_g: float = 0.0
    fluid_target_ml: float = 0.0
    supplements: list[str] = field(default_factory=list)
    restrictions: list[str] = field(default_factory=list)
    notes: str = ""


# ── PG-SGA Scorer ──────────────────────────────────────────────────

class PGSGAScorer:
    """Patient-Generated Subjective Global Assessment (PG-SGA) Short Form."""

    def score(
        self,
        weight_loss_pct: float,
        food_intake_change: int = 0,  # 0=unchanged, 1=some, 2=little, 3=none
        symptoms_count: int = 0,
        activities: int = 0,  # 0=normal, 1=less than normal, 2=bed >50%, 3=bed-bound
    ) -> MalnutritionScreening:
        s = 0
        # Weight loss component
        if weight_loss_pct > 10:
            s += 4
        elif weight_loss_pct > 5:
            s += 3
        elif weight_loss_pct > 3:
            s += 2
        elif weight_loss_pct > 1:
            s += 1

        s += food_intake_change
        s += min(symptoms_count, 5)
        s += activities

        if s >= 9:
            cat, triage = "severe", "C"
        elif s >= 4:
            cat, triage = "moderate", "B"
        else:
            cat, triage = "well_nourished", "A"

        return MalnutritionScreening(s, cat, triage, weight_loss_pct)


# ── Calorie/Protein Calculator ─────────────────────────────────────

class CalorieProteinCalculator:
    """ESPEN-guideline-based calorie and protein targets for cancer survivors."""

    def compute(
        self,
        weight_kg: float,
        height_cm: float = 170.0,
        age: int = 60,
        sex: str = "female",
        activity: str = "moderate",  # sedentary / moderate / active
        malnutrition: str = "well_nourished",
    ) -> DietaryPlan:
        # Harris-Benedict BMR
        if sex == "male":
            bmr = 88.362 + 13.397 * weight_kg + 4.799 * height_cm - 5.677 * age
        else:
            bmr = 447.593 + 9.247 * weight_kg + 3.098 * height_cm - 4.330 * age

        activity_factor = {"sedentary": 1.2, "moderate": 1.5, "active": 1.7}.get(activity, 1.5)
        calories = bmr * activity_factor

        # ESPEN: 25-30 kcal/kg/day; protein 1.0-1.5 g/kg/day
        protein = weight_kg * 1.2
        if malnutrition != "well_nourished":
            calories = max(calories, weight_kg * 30)
            protein = weight_kg * 1.5

        supplements = []
        if malnutrition != "well_nourished":
            supplements.append("oral nutritional supplement (400 kcal/day)")
        supplements.append("vitamin D 1000 IU daily")

        return DietaryPlan(
            calorie_target=round(calories),
            protein_target_g=round(protein, 1),
            fluid_target_ml=round(weight_kg * 30),
            supplements=supplements,
        )


# ── Diet Quality Index ─────────────────────────────────────────────

class DietQualityIndex:
    """Healthy Eating Index (HEI)-like scoring for cancer survivorship."""

    COMPONENTS = [
        ("fruit_servings", 2.0, 10.0),
        ("vegetable_servings", 3.0, 10.0),
        ("whole_grain_servings", 3.0, 10.0),
        ("lean_protein_servings", 2.0, 10.0),
        ("dairy_servings", 2.0, 10.0),
        ("fiber_g", 25.0, 10.0),
    ]
    PENALTY_COMPONENTS = [
        ("added_sugar_g", 25.0, -10.0),
        ("saturated_fat_g", 20.0, -10.0),
        ("sodium_mg", 2300.0, -10.0),
        ("alcohol_servings", 1.0, -10.0),
    ]

    def score(self, intakes: dict[str, float]) -> tuple[float, dict[str, float]]:
        """Return (total_score, component_scores) with max 100."""
        scores = {}
        total = 0.0
        for comp, target, max_pts in self.COMPONENTS:
            val = intakes.get(comp, 0.0)
            pts = min(val / max(target, 0.01), 1.0) * max_pts
            scores[comp] = pts
            total += pts
        for comp, limit, penalty_max in self.PENALTY_COMPONENTS:
            val = intakes.get(comp, 0.0)
            if val > limit:
                excess = min((val - limit) / max(limit, 1), 1.0)
                penalty = excess * abs(penalty_max)
                scores[comp] = -penalty
                total -= penalty
            else:
                scores[comp] = 0.0
        total = max(0.0, min(total, 100.0))
        return float(total), scores


# ── Micronutrient Deficiency Screener ──────────────────────────────

_REFERENCE_RANGES: dict[str, tuple[float, float, str]] = {
    "vitamin_D_ng_ml": (30.0, 100.0, "25-OH vitamin D"),
    "iron_ug_dl": (60.0, 170.0, "serum iron"),
    "ferritin_ng_ml": (12.0, 300.0, "ferritin"),
    "B12_pg_ml": (200.0, 900.0, "vitamin B12"),
    "folate_ng_ml": (3.0, 20.0, "folate"),
    "zinc_ug_dl": (66.0, 110.0, "zinc"),
    "magnesium_mg_dl": (1.7, 2.2, "magnesium"),
    "calcium_mg_dl": (8.5, 10.5, "calcium"),
    "albumin_g_dl": (3.5, 5.0, "albumin"),
}


class MicronutrientScreener:
    """Lab-based micronutrient deficiency screening."""

    def __init__(self, ranges: Optional[dict[str, tuple[float, float, str]]] = None):
        self.ranges = ranges or _REFERENCE_RANGES

    def screen(self, labs: dict[str, float]) -> list[dict[str, str]]:
        deficiencies = []
        for key, (lo, hi, display) in self.ranges.items():
            if key in labs:
                val = labs[key]
                if val < lo:
                    deficiencies.append({"nutrient": display, "value": str(val),
                                         "status": "deficient", "reference": f"{lo}-{hi}"})
                elif val > hi:
                    deficiencies.append({"nutrient": display, "value": str(val),
                                         "status": "elevated", "reference": f"{lo}-{hi}"})
        return deficiencies


# ── Nutrition Feature Vector ───────────────────────────────────────

class NutritionFeatureVector:
    """Encode nutritional state into fixed-length vector for the twin."""

    VECTOR_DIM = 16

    def encode(
        self,
        intake: Optional[NutrientIntake] = None,
        screening: Optional[MalnutritionScreening] = None,
        diet_score: float = 0.0,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if intake:
            vec[0] = intake.calories_kcal / 3000.0
            vec[1] = intake.protein_g / 150.0
            vec[2] = intake.fiber_g / 40.0
            vec[3] = intake.fluid_ml / 3000.0
        if screening:
            vec[4] = screening.score / 20.0
            vec[5] = {"well_nourished": 0, "moderate": 1, "severe": 2}.get(screening.category, 0) / 2.0
        vec[6] = diet_score / 100.0
        return vec
