"""Sexual health assessment, treatment impact modelling, and intervention planning."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class SexualHealthScreening:
    """Patient-Reported Outcomes Measurement (PROMIS Sexual Function) result."""
    global_satisfaction: float = 0.0  # T-score
    interest: float = 0.0
    arousal: float = 0.0
    orgasm: float = 0.0
    pain_interference: float = 0.0
    vaginal_discomfort: Optional[float] = None
    erectile_function: Optional[float] = None


@dataclass
class FertilityRisk:
    """Treatment-related fertility risk assessment."""
    risk_category: str = "unknown"  # low / moderate / high / very_high / unknown
    estimated_azoospermia_pct: Optional[float] = None
    estimated_amenorrhea_pct: Optional[float] = None
    preservation_discussed: bool = False
    preservation_type: Optional[str] = None  # oocyte / embryo / sperm / ovarian_tissue


@dataclass
class SexualHealthIntervention:
    """Recommended intervention for sexual health concern."""
    concern: str
    intervention: str
    category: str = "counselling"  # counselling / pharmacological / device / referral
    evidence_level: str = "moderate"


# ── PROMIS Sexual Function Scorer ──────────────────────────────────

class PROMISSexualFunctionScorer:
    """Score PROMIS Sexual Function domains."""

    def score(
        self,
        responses: dict[str, list[int]],
    ) -> SexualHealthScreening:
        """Score PROMIS SF items by domain. Each item 1-5, converted to T-scores."""

        def t_score(raw_list: list[int]) -> float:
            if not raw_list:
                return 50.0
            mean = np.mean(raw_list)
            # Simplified T-score: 50 + 10*(raw_mean - 3)/1 
            return float(50 + 10 * (mean - 3))

        return SexualHealthScreening(
            global_satisfaction=t_score(responses.get("satisfaction", [])),
            interest=t_score(responses.get("interest", [])),
            arousal=t_score(responses.get("arousal", [])),
            orgasm=t_score(responses.get("orgasm", [])),
            pain_interference=t_score(responses.get("pain", [])),
            vaginal_discomfort=t_score(responses.get("vaginal", [])) if "vaginal" in responses else None,
            erectile_function=t_score(responses.get("erectile", [])) if "erectile" in responses else None,
        )


# ── Fertility Risk Assessor ───────────────────────────────────────

_GONADOTOXICITY_RISK: dict[str, str] = {
    "cyclophosphamide": "high",
    "busulfan": "very_high",
    "melphalan": "very_high",
    "chlorambucil": "high",
    "procarbazine": "very_high",
    "temozolomide": "moderate",
    "cisplatin": "moderate",
    "doxorubicin": "moderate",
    "paclitaxel": "low",
    "docetaxel": "low",
    "vincristine": "low",
    "methotrexate": "low",
    "fluorouracil": "low",
    "tamoxifen": "low",
    "pelvic_radiation": "very_high",
    "cranial_radiation": "moderate",
    "total_body_irradiation": "very_high",
}


class FertilityRiskAssessor:
    """Treatment-related gonadotoxicity risk stratification."""

    def __init__(self, risk_db: Optional[dict[str, str]] = None):
        self.risk_db = risk_db or _GONADOTOXICITY_RISK

    def assess(
        self,
        treatments: list[str],
        age: int = 35,
        sex: str = "female",
    ) -> FertilityRisk:
        risk_order = {"low": 1, "moderate": 2, "high": 3, "very_high": 4}
        max_risk = "low"
        for t in treatments:
            t_lower = t.lower().replace(" ", "_")
            risk = self.risk_db.get(t_lower, "unknown")
            if risk_order.get(risk, 0) > risk_order.get(max_risk, 0):
                max_risk = risk

        # Age adjustment for females
        if sex == "female" and age > 35:
            if max_risk == "moderate":
                max_risk = "high"
            elif max_risk == "low" and age > 40:
                max_risk = "moderate"

        return FertilityRisk(
            risk_category=max_risk,
            preservation_type="oocyte" if sex == "female" else "sperm",
        )


# ── Treatment Impact Modeller ─────────────────────────────────────

class TreatmentImpactModeller:
    """Model impact of specific treatments on sexual function domains."""

    _IMPACT_DB: dict[str, dict[str, float]] = {
        "tamoxifen": {"interest": -0.8, "vaginal_discomfort": -1.2, "arousal": -0.5},
        "aromatase_inhibitor": {"interest": -1.0, "vaginal_discomfort": -1.5, "arousal": -0.8},
        "gnrh_agonist": {"interest": -1.5, "arousal": -1.0, "orgasm": -0.5},
        "pelvic_radiation": {"vaginal_discomfort": -2.0, "arousal": -1.0, "pain_interference": -1.5},
        "radical_prostatectomy": {"erectile_function": -2.5, "orgasm": -1.0},
        "androgen_deprivation": {"interest": -2.0, "erectile_function": -2.0, "arousal": -1.5},
        "chemotherapy": {"interest": -0.5, "arousal": -0.5},
    }

    def predict_impact(
        self, treatments: list[str],
    ) -> dict[str, float]:
        """Return predicted T-score changes per domain."""
        cumulative: dict[str, float] = {}
        for t in treatments:
            t_key = t.lower().replace(" ", "_")
            impacts = self._IMPACT_DB.get(t_key, {})
            for domain, delta in impacts.items():
                cumulative[domain] = cumulative.get(domain, 0.0) + delta * 10  # scale to T-score
        return cumulative


# ── Intervention Recommender ───────────────────────────────────────

_INTERVENTIONS: list[dict[str, str]] = [
    {"concern": "vaginal_dryness", "intervention": "vaginal moisturiser (3x/wk)",
     "category": "device", "evidence": "high"},
    {"concern": "vaginal_dryness", "intervention": "low-dose vaginal estrogen",
     "category": "pharmacological", "evidence": "high"},
    {"concern": "erectile_dysfunction", "intervention": "PDE5 inhibitor",
     "category": "pharmacological", "evidence": "high"},
    {"concern": "erectile_dysfunction", "intervention": "vacuum erection device",
     "category": "device", "evidence": "moderate"},
    {"concern": "low_desire", "intervention": "psychosexual counselling",
     "category": "counselling", "evidence": "moderate"},
    {"concern": "body_image", "intervention": "body image CBT programme",
     "category": "counselling", "evidence": "moderate"},
    {"concern": "dyspareunia", "intervention": "pelvic floor physiotherapy",
     "category": "referral", "evidence": "high"},
    {"concern": "premature_menopause", "intervention": "HRT (if no contraindication)",
     "category": "pharmacological", "evidence": "high"},
]


class SexualHealthInterventionRecommender:
    """Evidence-based sexual health intervention recommendations."""

    def __init__(self, db: Optional[list[dict[str, str]]] = None):
        self.db = db or _INTERVENTIONS

    def recommend(self, concerns: list[str]) -> list[SexualHealthIntervention]:
        results = []
        for concern in concerns:
            c_lower = concern.lower().replace(" ", "_")
            for d in self.db:
                if d["concern"] == c_lower:
                    results.append(SexualHealthIntervention(
                        concern=d["concern"], intervention=d["intervention"],
                        category=d.get("category", ""), evidence_level=d.get("evidence", "")))
        return results


# ── Sexual Health Feature Vector ──────────────────────────────────

class SexualHealthFeatureVector:
    """Encode sexual health state into fixed-length vector."""

    VECTOR_DIM = 12

    def encode(
        self,
        screening: Optional[SexualHealthScreening] = None,
        fertility: Optional[FertilityRisk] = None,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if screening:
            vec[0] = screening.global_satisfaction / 80.0
            vec[1] = screening.interest / 80.0
            vec[2] = screening.arousal / 80.0
            vec[3] = screening.orgasm / 80.0
            vec[4] = screening.pain_interference / 80.0
        if fertility:
            risk_map = {"low": 0.25, "moderate": 0.5, "high": 0.75, "very_high": 1.0}
            vec[5] = risk_map.get(fertility.risk_category, 0.0)
        return vec
