"""Pediatric/AYA survivorship: growth modelling, neurodevelopmental tracking, transition."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class GrowthMeasurement:
    """Single growth measurement."""
    age_months: int
    height_cm: float
    weight_kg: float
    bmi: Optional[float] = None
    height_z: Optional[float] = None
    weight_z: Optional[float] = None


@dataclass
class NeurodevelopmentalResult:
    """Neurodevelopmental screening result."""
    domain: str  # cognitive / executive / processing_speed / memory / attention
    score: float = 0.0
    percentile: float = 50.0
    impaired: bool = False


@dataclass
class TransitionReadiness:
    """Transition readiness assessment."""
    total_score: float = 0.0
    domains: dict[str, float] = field(default_factory=dict)
    category: str = "not_ready"  # not_ready / developing / ready


# ── Growth Velocity Tracker ────────────────────────────────────────

class GrowthTracker:
    """Longitudinal growth tracking with z-score computation."""

    # Simplified CDC-like reference medians (female, age in months → height cm)
    _HEIGHT_REFS = {
        24: (86.5, 3.5), 36: (95.0, 4.0), 48: (102.0, 4.5),
        60: (108.5, 5.0), 72: (115.0, 5.5), 84: (121.5, 5.5),
        96: (127.5, 6.0), 108: (133.0, 6.5), 120: (138.5, 7.0),
        132: (145.0, 7.5), 144: (152.0, 7.5), 156: (157.5, 7.0),
        168: (160.5, 6.5), 180: (162.0, 6.5), 192: (163.0, 6.5),
    }

    def __init__(self):
        self._measurements: list[GrowthMeasurement] = []

    def add(self, m: GrowthMeasurement) -> GrowthMeasurement:
        m.bmi = m.weight_kg / max((m.height_cm / 100) ** 2, 0.01)
        m.height_z = self._compute_z(m.age_months, m.height_cm)
        self._measurements.append(m)
        return m

    def _compute_z(self, age_months: int, height_cm: float) -> float:
        nearest = min(self._HEIGHT_REFS.keys(), key=lambda a: abs(a - age_months))
        median, sd = self._HEIGHT_REFS[nearest]
        return float((height_cm - median) / max(sd, 0.1))

    def growth_velocity(self) -> float:
        """cm/year between last two measurements."""
        if len(self._measurements) < 2:
            return 0.0
        m1, m2 = self._measurements[-2], self._measurements[-1]
        months = max(m2.age_months - m1.age_months, 1)
        return float((m2.height_cm - m1.height_cm) / months * 12)

    def is_growth_failure(self) -> bool:
        """Height z-score < -2 or velocity < 4 cm/yr."""
        if self._measurements:
            latest_z = self._measurements[-1].height_z or 0
            if latest_z < -2:
                return True
        return self.growth_velocity() < 4


# ── Late Effects Screener ──────────────────────────────────────────

_COG_LATE_EFFECTS: dict[str, list[str]] = {
    "anthracycline": ["cardiomyopathy", "heart_failure"],
    "cranial_radiation": ["neurocognitive_deficit", "growth_hormone_deficiency",
                          "hypothyroidism", "obesity"],
    "alkylating_agents": ["infertility", "secondary_malignancy"],
    "platinum": ["hearing_loss", "nephrotoxicity"],
    "corticosteroids": ["osteoporosis", "osteonecrosis", "obesity"],
    "total_body_irradiation": ["growth_failure", "infertility", "cataracts",
                               "hypothyroidism"],
    "pelvic_radiation": ["infertility", "bowel_dysfunction"],
}


class LateEffectsScreener:
    """COG Long-Term Follow-Up Guidelines risk-based screening."""

    def __init__(self, effects_db: Optional[dict[str, list[str]]] = None):
        self.effects_db = effects_db or _COG_LATE_EFFECTS

    def screen(self, treatment_exposures: list[str]) -> dict[str, list[str]]:
        """Return {late_effect: [contributing_treatments]}."""
        risk_map: dict[str, list[str]] = {}
        for treatment in treatment_exposures:
            t_key = treatment.lower().replace(" ", "_")
            effects = self.effects_db.get(t_key, [])
            for effect in effects:
                risk_map.setdefault(effect, []).append(treatment)
        return risk_map

    def recommended_screening(self, treatment_exposures: list[str]) -> list[dict[str, str]]:
        """Return screening recommendations."""
        risks = self.screen(treatment_exposures)
        recommendations = []
        screening_map = {
            "cardiomyopathy": "echocardiogram every 2-5 years",
            "neurocognitive_deficit": "neuropsychological evaluation",
            "growth_hormone_deficiency": "GH stimulation test if growth failure",
            "hypothyroidism": "annual TSH",
            "infertility": "reproductive endocrinology referral",
            "hearing_loss": "annual audiometry",
            "nephrotoxicity": "annual BUN/creatinine",
            "osteoporosis": "DEXA every 2 years",
            "secondary_malignancy": "annual skin exam; age-appropriate cancer screening",
            "cataracts": "annual ophthalmologic exam",
        }
        for effect in sorted(risks.keys()):
            rec = screening_map.get(effect, f"monitor for {effect}")
            recommendations.append({"late_effect": effect, "screening": rec,
                                     "due_to": ", ".join(risks[effect])})
        return recommendations


# ── Neurodevelopmental Tracker ─────────────────────────────────────

class NeurodevelopmentalTracker:
    """Track neurocognitive domains over time."""

    DOMAINS = ["cognitive", "executive", "processing_speed", "memory", "attention"]

    def __init__(self):
        self._results: list[NeurodevelopmentalResult] = []

    def add(self, result: NeurodevelopmentalResult) -> None:
        self._results.append(result)

    def latest_by_domain(self) -> dict[str, NeurodevelopmentalResult]:
        domain_map: dict[str, NeurodevelopmentalResult] = {}
        for r in reversed(self._results):
            if r.domain not in domain_map:
                domain_map[r.domain] = r
        return domain_map

    def impaired_domains(self) -> list[str]:
        latest = self.latest_by_domain()
        return [d for d, r in latest.items() if r.impaired or r.percentile < 10]


# ── Transition Readiness Tool ──────────────────────────────────────

class TransitionReadinessAssessor:
    """TRAQ (Transition Readiness Assessment Questionnaire) scoring."""

    DOMAINS = {
        "managing_medications": list(range(4)),
        "appointment_keeping": list(range(4, 8)),
        "tracking_health": list(range(8, 12)),
        "talking_with_providers": list(range(12, 16)),
        "managing_activities": list(range(16, 20)),
    }

    def assess(self, responses: list[int]) -> TransitionReadiness:
        """Score TRAQ items (each 1-5). Returns TransitionReadiness."""
        if len(responses) < 20:
            responses = responses + [1] * (20 - len(responses))
        responses = [max(1, min(r, 5)) for r in responses[:20]]

        domains = {}
        for name, indices in self.DOMAINS.items():
            domain_vals = [responses[i] for i in indices if i < len(responses)]
            domains[name] = float(np.mean(domain_vals)) if domain_vals else 1.0

        total = float(np.mean(responses))
        if total >= 4.0:
            cat = "ready"
        elif total >= 3.0:
            cat = "developing"
        else:
            cat = "not_ready"

        return TransitionReadiness(total, domains, cat)


# ── Pediatric Feature Vector ──────────────────────────────────────

class PediatricFeatureVector:
    """Encode pediatric survivorship state into fixed-length vector."""

    VECTOR_DIM = 24

    def encode(
        self,
        growth: Optional[GrowthMeasurement] = None,
        neurodevelopmental: Optional[dict[str, NeurodevelopmentalResult]] = None,
        transition: Optional[TransitionReadiness] = None,
        late_effects_count: int = 0,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if growth:
            vec[0] = (growth.height_z or 0.0) / 4.0
            vec[1] = (growth.bmi or 20.0) / 40.0
        if neurodevelopmental:
            for i, domain in enumerate(NeurodevelopmentalTracker.DOMAINS):
                if domain in neurodevelopmental and i + 2 < self.VECTOR_DIM:
                    vec[i + 2] = neurodevelopmental[domain].percentile / 100.0
        if transition:
            vec[7] = transition.total_score / 5.0
        vec[8] = min(late_effects_count / 10.0, 1.0)
        return vec
