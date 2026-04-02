"""Cultural adaptation: belief systems, traditional medicine, communication styles."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class CulturalProfile:
    """Patient cultural context profile."""
    patient_id: str = ""
    ethnic_background: str = ""
    primary_language: str = "english"
    health_beliefs: list[str] = field(default_factory=list)
    communication_preference: str = "direct"  # direct / indirect / family_mediated
    decision_making: str = "autonomous"  # autonomous / family / community / elder
    dietary_practices: list[str] = field(default_factory=list)
    spiritual_practices: list[str] = field(default_factory=list)
    traditional_medicine: list[str] = field(default_factory=list)


@dataclass
class AdaptationRecommendation:
    """Culturally adapted care recommendation."""
    domain: str  # communication / nutrition / spiritual / decision_making / traditional
    recommendation: str
    rationale: str = ""
    evidence_base: str = "expert_consensus"


# ── Cultural Context Assessor ─────────────────────────────────────

class CulturalContextAssessor:
    """Assess and document cultural factors relevant to survivorship care."""

    _HEALTH_BELIEF_MODELS: dict[str, list[str]] = {
        "biomedical": ["evidence_based", "clinical_trials", "pharmaceuticals"],
        "traditional_chinese": ["qi_balance", "acupuncture", "herbal_medicine", "tai_chi"],
        "ayurvedic": ["dosha_balance", "herbal_remedies", "yoga", "meditation"],
        "naturopathic": ["natural_healing", "herbal_supplements", "mind_body"],
        "faith_healing": ["prayer", "spiritual_healing", "divine_will"],
        "indigenous": ["holistic_wellness", "traditional_ceremonies", "elder_guidance"],
    }

    def assess(
        self,
        ethnic_background: str,
        language: str = "english",
        health_beliefs: Optional[list[str]] = None,
        communication_pref: str = "direct",
        decision_making: str = "autonomous",
    ) -> CulturalProfile:
        return CulturalProfile(
            ethnic_background=ethnic_background,
            primary_language=language,
            health_beliefs=health_beliefs or [],
            communication_preference=communication_pref,
            decision_making=decision_making,
        )

    def identify_belief_model(self, beliefs: list[str]) -> str:
        """Identify dominant health belief model from stated beliefs."""
        best_match = "biomedical"
        best_score = 0
        for model, keywords in self._HEALTH_BELIEF_MODELS.items():
            score = sum(1 for b in beliefs if b.lower() in keywords)
            if score > best_score:
                best_score = score
                best_match = model
        return best_match


# ── Communication Adapter ─────────────────────────────────────────

class CommunicationAdapter:
    """Adapt clinical communications to cultural communication styles."""

    _STYLE_GUIDELINES: dict[str, dict[str, str]] = {
        "direct": {
            "greeting": "Use patient's preferred name directly",
            "bad_news": "State clearly with empathy — SPIKES protocol",
            "questions": "Encourage direct questions",
            "documentation": "Standard clinical language",
        },
        "indirect": {
            "greeting": "Begin with social pleasantries before clinical discussion",
            "bad_news": "Use graduated disclosure — warn, then prognostic awareness",
            "questions": "Offer written questions; use teach-back method",
            "documentation": "Include family discussion notes",
        },
        "family_mediated": {
            "greeting": "Acknowledge family members first",
            "bad_news": "Discuss with family designee first per patient wishes",
            "questions": "Direct questions through family spokesperson",
            "documentation": "Document family meeting attendees and decisions",
        },
    }

    def get_guidelines(self, style: str) -> dict[str, str]:
        return self._STYLE_GUIDELINES.get(style, self._STYLE_GUIDELINES["direct"])

    def adapt_message(self, message: str, profile: CulturalProfile) -> dict[str, Any]:
        """Return adapted message with cultural guidance."""
        guidelines = self.get_guidelines(profile.communication_preference)
        return {
            "original_message": message,
            "communication_style": profile.communication_preference,
            "guidelines": guidelines,
            "language": profile.primary_language,
            "decision_maker": profile.decision_making,
        }


# ── Traditional Medicine Integrator ───────────────────────────────

class TraditionalMedicineIntegrator:
    """Assess safety and potential interactions of traditional medicine practices."""

    _INTERACTION_DB: dict[str, dict[str, str]] = {
        "st_johns_wort": {"concern": "CYP3A4 induction — reduces efficacy of tamoxifen, imatinib",
                          "severity": "major", "recommendation": "avoid during cancer treatment"},
        "ginseng": {"concern": "estrogenic activity — potential issue with ER+ breast cancer",
                    "severity": "moderate", "recommendation": "discuss with oncologist"},
        "turmeric": {"concern": "antiplatelet effect — surgical bleeding risk",
                     "severity": "moderate", "recommendation": "hold 2 weeks before surgery"},
        "green_tea_extract": {"concern": "high-dose may reduce bortezomib efficacy",
                              "severity": "moderate", "recommendation": "avoid with proteasome inhibitors"},
        "acupuncture": {"concern": "generally safe; avoid in neutropenic patients",
                        "severity": "low", "recommendation": "OK with precautions"},
        "tai_chi": {"concern": "no known interactions; beneficial for balance and fatigue",
                    "severity": "none", "recommendation": "encouraged"},
        "yoga": {"concern": "modify poses for surgical patients; avoid inversions post-surgery",
                 "severity": "low", "recommendation": "with modifications"},
        "meditation": {"concern": "no known interactions; beneficial for distress",
                       "severity": "none", "recommendation": "encouraged"},
    }

    def screen(self, practices: list[str]) -> list[dict[str, str]]:
        """Screen traditional practices for safety concerns."""
        results = []
        for practice in practices:
            p_key = practice.lower().replace(" ", "_").replace("'", "")
            info = self._INTERACTION_DB.get(p_key)
            if info:
                results.append({"practice": practice, **info})
            else:
                results.append({"practice": practice, "concern": "no data available",
                                "severity": "unknown", "recommendation": "discuss with oncologist"})
        return results


# ── Dietary Restriction Mapper ────────────────────────────────────

class DietaryRestrictionMapper:
    """Map cultural dietary practices to nutritional planning."""

    _RESTRICTIONS: dict[str, dict[str, Any]] = {
        "halal": {"avoid": ["pork", "alcohol", "non-halal_meat"],
                  "alternatives": ["halal_certified_supplements"],
                  "fasting": "Ramadan (consider treatment scheduling)"},
        "kosher": {"avoid": ["pork", "shellfish", "meat_with_dairy"],
                   "alternatives": ["kosher_certified_supplements"],
                   "fasting": "Yom Kippur, other fast days"},
        "vegetarian": {"avoid": ["meat", "fish", "gelatin_capsules"],
                       "alternatives": ["plant_protein", "veggie_capsules"],
                       "considerations": "B12, iron, omega-3 monitoring"},
        "vegan": {"avoid": ["all_animal_products", "gelatin", "lactose"],
                  "alternatives": ["plant_protein", "B12_supplement", "algae_omega3"],
                  "considerations": "B12, iron, calcium, vitamin D monitoring"},
        "hindu_vegetarian": {"avoid": ["meat", "eggs"],
                             "alternatives": ["dairy_protein", "legumes"],
                             "fasting": "various fasting days per tradition"},
    }

    def get_restrictions(self, practice: str) -> dict[str, Any]:
        return self._RESTRICTIONS.get(practice.lower(), {})

    def adapt_nutrition_plan(
        self, practices: list[str],
    ) -> dict[str, Any]:
        """Return combined dietary guidance for multiple practices."""
        avoid = set()
        alternatives = set()
        considerations = []
        for p in practices:
            info = self.get_restrictions(p)
            avoid.update(info.get("avoid", []))
            alternatives.update(info.get("alternatives", []))
            if "considerations" in info:
                considerations.append(f"{p}: {info['considerations']}")
            if "fasting" in info:
                considerations.append(f"{p} fasting: {info['fasting']}")
        return {
            "avoid": sorted(avoid),
            "alternatives": sorted(alternatives),
            "considerations": considerations,
        }


# ── Cultural Adaptation Feature Vector ────────────────────────────

class CulturalAdaptationFeatureVector:
    """Encode cultural context for the digital twin."""

    VECTOR_DIM = 8

    def encode(self, profile: Optional[CulturalProfile] = None) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if profile:
            comm_map = {"direct": 0, "indirect": 0.5, "family_mediated": 1.0}
            vec[0] = comm_map.get(profile.communication_preference, 0.0)
            dec_map = {"autonomous": 0, "family": 0.33, "community": 0.66, "elder": 1.0}
            vec[1] = dec_map.get(profile.decision_making, 0.0)
            vec[2] = 0.0 if profile.primary_language == "english" else 1.0
            vec[3] = min(len(profile.traditional_medicine) / 5.0, 1.0)
            vec[4] = min(len(profile.dietary_practices) / 3.0, 1.0)
        return vec
