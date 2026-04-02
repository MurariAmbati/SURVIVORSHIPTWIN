"""Social determinants of health quantification and disparity tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class SDoHAssessment:
    """Comprehensive social determinants assessment."""
    patient_id: str = ""
    economic_stability: dict[str, Any] = field(default_factory=dict)
    education_access: dict[str, Any] = field(default_factory=dict)
    healthcare_access: dict[str, Any] = field(default_factory=dict)
    neighborhood: dict[str, Any] = field(default_factory=dict)
    social_community: dict[str, Any] = field(default_factory=dict)
    composite_score: float = 0.0
    risk_level: str = "low"  # low / moderate / high


@dataclass
class NeighborhoodIndex:
    """Area-level deprivation and resource index."""
    adi_percentile: float = 50.0  # Area Deprivation Index
    food_desert: bool = False
    healthcare_shortage: bool = False
    transportation_score: float = 0.0  # 0-10
    green_space_score: float = 0.0  # 0-10
    air_quality_index: float = 50.0  # AQI


@dataclass
class InsuranceProfile:
    """Insurance and financial toxicity assessment."""
    insurance_type: str = "commercial"  # commercial / medicare / medicaid / uninsured / VA
    underinsured: bool = False
    cost_related_nonadherence: bool = False
    financial_toxicity_score: float = 0.0  # COST score 0-44


# ── AHC-HRSN Screener ─────────────────────────────────────────────

class AHCHRSNScreener:
    """Accountable Health Communities Health-Related Social Needs Screening Tool."""

    DOMAINS = {
        "housing_instability": ["unsteady_housing", "trouble_paying_rent",
                                "moved_2plus_times"],
        "food_insecurity": ["worried_food_running_out", "food_didnt_last"],
        "transportation": ["lack_reliable_transportation"],
        "utility_needs": ["trouble_paying_utility"],
        "interpersonal_safety": ["physical_hurt_by_partner",
                                  "threatened_by_partner"],
    }

    def screen(self, responses: dict[str, bool]) -> dict[str, bool]:
        """Return {domain: need_identified} from yes/no responses."""
        domain_flags = {}
        for domain, items in self.DOMAINS.items():
            domain_flags[domain] = any(responses.get(item, False) for item in items)
        return domain_flags

    def need_count(self, responses: dict[str, bool]) -> int:
        flags = self.screen(responses)
        return sum(flags.values())


# ── Financial Toxicity Scorer ──────────────────────────────────────

class FinancialToxicityScorer:
    """COST (COmprehensive Score for financial Toxicity) measure."""

    def score(self, responses: list[int]) -> InsuranceProfile:
        """Score 12-item COST (each 0-4, reversed so lower = worse)."""
        if len(responses) < 12:
            responses = responses + [4] * (12 - len(responses))
        responses = [max(0, min(r, 4)) for r in responses[:12]]
        total = sum(responses)  # max 44, lower = more financial toxicity

        profile = InsuranceProfile(financial_toxicity_score=float(total))
        if total < 22:
            profile.underinsured = True
            profile.cost_related_nonadherence = True
        return profile


# ── Social Isolation Scale ─────────────────────────────────────────

class SocialIsolationScale:
    """Lubben Social Network Scale (LSNS-6) for social isolation screening."""

    THRESHOLD = 12  # score <12 indicates social isolation

    def score(self, responses: list[int]) -> tuple[int, bool]:
        """Score 6-item LSNS (each 0-5). Returns (total, is_isolated)."""
        if len(responses) < 6:
            responses = responses + [0] * (6 - len(responses))
        responses = [max(0, min(r, 5)) for r in responses[:6]]
        total = sum(responses)
        return total, total < self.THRESHOLD


# ── SDoH Risk Calculator ──────────────────────────────────────────

class SDoHRiskCalculator:
    """Composite SDoH risk scoring for the digital twin."""

    def __init__(self, weights: Optional[dict[str, float]] = None):
        self.weights = weights or {
            "economic": 0.25, "education": 0.15, "healthcare": 0.20,
            "neighborhood": 0.20, "social": 0.20,
        }

    def compute(
        self,
        ahc_needs: int = 0,
        financial_toxicity: float = 44.0,
        social_isolation_score: int = 30,
        adi_percentile: float = 50.0,
        has_insurance: bool = True,
    ) -> SDoHAssessment:
        # Normalize each component to 0-1 (1 = highest risk)
        econ_risk = 1.0 - financial_toxicity / 44.0
        education_risk = 0.3  # default moderate
        healthcare_risk = 0.0 if has_insurance else 0.8
        healthcare_risk += (ahc_needs / 5) * 0.5
        neighborhood_risk = adi_percentile / 100.0
        social_risk = 1.0 - social_isolation_score / 30.0

        composite = (
            self.weights["economic"] * econ_risk +
            self.weights["education"] * education_risk +
            self.weights["healthcare"] * min(healthcare_risk, 1.0) +
            self.weights["neighborhood"] * neighborhood_risk +
            self.weights["social"] * max(social_risk, 0.0)
        )

        if composite > 0.6:
            risk = "high"
        elif composite > 0.3:
            risk = "moderate"
        else:
            risk = "low"

        return SDoHAssessment(
            composite_score=float(composite), risk_level=risk,
        )


# ── SDoH Feature Vector ───────────────────────────────────────────

class SDoHFeatureVector:
    """Encode social determinants into fixed-length vector."""

    VECTOR_DIM = 16

    def encode(
        self,
        assessment: Optional[SDoHAssessment] = None,
        neighborhood: Optional[NeighborhoodIndex] = None,
        insurance: Optional[InsuranceProfile] = None,
        isolation_score: int = 30,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if assessment:
            vec[0] = assessment.composite_score
            vec[1] = {"low": 0, "moderate": 0.5, "high": 1.0}.get(assessment.risk_level, 0.5)
        if neighborhood:
            vec[2] = neighborhood.adi_percentile / 100.0
            vec[3] = float(neighborhood.food_desert)
            vec[4] = float(neighborhood.healthcare_shortage)
            vec[5] = neighborhood.transportation_score / 10.0
            vec[6] = neighborhood.air_quality_index / 500.0
        if insurance:
            vec[7] = insurance.financial_toxicity_score / 44.0
            vec[8] = float(insurance.underinsured)
            ins_map = {"commercial": 0.0, "medicare": 0.2, "medicaid": 0.4,
                       "VA": 0.3, "uninsured": 1.0}
            vec[9] = ins_map.get(insurance.insurance_type, 0.5)
        vec[10] = 1.0 - isolation_score / 30.0
        return vec
