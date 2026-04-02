"""Palliative needs assessment, symptom palliation, and advance care planning."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class PalliativeNeedScreening:
    """Palliative care need screening result."""
    tool: str = "SPICT"  # SPICT / PPI / PaP
    score: float = 0.0
    triggers_present: list[str] = field(default_factory=list)
    recommend_referral: bool = False


@dataclass
class AdvanceDirective:
    """Advance care planning documentation."""
    patient_id: str = ""
    has_advance_directive: bool = False
    code_status: str = "full"  # full / DNR / DNI / comfort
    healthcare_proxy: Optional[str] = None
    goals_of_care: str = ""
    last_reviewed: Optional[str] = None


@dataclass
class PrognosticEstimate:
    """Clinician/model survival estimate."""
    estimated_months: float = 0.0
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    performance_status: int = 0  # ECOG 0-4
    ppi_score: Optional[float] = None


# ── SPICT Screener ─────────────────────────────────────────────────

class SPICTScreener:
    """Supportive and Palliative Care Indicators Tool."""

    GENERAL_INDICATORS = [
        "unplanned_hospitalisation",
        "performance_status_declining",
        "weight_loss_significant",
        "persistent_symptoms",
        "patient_requests_palliative",
        "care_home_resident",
    ]
    CANCER_INDICATORS = [
        "functional_decline_despite_treatment",
        "too_frail_for_treatment",
        "progressive_metastatic_disease",
    ]

    def screen(
        self,
        general_indicators: list[str],
        disease_indicators: Optional[list[str]] = None,
    ) -> PalliativeNeedScreening:
        """Screen for palliative care needs."""
        valid_general = [i for i in general_indicators if i in self.GENERAL_INDICATORS]
        valid_disease = [i for i in (disease_indicators or []) if i in self.CANCER_INDICATORS]
        all_triggers = valid_general + valid_disease

        # Referral if ≥2 general OR ≥1 disease-specific indicator
        refer = len(valid_general) >= 2 or len(valid_disease) >= 1

        return PalliativeNeedScreening(
            tool="SPICT",
            score=float(len(all_triggers)),
            triggers_present=all_triggers,
            recommend_referral=refer,
        )


# ── Palliative Performance Scale ───────────────────────────────────

class PalliativePerformanceScale:
    """PPS v2: ambulation, activity, self-care, intake, consciousness."""

    def score(
        self,
        ambulation: int = 100,  # 0-100 in 10s
        activity: str = "normal",
        self_care: str = "full",
        intake: str = "normal",
        consciousness: str = "full",
    ) -> int:
        """Return PPS score (0-100)."""
        # Use ambulation as primary, adjust for other factors
        base = max(0, min(ambulation, 100))
        deductions = 0
        if self_care in ("occasional_assistance", "considerable_assistance"):
            deductions += 10
        elif self_care == "total_care":
            deductions += 20
        if intake in ("reduced", "sips"):
            deductions += 10
        elif intake == "mouth_care_only":
            deductions += 20
        if consciousness in ("confused", "drowsy"):
            deductions += 10
        elif consciousness == "coma":
            deductions += 30
        return max(0, base - deductions)


# ── Palliative Prognostic Index ────────────────────────────────────

class PalliativePrognosticIndex:
    """PPI survival estimation (Morita et al.)."""

    def compute(
        self,
        pps: int = 100,
        oral_intake: str = "normal",  # normal / reduced / sips
        edema: bool = False,
        dyspnea_at_rest: bool = False,
        delirium: bool = False,
    ) -> PrognosticEstimate:
        ppi = 0.0
        # PPS component
        if pps <= 10:
            ppi += 4.0
        elif pps <= 20:
            ppi += 2.5
        elif pps <= 50:
            ppi += 4.0  # per PPI scoring

        # Oral intake
        if oral_intake == "sips":
            ppi += 2.5
        elif oral_intake == "reduced":
            ppi += 1.0

        if edema:
            ppi += 1.0
        if dyspnea_at_rest:
            ppi += 3.5
        if delirium:
            ppi += 4.0

        # Survival estimate from PPI
        if ppi > 6:
            est_months = 1.0
            ci = (0.5, 2.0)
        elif ppi > 4:
            est_months = 3.0
            ci = (1.0, 6.0)
        else:
            est_months = 6.0
            ci = (3.0, 12.0)

        return PrognosticEstimate(
            estimated_months=est_months,
            confidence_interval=ci,
            ppi_score=ppi,
        )


# ── Goals of Care Tracker ─────────────────────────────────────────

class GoalsOfCareTracker:
    """Track and version advance care planning conversations."""

    def __init__(self):
        self._directives: dict[str, list[AdvanceDirective]] = {}

    def record(self, directive: AdvanceDirective) -> None:
        self._directives.setdefault(directive.patient_id, []).append(directive)

    def latest(self, patient_id: str) -> Optional[AdvanceDirective]:
        history = self._directives.get(patient_id, [])
        return history[-1] if history else None

    def has_current_directive(self, patient_id: str) -> bool:
        latest = self.latest(patient_id)
        return latest.has_advance_directive if latest else False

    def conversation_count(self, patient_id: str) -> int:
        return len(self._directives.get(patient_id, []))


# ── Symptom Palliation Scorer ──────────────────────────────────────

class SymptomPalliationScorer:
    """Score adequacy of symptom palliation (ESAS → palliation success)."""

    def score(self, esas_scores: dict[str, float]) -> tuple[float, list[str]]:
        """Return (palliation_score, uncontrolled_symptoms).
        
        Uncontrolled if severity ≥ 4/10.
        """
        if not esas_scores:
            return 100.0, []

        uncontrolled = [s for s, v in esas_scores.items() if v >= 4]
        controlled_pct = (1 - len(uncontrolled) / len(esas_scores)) * 100
        return float(controlled_pct), uncontrolled


# ── Palliative Feature Vector ─────────────────────────────────────

class PalliativeFeatureVector:
    """Encode palliative care state into fixed-length vector."""

    VECTOR_DIM = 16

    def encode(
        self,
        pps: int = 100,
        ppi: Optional[PrognosticEstimate] = None,
        has_directive: bool = False,
        palliation_score: float = 100.0,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        vec[0] = pps / 100.0
        if ppi:
            vec[1] = min(ppi.estimated_months / 24.0, 1.0)
            vec[2] = (ppi.ppi_score or 0.0) / 15.0
        vec[3] = float(has_directive)
        vec[4] = palliation_score / 100.0
        return vec
