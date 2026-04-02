"""CTCAE grading, toxicity forecasting, dose-modification, cumulative burden."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class AdverseEvent:
    """Single adverse event record."""
    term: str
    meddra_code: Optional[str] = None
    soc: str = ""  # System Organ Class
    grade: int = 0  # CTCAE 1-5
    attribution: str = ""  # definite/probable/possible/unlikely/unrelated
    onset_day: int = 0
    resolution_day: Optional[int] = None
    reported_by: str = "clinician"  # clinician / patient
    serious: bool = False


@dataclass
class ToxicityBurden:
    """Cumulative toxicity burden for a patient."""
    total_burden_score: float
    max_grade: int
    organ_scores: dict[str, float] = field(default_factory=dict)
    active_events: int = 0
    resolved_events: int = 0


@dataclass
class DoseModification:
    """Dose-modification recommendation."""
    drug: str
    action: str  # reduce / delay / discontinue / continue
    current_dose: float = 0.0
    recommended_dose: float = 0.0
    delay_days: int = 0
    reason: str = ""
    guideline_source: str = ""


# ── CTCAE Grading Data ──────────────────────────────────────────────

_CTCAE_SOC_MAP: dict[str, str] = {
    "nausea": "Gastrointestinal disorders",
    "vomiting": "Gastrointestinal disorders",
    "diarrhea": "Gastrointestinal disorders",
    "mucositis": "Gastrointestinal disorders",
    "fatigue": "General disorders",
    "fever": "General disorders",
    "neutropenia": "Blood and lymphatic system disorders",
    "anemia": "Blood and lymphatic system disorders",
    "thrombocytopenia": "Blood and lymphatic system disorders",
    "febrile_neutropenia": "Blood and lymphatic system disorders",
    "neuropathy": "Nervous system disorders",
    "cognitive_disturbance": "Nervous system disorders",
    "hand_foot_syndrome": "Skin and subcutaneous tissue disorders",
    "alopecia": "Skin and subcutaneous tissue disorders",
    "rash": "Skin and subcutaneous tissue disorders",
    "cardiotoxicity": "Cardiac disorders",
    "lvef_decline": "Cardiac disorders",
    "hypertension": "Vascular disorders",
    "hepatotoxicity": "Hepatobiliary disorders",
    "nephrotoxicity": "Renal and urinary disorders",
    "arthralgia": "Musculoskeletal disorders",
    "myalgia": "Musculoskeletal disorders",
    "bone_pain": "Musculoskeletal disorders",
    "lymphedema": "Vascular disorders",
    "hot_flashes": "Vascular disorders",
}

_GRADE_WEIGHTS = {1: 0.5, 2: 1.0, 3: 2.0, 4: 4.0, 5: 8.0}


# ── CTCAE Grader ────────────────────────────────────────────────────

class CTCAEGrader:
    """Map adverse event terms to CTCAE v5 grades and SOC categories."""

    def __init__(self, soc_map: Optional[dict[str, str]] = None):
        self.soc_map = soc_map or _CTCAE_SOC_MAP

    def grade(self, ae: AdverseEvent) -> AdverseEvent:
        """Assign SOC and validate grade for an adverse event."""
        term_lower = ae.term.lower().replace(" ", "_")
        ae.soc = self.soc_map.get(term_lower, ae.soc or "General disorders")
        ae.grade = max(1, min(ae.grade, 5))
        ae.serious = ae.grade >= 3
        return ae

    def grade_batch(self, events: list[AdverseEvent]) -> list[AdverseEvent]:
        return [self.grade(ae) for ae in events]


# ── Toxicity Forecaster ─────────────────────────────────────────────

class ToxicityForecaster:
    """Time-series toxicity grade prediction using exponential smoothing."""

    def __init__(self, alpha: float = 0.3, horizon_days: int = 21):
        self.alpha = alpha
        self.horizon = horizon_days

    def forecast(
        self,
        event_history: list[AdverseEvent],
        target_term: str,
    ) -> tuple[float, int]:
        """
        Predict next cycle's grade for a specific toxicity term.
        Returns (predicted_grade, confidence_pct).
        """
        relevant = sorted(
            [ae for ae in event_history if ae.term.lower() == target_term.lower()],
            key=lambda e: e.onset_day,
        )
        if not relevant:
            return 0.0, 50

        grades = [ae.grade for ae in relevant]
        # Exponential smoothing
        smoothed = float(grades[0])
        for g in grades[1:]:
            smoothed = self.alpha * g + (1 - self.alpha) * smoothed

        # Trend detection
        if len(grades) >= 3:
            trend = (grades[-1] - grades[0]) / len(grades)
            predicted = smoothed + trend
        else:
            predicted = smoothed

        predicted = float(np.clip(predicted, 0, 5))
        confidence = min(90, 50 + 10 * len(grades))
        return predicted, confidence


# ── Dose Modification Advisor ───────────────────────────────────────

_DOSE_RULES: list[dict[str, Any]] = [
    {"term": "neutropenia", "min_grade": 3, "action": "delay",
     "delay_days": 7, "guideline": "NCCN"},
    {"term": "neutropenia", "min_grade": 4, "action": "reduce",
     "percent_reduction": 25, "guideline": "NCCN"},
    {"term": "febrile_neutropenia", "min_grade": 3, "action": "reduce",
     "percent_reduction": 25, "guideline": "ASCO"},
    {"term": "thrombocytopenia", "min_grade": 3, "action": "delay",
     "delay_days": 7, "guideline": "NCCN"},
    {"term": "thrombocytopenia", "min_grade": 4, "action": "reduce",
     "percent_reduction": 25, "guideline": "NCCN"},
    {"term": "diarrhea", "min_grade": 3, "action": "reduce",
     "percent_reduction": 20, "guideline": "NCCN"},
    {"term": "hand_foot_syndrome", "min_grade": 2, "action": "delay",
     "delay_days": 7, "guideline": "NCCN"},
    {"term": "hand_foot_syndrome", "min_grade": 3, "action": "reduce",
     "percent_reduction": 25, "guideline": "NCCN"},
    {"term": "cardiotoxicity", "min_grade": 2, "action": "discontinue",
     "guideline": "ASCO"},
    {"term": "lvef_decline", "min_grade": 2, "action": "discontinue",
     "guideline": "ASCO"},
    {"term": "hepatotoxicity", "min_grade": 3, "action": "delay",
     "delay_days": 14, "guideline": "NCCN"},
    {"term": "neuropathy", "min_grade": 2, "action": "reduce",
     "percent_reduction": 25, "guideline": "NCCN"},
    {"term": "neuropathy", "min_grade": 3, "action": "discontinue",
     "guideline": "NCCN"},
]


class DoseModificationAdvisor:
    """Guideline-aligned dose reduction / delay / discontinuation."""

    def __init__(self, rules: Optional[list[dict[str, Any]]] = None):
        self.rules = rules or _DOSE_RULES

    def advise(
        self, drug: str, current_dose: float, active_events: list[AdverseEvent],
    ) -> list[DoseModification]:
        """Generate dose-modification recommendations from active AEs."""
        mods: list[DoseModification] = []
        for ae in active_events:
            term = ae.term.lower().replace(" ", "_")
            for rule in self.rules:
                if rule["term"] == term and ae.grade >= rule["min_grade"]:
                    action = rule["action"]
                    rec_dose = current_dose
                    delay = 0
                    if action == "reduce":
                        pct = rule.get("percent_reduction", 25)
                        rec_dose = current_dose * (1 - pct / 100)
                    elif action == "delay":
                        delay = rule.get("delay_days", 7)
                    elif action == "discontinue":
                        rec_dose = 0.0

                    mods.append(DoseModification(
                        drug=drug, action=action,
                        current_dose=current_dose, recommended_dose=round(rec_dose, 1),
                        delay_days=delay,
                        reason=f"Grade {ae.grade} {ae.term}",
                        guideline_source=rule.get("guideline", ""),
                    ))
                    break  # first matching rule per AE

        # Prioritise most restrictive action
        priority = {"discontinue": 0, "reduce": 1, "delay": 2, "continue": 3}
        mods.sort(key=lambda m: priority.get(m.action, 9))
        return mods


# ── PRO-CTCAE Linker ────────────────────────────────────────────────

class PROCTCAELinker:
    """Reconcile patient-reported vs clinician-graded adverse events."""

    def reconcile(
        self,
        clinician_events: list[AdverseEvent],
        patient_events: list[AdverseEvent],
    ) -> list[dict[str, Any]]:
        """Return list of {term, clinician_grade, patient_grade, discrepancy}."""
        clin_map: dict[str, int] = {}
        for ae in clinician_events:
            key = ae.term.lower()
            clin_map[key] = max(clin_map.get(key, 0), ae.grade)

        pat_map: dict[str, int] = {}
        for ae in patient_events:
            key = ae.term.lower()
            pat_map[key] = max(pat_map.get(key, 0), ae.grade)

        all_terms = set(clin_map) | set(pat_map)
        results = []
        for term in sorted(all_terms):
            cg = clin_map.get(term, 0)
            pg = pat_map.get(term, 0)
            results.append({
                "term": term,
                "clinician_grade": cg,
                "patient_grade": pg,
                "discrepancy": pg - cg,
            })
        return results


# ── Toxicity Burden Scorer ──────────────────────────────────────────

class ToxicityBurdenScorer:
    """Cumulative toxicity burden index computation."""

    def __init__(self, grade_weights: Optional[dict[int, float]] = None):
        self.weights = grade_weights or _GRADE_WEIGHTS

    def score(self, events: list[AdverseEvent], current_day: int = 9999) -> ToxicityBurden:
        """Compute cumulative toxicity burden."""
        total = 0.0
        max_grade = 0
        organ_scores: dict[str, float] = {}
        active = 0
        resolved = 0

        for ae in events:
            w = self.weights.get(ae.grade, 1.0)
            # Duration weighting
            if ae.resolution_day and ae.resolution_day <= current_day:
                duration = max(ae.resolution_day - ae.onset_day, 1)
                resolved += 1
            else:
                duration = max(current_day - ae.onset_day, 1)
                active += 1
            contribution = w * np.log1p(duration / 30.0)
            total += contribution
            organ_scores[ae.soc] = organ_scores.get(ae.soc, 0.0) + contribution
            max_grade = max(max_grade, ae.grade)

        return ToxicityBurden(
            total_burden_score=float(total), max_grade=max_grade,
            organ_scores=organ_scores,
            active_events=active, resolved_events=resolved,
        )


# ── Safety Signal Detector ──────────────────────────────────────────

class SafetySignalDetector:
    """Disproportionality analysis for emerging safety signals."""

    @staticmethod
    def proportional_reporting_ratio(
        ae_term: str,
        cohort_events: list[AdverseEvent],
        background_rate: float = 0.01,
    ) -> tuple[float, bool]:
        """
        Compute PRR for a specific AE term.
        Returns (prr, signal_detected).
        """
        term_lower = ae_term.lower()
        total = len(cohort_events)
        term_count = sum(1 for ae in cohort_events if ae.term.lower() == term_lower)

        if total == 0:
            return 0.0, False

        observed_rate = term_count / total
        prr = observed_rate / max(background_rate, 1e-6)
        signal = prr >= 2.0 and term_count >= 3  # standard PRR threshold
        return float(prr), signal
