"""Clinical trial matching, eligibility evaluation, and enrolment tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class EligibilityCriterion:
    """Single eligibility criterion for a clinical trial."""
    criterion_id: str
    text: str
    criterion_type: str = "inclusion"  # inclusion / exclusion
    field_name: Optional[str] = None  # mapped patient attribute
    operator: str = "=="  # ==, !=, >=, <=, >, <, in, not_in, exists
    value: Any = None


@dataclass
class TrialRecord:
    """Clinical trial metadata."""
    nct_id: str
    title: str
    phase: str = ""
    cancer_sites: list[str] = field(default_factory=list)
    status: str = "open"
    criteria: list[EligibilityCriterion] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    target_accrual: int = 0
    current_accrual: int = 0


@dataclass
class MatchResult:
    """Result of trial-matching for a patient."""
    nct_id: str
    title: str
    match_score: float  # 0-1
    eligible: bool
    unmet_criteria: list[str] = field(default_factory=list)
    met_criteria: list[str] = field(default_factory=list)


@dataclass
class ConsentRecord:
    """Consent and randomisation tracking."""
    patient_id: str
    nct_id: str
    consented: bool = False
    consent_date: Optional[str] = None
    randomised: bool = False
    study_arm: Optional[str] = None
    stratification_factors: dict[str, str] = field(default_factory=dict)


# ── Eligibility Evaluator ───────────────────────────────────────────

class EligibilityEvaluator:
    """Boolean criterion evaluation engine for clinical trial eligibility."""

    def evaluate_criterion(
        self, criterion: EligibilityCriterion, patient_data: dict[str, Any],
    ) -> bool:
        """Evaluate a single criterion against patient data."""
        if criterion.field_name is None:
            return True  # cannot evaluate free-text criteria

        patient_val = patient_data.get(criterion.field_name)
        if patient_val is None:
            return criterion.operator == "exists" and False

        op = criterion.operator
        target = criterion.value

        if op == "==":
            return patient_val == target
        elif op == "!=":
            return patient_val != target
        elif op == ">=":
            return float(patient_val) >= float(target)
        elif op == "<=":
            return float(patient_val) <= float(target)
        elif op == ">":
            return float(patient_val) > float(target)
        elif op == "<":
            return float(patient_val) < float(target)
        elif op == "in":
            return patient_val in target
        elif op == "not_in":
            return patient_val not in target
        elif op == "exists":
            return patient_val is not None
        return True

    def evaluate_all(
        self, trial: TrialRecord, patient_data: dict[str, Any],
    ) -> tuple[bool, list[str], list[str]]:
        """
        Evaluate all criteria for a trial.
        Returns (eligible, met_criteria_ids, unmet_criteria_ids).
        """
        met, unmet = [], []
        for c in trial.criteria:
            result = self.evaluate_criterion(c, patient_data)
            if c.criterion_type == "exclusion":
                result = not result  # exclusion met = patient doesn't match
            if result:
                met.append(c.criterion_id)
            else:
                unmet.append(c.criterion_id)
        return len(unmet) == 0, met, unmet


# ── Trial Matcher ───────────────────────────────────────────────────

class TrialMatcher:
    """Patient-to-trial ranking and scoring engine."""

    def __init__(self, evaluator: Optional[EligibilityEvaluator] = None):
        self.evaluator = evaluator or EligibilityEvaluator()

    def match(
        self,
        patient_data: dict[str, Any],
        trials: list[TrialRecord],
        cancer_site_filter: Optional[str] = None,
    ) -> list[MatchResult]:
        """Rank trials by eligibility match score."""
        results: list[MatchResult] = []
        for trial in trials:
            # Pre-filter by cancer site
            if cancer_site_filter and trial.cancer_sites:
                if cancer_site_filter.lower() not in [s.lower() for s in trial.cancer_sites]:
                    continue

            eligible, met, unmet = self.evaluator.evaluate_all(trial, patient_data)
            total = len(met) + len(unmet)
            score = len(met) / max(total, 1)
            results.append(MatchResult(
                nct_id=trial.nct_id, title=trial.title,
                match_score=score, eligible=eligible,
                unmet_criteria=unmet, met_criteria=met,
            ))

        results.sort(key=lambda r: (-int(r.eligible), -r.match_score))
        return results


# ── Slot Tracker ────────────────────────────────────────────────────

class SlotTracker:
    """Site-level accrual tracking and velocity estimation."""

    def __init__(self):
        self._accrual: dict[str, list[tuple[str, int]]] = {}  # nct_id → [(date_str, count)]

    def record_accrual(self, nct_id: str, date: str, count: int) -> None:
        self._accrual.setdefault(nct_id, []).append((date, count))

    def remaining_slots(self, trial: TrialRecord) -> int:
        return max(trial.target_accrual - trial.current_accrual, 0)

    def enrolment_velocity(self, nct_id: str) -> float:
        """Patients per month based on recorded accrual."""
        records = self._accrual.get(nct_id, [])
        if len(records) < 2:
            return 0.0
        counts = [c for _, c in records]
        total_enrolled = counts[-1] - counts[0]
        months = len(records) - 1  # assume monthly snapshots
        return total_enrolled / max(months, 1)


# ── Consent Manager ─────────────────────────────────────────────────

class ConsentManager:
    """Consent and randomisation status tracking."""

    def __init__(self):
        self._records: dict[str, ConsentRecord] = {}

    def add(self, record: ConsentRecord) -> None:
        key = f"{record.patient_id}:{record.nct_id}"
        self._records[key] = record

    def get(self, patient_id: str, nct_id: str) -> Optional[ConsentRecord]:
        return self._records.get(f"{patient_id}:{nct_id}")

    def is_consented(self, patient_id: str, nct_id: str) -> bool:
        rec = self.get(patient_id, nct_id)
        return rec.consented if rec else False

    def active_trials(self, patient_id: str) -> list[ConsentRecord]:
        return [r for r in self._records.values()
                if r.patient_id == patient_id and r.consented]


# ── Post-Trial Surveillance ─────────────────────────────────────────

@dataclass
class FollowUpSchedule:
    """Scheduled follow-up visits after trial completion."""
    patient_id: str
    nct_id: str
    visits: list[dict[str, Any]] = field(default_factory=list)


class PostTrialSurveillance:
    """Long-term follow-up scheduling and tracking."""

    def __init__(self, default_intervals_months: Optional[list[int]] = None):
        self.intervals = default_intervals_months or [3, 6, 12, 18, 24, 36, 48, 60]

    def generate_schedule(
        self, patient_id: str, nct_id: str, end_date: str,
    ) -> FollowUpSchedule:
        visits = [
            {"month": m, "type": "follow_up", "from_end_date": end_date, "completed": False}
            for m in self.intervals
        ]
        return FollowUpSchedule(patient_id, nct_id, visits)


# ── Trial Feature Vector ───────────────────────────────────────────

class TrialFeatureVector:
    """Encode trial eligibility status → fixed-length vector."""

    VECTOR_DIM = 16

    def encode(self, match_results: list[MatchResult]) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        vec[0] = len([r for r in match_results if r.eligible])
        vec[1] = len(match_results)
        if match_results:
            vec[2] = max(r.match_score for r in match_results)
            vec[3] = sum(r.match_score for r in match_results) / len(match_results)
        return vec
