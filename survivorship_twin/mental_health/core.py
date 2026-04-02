"""Psycho-oncology screening, distress tracking, and resilience modelling."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class DistressScreening:
    """NCCN Distress Thermometer + Problem List result."""
    score: int = 0  # 0-10
    problems: dict[str, list[str]] = field(default_factory=dict)
    referral_recommended: bool = False
    day: int = 0


@dataclass
class PHQ9Result:
    """Patient Health Questionnaire-9 depression screening."""
    item_scores: list[int] = field(default_factory=list)
    total: int = 0
    severity: str = "none"  # none / mild / moderate / moderately_severe / severe
    suicidal_ideation: bool = False


@dataclass
class GAD7Result:
    """Generalized Anxiety Disorder-7 screening."""
    item_scores: list[int] = field(default_factory=list)
    total: int = 0
    severity: str = "none"  # none / mild / moderate / severe


@dataclass
class ResilienceProfile:
    """Multi-dimensional resilience assessment."""
    total_score: float = 0.0
    domains: dict[str, float] = field(default_factory=dict)
    category: str = "moderate"  # low / moderate / high


@dataclass
class FearOfRecurrenceResult:
    """Fear of Cancer Recurrence Inventory (FCRI) assessment."""
    total_score: float = 0.0
    subscale_scores: dict[str, float] = field(default_factory=dict)
    clinical_threshold: bool = False


# ── Distress Thermometer ────────────────────────────────────────────

class DistressThermometer:
    """NCCN Distress Thermometer screening and problem-list triage."""

    PROBLEM_DOMAINS = [
        "practical", "family", "emotional", "spiritual", "physical",
    ]
    REFERRAL_THRESHOLD = 4

    def screen(
        self,
        distress_score: int,
        problems: Optional[dict[str, list[str]]] = None,
        day: int = 0,
    ) -> DistressScreening:
        distress_score = max(0, min(distress_score, 10))
        problems = problems or {}
        return DistressScreening(
            score=distress_score,
            problems=problems,
            referral_recommended=distress_score >= self.REFERRAL_THRESHOLD,
            day=day,
        )

    @staticmethod
    def triage(screening: DistressScreening) -> list[str]:
        """Return recommended referral services."""
        services = []
        if screening.score >= 4:
            services.append("psycho-oncology")
        if "practical" in screening.problems and screening.problems["practical"]:
            services.append("social_work")
        if "spiritual" in screening.problems and screening.problems["spiritual"]:
            services.append("chaplaincy")
        if "physical" in screening.problems and screening.problems["physical"]:
            services.append("symptom_management")
        return services


# ── PHQ-9 Depression Screener ───────────────────────────────────────

class PHQ9Screener:
    """Patient Health Questionnaire-9 assessment and scoring."""

    @staticmethod
    def score(responses: list[int]) -> PHQ9Result:
        """Score 9-item PHQ-9 (each 0-3). Item 9 = suicidal ideation."""
        if len(responses) < 9:
            responses = responses + [0] * (9 - len(responses))
        responses = [max(0, min(r, 3)) for r in responses[:9]]
        total = sum(responses)
        suicidal = responses[8] > 0

        if total < 5:
            sev = "none"
        elif total < 10:
            sev = "mild"
        elif total < 15:
            sev = "moderate"
        elif total < 20:
            sev = "moderately_severe"
        else:
            sev = "severe"

        return PHQ9Result(item_scores=responses, total=total,
                          severity=sev, suicidal_ideation=suicidal)


# ── GAD-7 Anxiety Screener ─────────────────────────────────────────

class GAD7Screener:
    """Generalized Anxiety Disorder-7 assessment."""

    @staticmethod
    def score(responses: list[int]) -> GAD7Result:
        if len(responses) < 7:
            responses = responses + [0] * (7 - len(responses))
        responses = [max(0, min(r, 3)) for r in responses[:7]]
        total = sum(responses)

        if total < 5:
            sev = "none"
        elif total < 10:
            sev = "mild"
        elif total < 15:
            sev = "moderate"
        else:
            sev = "severe"

        return GAD7Result(item_scores=responses, total=total, severity=sev)


# ── Fear of Cancer Recurrence ──────────────────────────────────────

class FCRIAssessor:
    """Fear of Cancer Recurrence Inventory (FCRI-SF / FCRI-42)."""

    SUBSCALES = [
        "triggers", "severity", "psychological_distress",
        "functioning_impairments", "insight", "reassurance", "coping",
    ]
    CLINICAL_THRESHOLD = 13  # FCRI severity subscale ≥13

    def assess_severity(self, severity_items: list[int]) -> FearOfRecurrenceResult:
        """Score the 9-item FCRI severity subscale (each 0-4)."""
        if len(severity_items) < 9:
            severity_items = severity_items + [0] * (9 - len(severity_items))
        severity_items = [max(0, min(s, 4)) for s in severity_items[:9]]
        total = sum(severity_items)
        return FearOfRecurrenceResult(
            total_score=float(total),
            subscale_scores={"severity": float(total)},
            clinical_threshold=total >= self.CLINICAL_THRESHOLD,
        )


# ── PTSD Screener ──────────────────────────────────────────────────

@dataclass
class PTSDResult:
    """PC-PTSD-5 screening result."""
    score: int = 0
    screen_positive: bool = False


class PCPTSDScreener:
    """5-item Primary Care PTSD Screen (PC-PTSD-5)."""

    THRESHOLD = 3

    @staticmethod
    def score(responses: list[bool]) -> PTSDResult:
        """Score 5 yes/no items."""
        if len(responses) < 5:
            responses = responses + [False] * (5 - len(responses))
        count = sum(responses[:5])
        return PTSDResult(score=count,
                          screen_positive=count >= PCPTSDScreener.THRESHOLD)


# ── Resilience Modeller ────────────────────────────────────────────

class ResilienceModeller:
    """Connor-Davidson Resilience Scale (CD-RISC) based assessment."""

    DOMAINS = {
        "personal_competence": list(range(5)),
        "trust_tolerance": list(range(5, 9)),
        "positive_acceptance": list(range(9, 13)),
        "control": list(range(13, 17)),
        "spiritual_influence": list(range(17, 20)),
    }

    def assess(self, responses: list[int]) -> ResilienceProfile:
        """Score CD-RISC-25 (each 0-4), total 0-100."""
        if len(responses) < 25:
            responses = responses + [0] * (25 - len(responses))
        responses = [max(0, min(r, 4)) for r in responses[:25]]
        total = sum(responses)

        domains = {}
        for name, indices in self.DOMAINS.items():
            valid = [responses[i] for i in indices if i < len(responses)]
            domains[name] = float(np.mean(valid)) if valid else 0.0

        if total >= 82:
            cat = "high"
        elif total >= 60:
            cat = "moderate"
        else:
            cat = "low"

        return ResilienceProfile(total_score=float(total), domains=domains, category=cat)


# ── Distress Trajectory ────────────────────────────────────────────

class DistressTrajectory:
    """Track and classify distress trajectories over time."""

    def __init__(self):
        self._scores: list[tuple[int, int]] = []  # (day, score)

    def add(self, day: int, score: int) -> None:
        self._scores.append((day, max(0, min(score, 10))))

    def get_trajectory(self) -> tuple[np.ndarray, np.ndarray]:
        sorted_s = sorted(self._scores, key=lambda x: x[0])
        return np.array([s[0] for s in sorted_s]), np.array([s[1] for s in sorted_s])

    def classify(self) -> str:
        """Classify trajectory pattern: resilient / recovery / chronic / delayed."""
        if len(self._scores) < 3:
            return "insufficient_data"
        days, scores = self.get_trajectory()
        early = float(np.mean(scores[:len(scores) // 3]))
        late = float(np.mean(scores[2 * len(scores) // 3:]))

        if early < 4 and late < 4:
            return "resilient"
        elif early >= 4 and late < 4:
            return "recovery"
        elif early >= 4 and late >= 4:
            return "chronic"
        else:
            return "delayed"


# ── Mental Health Feature Vector ───────────────────────────────────

class MentalHealthFeatureVector:
    """Encode mental health state into a fixed-length numeric vector."""

    VECTOR_DIM = 24

    def encode(
        self,
        phq9: Optional[PHQ9Result] = None,
        gad7: Optional[GAD7Result] = None,
        distress: Optional[DistressScreening] = None,
        resilience: Optional[ResilienceProfile] = None,
        fcri: Optional[FearOfRecurrenceResult] = None,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        if phq9:
            vec[0] = phq9.total / 27.0
            vec[1] = float(phq9.suicidal_ideation)
        if gad7:
            vec[2] = gad7.total / 21.0
        if distress:
            vec[3] = distress.score / 10.0
            vec[4] = float(distress.referral_recommended)
        if resilience:
            vec[5] = resilience.total_score / 100.0
        if fcri:
            vec[6] = fcri.total_score / 36.0
            vec[7] = float(fcri.clinical_threshold)
        return vec
