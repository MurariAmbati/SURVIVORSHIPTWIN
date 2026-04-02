"""
Schema-driven Questionnaire Engine.

Supports PROMIS Global Health, PRO-CTCAE survivorship subset, SF-36, and
custom instruments.  Each questionnaire is defined declaratively via an
InstrumentSpec; the engine handles:
  - adaptive item selection (CAT-style when an item bank is available)
  - response validation
  - domain scoring (T-score, raw-sum)
  - conversion to SurvivorRecord-compatible PROutcome objects
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from survivorship_twin.datasets.schema import PROutcome


# ─── Ontology ─────────────────────────────────────────────────────

class ResponseType(str, Enum):
    LIKERT_5  = "likert_5"
    LIKERT_4  = "likert_4"
    NRS_11    = "nrs_11"        # 0–10 numeric rating scale
    BINARY    = "binary"
    FREQUENCY = "frequency"      # never/rarely/sometimes/often/always


class ScoringMethod(str, Enum):
    T_SCORE    = "t_score"       # IRT-calibrated → 50 ± 10
    RAW_SUM    = "raw_sum"
    MEAN       = "mean"
    WEIGHTED   = "weighted"


# ─── Schema ───────────────────────────────────────────────────────

@dataclass
class ItemSpec:
    item_id: str
    stem: str                    # question text
    response_type: ResponseType
    domain: str
    reverse_scored: bool = False
    required: bool = True
    response_options: list[str] = field(default_factory=list)

    # IRT parameters (for adaptive administration)
    difficulty: float = 0.0      # b-parameter
    discrimination: float = 1.0  # a-parameter


@dataclass
class DomainSpec:
    domain_id: str
    label: str
    item_ids: list[str]
    scoring_method: ScoringMethod = ScoringMethod.T_SCORE
    t_score_mean: float = 50.0
    t_score_sd: float = 10.0


@dataclass
class InstrumentSpec:
    instrument_id: str
    name: str
    version: str
    items: list[ItemSpec]
    domains: list[DomainSpec]
    max_items_cat: Optional[int] = None      # if set, enables CAT mode
    se_threshold_cat: float = 0.3            # stop criterion for CAT


# ─── Responses ─────────────────────────────────────────────────────

@dataclass
class ItemResponse:
    item_id: str
    value: int | float
    timestamp: Optional[datetime.datetime] = None


@dataclass
class DomainScore:
    domain_id: str
    label: str
    raw_score: float
    t_score: Optional[float] = None
    n_items_answered: int = 0
    se: float = 0.0              # standard error


@dataclass
class QuestionnaireResult:
    instrument_id: str
    patient_id: str
    administered_at: datetime.datetime
    responses: list[ItemResponse]
    domain_scores: list[DomainScore]
    is_complete: bool = True


# ═══════════════════════════════════════════════════════════════════
# Scoring Engine
# ═══════════════════════════════════════════════════════════════════

class ScoringEngine:
    """Computes domain scores from raw item responses."""

    def __init__(self, instrument: InstrumentSpec):
        self.instrument = instrument
        self._items = {it.item_id: it for it in instrument.items}

    def score(
        self,
        responses: list[ItemResponse],
    ) -> list[DomainScore]:
        """Score all domains for a set of responses."""
        response_map = {r.item_id: r.value for r in responses}
        scores = []

        for domain in self.instrument.domains:
            values = []
            for iid in domain.item_ids:
                if iid not in response_map:
                    continue
                val = response_map[iid]
                item = self._items[iid]
                if item.reverse_scored:
                    max_val = self._max_value(item.response_type)
                    val = max_val - val
                values.append(val)

            if not values:
                scores.append(DomainScore(domain.domain_id, domain.label, 0.0, None, 0))
                continue

            import numpy as np
            raw = float(np.sum(values))

            t_score = None
            if domain.scoring_method == ScoringMethod.T_SCORE:
                mean_raw = np.mean(values)
                # Approximate linear T-score transform
                t_score = domain.t_score_mean + domain.t_score_sd * (
                    (mean_raw - self._midpoint(domain)) / max(self._spread(domain), 0.01)
                )

            se = float(np.std(values) / max(np.sqrt(len(values)), 1))

            scores.append(DomainScore(
                domain_id=domain.domain_id,
                label=domain.label,
                raw_score=raw,
                t_score=t_score,
                n_items_answered=len(values),
                se=se,
            ))

        return scores

    def _max_value(self, rtype: ResponseType) -> int:
        return {"likert_5": 5, "likert_4": 4, "nrs_11": 10,
                "binary": 1, "frequency": 5}.get(rtype.value, 5)

    def _midpoint(self, domain: DomainSpec) -> float:
        """Expected midpoint raw score for centering."""
        total = 0.0
        for iid in domain.item_ids:
            item = self._items.get(iid)
            if item:
                total += self._max_value(item.response_type) / 2
        return total / max(len(domain.item_ids), 1)

    def _spread(self, domain: DomainSpec) -> float:
        """SD-like range for normalization."""
        total = 0.0
        for iid in domain.item_ids:
            item = self._items.get(iid)
            if item:
                total += self._max_value(item.response_type) ** 2
        import numpy as np
        return float(np.sqrt(total / max(len(domain.item_ids), 1)))


# ═══════════════════════════════════════════════════════════════════
# Adaptive Item Selection (simplified CAT)
# ═══════════════════════════════════════════════════════════════════

class AdaptiveSelector:
    """
    Computerised Adaptive Testing (CAT) item selector.
    Uses maximum Fisher information criterion to pick the next item.
    """

    def __init__(self, instrument: InstrumentSpec):
        self.instrument = instrument
        self._items = {it.item_id: it for it in instrument.items}
        self._administered: set[str] = set()
        self._theta: float = 0.0
        self._se: float = 10.0   # big initial uncertainty

    def reset(self):
        self._administered.clear()
        self._theta = 0.0
        self._se = 10.0

    def next_item(self) -> Optional[ItemSpec]:
        """Select next item with maximum information at current theta."""
        if self.instrument.max_items_cat and len(self._administered) >= self.instrument.max_items_cat:
            return None
        if self._se < self.instrument.se_threshold_cat:
            return None

        best_item = None
        best_info = -1.0

        for item in self.instrument.items:
            if item.item_id in self._administered:
                continue
            info = self._fisher_information(item, self._theta)
            if info > best_info:
                best_info = info
                best_item = item

        return best_item

    def record_response(self, item_id: str, value: int | float):
        """Update theta estimate after a response."""
        self._administered.add(item_id)
        item = self._items[item_id]

        # Simple EAP update step
        import numpy as np
        a = item.discrimination
        b = item.difficulty
        max_v = {"likert_5": 5, "likert_4": 4, "nrs_11": 10,
                 "binary": 1, "frequency": 5}.get(item.response_type.value, 5)
        normalised = value / max(max_v, 1)

        # Gradient step toward MLE
        p = 1 / (1 + np.exp(-a * (self._theta - b)))
        gradient = a * (normalised - p)
        step_size = 0.5 / max(len(self._administered), 1)
        self._theta += step_size * gradient

        # Update SE
        info_sum = sum(
            self._fisher_information(self._items[iid], self._theta)
            for iid in self._administered
        )
        self._se = 1.0 / max(np.sqrt(info_sum), 0.01)

    def _fisher_information(self, item: ItemSpec, theta: float) -> float:
        import numpy as np
        a = item.discrimination
        b = item.difficulty
        p = 1 / (1 + np.exp(-a * (theta - b)))
        return a ** 2 * p * (1 - p)

    @property
    def current_theta(self) -> float:
        return self._theta

    @property
    def current_se(self) -> float:
        return self._se


# ═══════════════════════════════════════════════════════════════════
# Built-in Instruments
# ═══════════════════════════════════════════════════════════════════

def promis_global_health_10() -> InstrumentSpec:
    """PROMIS Global Health 10-item short form."""
    items = [
        ItemSpec("PG1", "In general, would you say your health is:", ResponseType.LIKERT_5,
                 "global_physical", response_options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
                 discrimination=1.8, difficulty=-0.2),
        ItemSpec("PG2", "In general, would you say your quality of life is:", ResponseType.LIKERT_5,
                 "global_mental", response_options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
                 discrimination=1.7, difficulty=-0.3),
        ItemSpec("PG3", "In general, how would you rate your physical health?", ResponseType.LIKERT_5,
                 "global_physical", response_options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
                 discrimination=2.0, difficulty=-0.1),
        ItemSpec("PG4", "In general, how would you rate your mental health, including mood?",
                 ResponseType.LIKERT_5, "global_mental",
                 response_options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
                 discrimination=1.9, difficulty=0.0),
        ItemSpec("PG5", "In general, how would you rate your satisfaction with social activities?",
                 ResponseType.LIKERT_5, "global_social",
                 response_options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
                 discrimination=1.6, difficulty=0.1),
        ItemSpec("PG6", "To what extent are you able to carry out everyday physical activities?",
                 ResponseType.LIKERT_5, "global_physical",
                 response_options=["Completely", "Mostly", "Moderately", "A Little", "Not at All"],
                 discrimination=2.1, difficulty=0.2),
        ItemSpec("PG7", "How often have you been bothered by emotional problems (anxiety, depression)?",
                 ResponseType.LIKERT_5, "global_mental", reverse_scored=True,
                 response_options=["Never", "Rarely", "Sometimes", "Often", "Always"],
                 discrimination=1.5, difficulty=0.3),
        ItemSpec("PG8", "How would you rate your fatigue on average?", ResponseType.LIKERT_5,
                 "global_physical", reverse_scored=True,
                 response_options=["None", "Mild", "Moderate", "Severe", "Very Severe"],
                 discrimination=1.4, difficulty=0.1),
        ItemSpec("PG9", "How would you rate your pain on average (0-10)?", ResponseType.NRS_11,
                 "global_physical", reverse_scored=True,
                 discrimination=1.3, difficulty=0.0),
        ItemSpec("PG10", "In general, how would you rate your overall health?", ResponseType.LIKERT_5,
                 "global_physical",
                 response_options=["Excellent", "Very Good", "Good", "Fair", "Poor"],
                 discrimination=1.9, difficulty=-0.2),
    ]

    domains = [
        DomainSpec("global_physical", "Global Physical Health",
                   ["PG1", "PG3", "PG6", "PG8", "PG9", "PG10"]),
        DomainSpec("global_mental", "Global Mental Health",
                   ["PG2", "PG4", "PG7"]),
        DomainSpec("global_social", "Global Social Health",
                   ["PG5"]),
    ]

    return InstrumentSpec(
        instrument_id="promis_global_10",
        name="PROMIS Global Health-10",
        version="2.0",
        items=items,
        domains=domains,
        max_items_cat=None,  # fixed-form
    )


def pro_ctcae_survivorship() -> InstrumentSpec:
    """PRO-CTCAE survivorship-relevant subset."""
    symptom_items = []
    domains_spec = []

    symptom_domains = [
        ("fatigue", "Fatigue"),
        ("pain", "Pain"),
        ("neuropathy", "Neuropathy"),
        ("cognitive", "Cognitive Complaints"),
        ("insomnia", "Insomnia"),
        ("anxiety", "Anxiety"),
        ("depression", "Depressed Mood"),
        ("sexual", "Sexual Function"),
        ("lymphedema", "Lymphedema"),
    ]

    for idx, (domain_id, label) in enumerate(symptom_domains):
        items_for_domain = []
        for aspect, stem_suffix in [
            ("severity", f"What was the severity of your {label.lower()}?"),
            ("interference", f"How much did {label.lower()} interfere with daily activities?"),
            ("frequency", f"How often did you experience {label.lower()}?"),
        ]:
            iid = f"CTCAE_{domain_id}_{aspect}"
            symptom_items.append(ItemSpec(
                item_id=iid,
                stem=stem_suffix,
                response_type=ResponseType.LIKERT_5 if aspect != "frequency" else ResponseType.FREQUENCY,
                domain=domain_id,
                discrimination=1.5 + 0.1 * idx,
                difficulty=0.0,
            ))
            items_for_domain.append(iid)

        domains_spec.append(DomainSpec(
            domain_id=domain_id,
            label=label,
            item_ids=items_for_domain,
            scoring_method=ScoringMethod.RAW_SUM,
        ))

    return InstrumentSpec(
        instrument_id="pro_ctcae_survivorship",
        name="PRO-CTCAE Survivorship Subset",
        version="1.0",
        items=symptom_items,
        domains=domains_spec,
        max_items_cat=15,          # adaptive: up to 15 items
        se_threshold_cat=0.35,
    )


# ═══════════════════════════════════════════════════════════════════
# Result → SurvivorRecord bridge
# ═══════════════════════════════════════════════════════════════════

def result_to_pro_outcomes(result: QuestionnaireResult) -> list[PROutcome]:
    """Convert questionnaire result to SurvivorRecord-compatible PROutcomes."""
    outcomes = []
    for ds in result.domain_scores:
        outcomes.append(PROutcome(
            instrument=result.instrument_id,
            domain=ds.domain_id,
            raw_score=ds.raw_score,
            t_score=ds.t_score,
            timepoint_day=0,
        ))
    return outcomes
