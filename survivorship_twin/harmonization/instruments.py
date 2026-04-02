"""
PROMIS and PRO-CTCAE instrument schemas.

Configuration-driven questionnaire definitions that serve as canonical
intake schemas for the application layer.  Each instrument is defined
by its domains, items, scoring rules, and T-score conversion tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class InstrumentItem:
    """A single questionnaire item."""
    item_id: str
    text: str
    domain: str
    response_options: list[str]
    score_range: tuple[int, int] = (1, 5)


@dataclass
class InstrumentDomain:
    """A measurement domain within an instrument."""
    name: str
    short_name: str
    items: list[InstrumentItem] = field(default_factory=list)
    t_score_mean: float = 50.0
    t_score_sd: float = 10.0
    higher_is_better: bool = True


@dataclass
class InstrumentSchema:
    """Full instrument definition."""
    name: str
    version: str
    description: str
    domains: list[InstrumentDomain] = field(default_factory=list)
    total_items: int = 0

    def item_count(self) -> int:
        return sum(len(d.items) for d in self.domains)


# ── PROMIS Global Health (10 items) ────────────────────────────────

PROMIS_GLOBAL = InstrumentSchema(
    name="promis_global",
    version="1.2",
    description="PROMIS Global Health 10-item short form measuring physical, mental, and social health.",
    domains=[
        InstrumentDomain(
            name="Global Physical Health",
            short_name="GPH",
            items=[
                InstrumentItem("Global03", "In general, how would you rate your physical health?",
                               "physical", ["Excellent", "Very Good", "Good", "Fair", "Poor"]),
                InstrumentItem("Global06", "To what extent are you able to carry out your everyday physical activities?",
                               "physical", ["Completely", "Mostly", "Moderately", "A Little", "Not at All"]),
                InstrumentItem("Global07", "How would you rate your pain on average?",
                               "physical", ["0 (No Pain)", "1-3", "4-6", "7-9", "10 (Worst)"]),
                InstrumentItem("Global08", "How would you rate your fatigue on average?",
                               "physical", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
            ],
        ),
        InstrumentDomain(
            name="Global Mental Health",
            short_name="GMH",
            items=[
                InstrumentItem("Global02", "In general, how would you rate your mental health?",
                               "mental", ["Excellent", "Very Good", "Good", "Fair", "Poor"]),
                InstrumentItem("Global04", "In general, how would you rate your satisfaction with social activities?",
                               "mental", ["Excellent", "Very Good", "Good", "Fair", "Poor"]),
                InstrumentItem("Global05", "How would you rate your emotional problems?",
                               "mental", ["Never", "Rarely", "Sometimes", "Often", "Always"]),
                InstrumentItem("Global10", "How often have you been bothered by emotional problems?",
                               "mental", ["Never", "Rarely", "Sometimes", "Often", "Always"]),
            ],
        ),
        InstrumentDomain(
            name="Global Social Health",
            short_name="GSH",
            items=[
                InstrumentItem("Global09", "How would you rate your ability to participate in social roles?",
                               "social", ["Excellent", "Very Good", "Good", "Fair", "Poor"]),
                InstrumentItem("Global01", "In general, would you say your quality of life is...",
                               "social", ["Excellent", "Very Good", "Good", "Fair", "Poor"]),
            ],
        ),
    ],
    total_items=10,
)


# ── PRO-CTCAE Symptom Items (survivorship-relevant subset) ────────

PRO_CTCAE_SURVIVORSHIP = InstrumentSchema(
    name="pro_ctcae_survivorship",
    version="1.0",
    description="PRO-CTCAE items relevant to post-treatment survivorship symptom monitoring.",
    domains=[
        InstrumentDomain(
            name="Fatigue",
            short_name="fatigue",
            items=[
                InstrumentItem("FATIGUE1", "What was the severity of your fatigue at its worst?",
                               "fatigue", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
                InstrumentItem("FATIGUE2", "How much did fatigue interfere with your usual activities?",
                               "fatigue", ["Not at all", "A little bit", "Somewhat", "Quite a bit", "Very much"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Pain",
            short_name="pain",
            items=[
                InstrumentItem("PAIN1", "What was the severity of your pain at its worst?",
                               "pain", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
                InstrumentItem("PAIN2", "How much did pain interfere with your usual activities?",
                               "pain", ["Not at all", "A little bit", "Somewhat", "Quite a bit", "Very much"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Neuropathy",
            short_name="neuropathy",
            items=[
                InstrumentItem("NEURO1", "What was the severity of your numbness or tingling?",
                               "neuropathy", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Cognitive",
            short_name="cognitive",
            items=[
                InstrumentItem("COG1", "How often did you have difficulty concentrating?",
                               "cognitive", ["Never", "Rarely", "Occasionally", "Frequently", "Almost Constantly"]),
                InstrumentItem("COG2", "How often did you have difficulty remembering things?",
                               "cognitive", ["Never", "Rarely", "Occasionally", "Frequently", "Almost Constantly"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Anxiety",
            short_name="anxiety",
            items=[
                InstrumentItem("ANX1", "What was the severity of your anxiety at its worst?",
                               "anxiety", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
                InstrumentItem("ANX2", "How often did you feel anxious?",
                               "anxiety", ["Never", "Rarely", "Occasionally", "Frequently", "Almost Constantly"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Depression",
            short_name="depression",
            items=[
                InstrumentItem("DEP1", "What was the severity of your sad or unhappy feelings?",
                               "depression", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
                InstrumentItem("DEP2", "How often did you feel discouraged about the future?",
                               "depression", ["Never", "Rarely", "Occasionally", "Frequently", "Almost Constantly"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Lymphedema",
            short_name="lymphedema",
            items=[
                InstrumentItem("LYMPH1", "Did you have swelling in your arm(s) or leg(s)?",
                               "lymphedema", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Hot Flashes",
            short_name="hot_flashes",
            items=[
                InstrumentItem("HOT1", "What was the severity of your hot flashes?",
                               "hot_flashes", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
                InstrumentItem("HOT2", "How often did you have hot flashes?",
                               "hot_flashes", ["Never", "Rarely", "Occasionally", "Frequently", "Almost Constantly"]),
            ],
            higher_is_better=False,
        ),
        InstrumentDomain(
            name="Sexual Function",
            short_name="sexual",
            items=[
                InstrumentItem("SEX1", "What was the severity of decreased sexual interest?",
                               "sexual", ["None", "Mild", "Moderate", "Severe", "Very Severe"]),
            ],
            higher_is_better=False,
        ),
    ],
)


# ── SF-36 domain definitions (for cross-walk) ─────────────────────

SF36_SCHEMA = InstrumentSchema(
    name="sf36",
    version="2.0",
    description="SF-36 Health Survey — 8 domains, 36 items.",
    domains=[
        InstrumentDomain(name="Physical Functioning", short_name="PF"),
        InstrumentDomain(name="Role-Physical", short_name="RP"),
        InstrumentDomain(name="Bodily Pain", short_name="BP"),
        InstrumentDomain(name="General Health", short_name="GH"),
        InstrumentDomain(name="Vitality", short_name="VT"),
        InstrumentDomain(name="Social Functioning", short_name="SF"),
        InstrumentDomain(name="Role-Emotional", short_name="RE"),
        InstrumentDomain(name="Mental Health", short_name="MH"),
    ],
    total_items=36,
)


# ── Registry ───────────────────────────────────────────────────────

INSTRUMENT_REGISTRY: dict[str, InstrumentSchema] = {
    "promis_global": PROMIS_GLOBAL,
    "pro_ctcae": PRO_CTCAE_SURVIVORSHIP,
    "sf36": SF36_SCHEMA,
}
