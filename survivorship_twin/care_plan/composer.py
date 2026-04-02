"""
Living Survivorship Care Plan Composer.

Maps SurvivorshipTwin model outputs + patient state to a structured,
actionable, guideline-aligned care plan.  Interpretable mapping layer —
every recommendation is traceable to a model output + evidence.

Design follows NCI/ASCO/COG survivorship care plan templates, augmented
with digital-twin risk strata.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ─── Ontology ─────────────────────────────────────────────────────

class UrgencyLevel(str, Enum):
    ROUTINE   = "routine"        # standard follow-up window
    ELEVATED  = "elevated"       # shorten interval / add modality
    URGENT    = "urgent"         # immediate referral recommended

class RecommendationCategory(str, Enum):
    SURVEILLANCE     = "surveillance"
    SYMPTOM_MGMT     = "symptom_management"
    REHAB            = "rehabilitation"
    PSYCHOSOCIAL     = "psychosocial"
    LIFESTYLE        = "lifestyle"
    REFERRAL         = "referral"
    FINANCIAL        = "financial_navigation"
    RETURN_TO_WORK   = "return_to_work"
    FERTILITY        = "fertility"
    SCREENING        = "secondary_prevention"

class EvidenceSource(str, Enum):
    MODEL_PRED       = "model_prediction"
    ASCO_GUIDELINE   = "asco_guideline"
    NCCN_GUIDELINE   = "nccn_guideline"
    COG_GUIDELINE    = "cog_guideline"
    NCI_SCP          = "nci_scp_template"
    PRO_SCORE        = "patient_reported_outcome"


# ─── Data Structures ──────────────────────────────────────────────

@dataclass
class Evidence:
    source: EvidenceSource
    detail: str
    strength: float = 1.0          # 0–1 confidence / grade

@dataclass
class Recommendation:
    category: RecommendationCategory
    title: str
    body: str
    urgency: UrgencyLevel
    evidence: list[Evidence] = field(default_factory=list)
    interval_months: Optional[int] = None     # recommended follow-up cadence
    referral_specialty: Optional[str] = None   # if category == REFERRAL

@dataclass
class SurveillanceScheduleItem:
    modality: str              # e.g. "mammogram", "CBC", "MRI"
    interval_months: int
    start_month_post_treatment: int = 0
    end_month_post_treatment: Optional[int] = None
    urgency: UrgencyLevel = UrgencyLevel.ROUTINE
    notes: str = ""

@dataclass
class CarePlanDocument:
    patient_id: str
    generated_at: datetime.datetime
    cancer_summary: str
    treatment_summary: str

    recurrence_risk_tier: str                # low / intermediate / high
    recurrence_5yr_prob: float
    surveillance_schedule: list[SurveillanceScheduleItem]
    recommendations: list[Recommendation]

    model_version: str = ""


# ═══════════════════════════════════════════════════════════════════
# Rule Engine — guideline-aligned thresholds
# ═══════════════════════════════════════════════════════════════════

# ASCO/NCCN breast-specific surveillance defaults (post-treatment)
_BREAST_SURVEILLANCE_BASELINE: list[SurveillanceScheduleItem] = [
    SurveillanceScheduleItem("history_and_physical", 6, 0, 60),
    SurveillanceScheduleItem("history_and_physical", 12, 60, None),
    SurveillanceScheduleItem("mammogram", 12, 0, None),
    SurveillanceScheduleItem("bone_density_scan", 24, 0, None,
                              notes="if aromatase inhibitor exposure"),
]


def _risk_tier(prob_5yr: float) -> str:
    if prob_5yr < 0.10:
        return "low"
    if prob_5yr < 0.25:
        return "intermediate"
    return "high"


# ═══════════════════════════════════════════════════════════════════
# Composer
# ═══════════════════════════════════════════════════════════════════

class CarePlanComposer:
    """
    Maps model predictions → structured, evidence-linked care-plan document.
    """

    def compose(
        self,
        patient_id: str,
        model_outputs: dict,
        patient_context: dict,
    ) -> CarePlanDocument:
        """
        Args:
            patient_id: unique patient key
            model_outputs: dict with keys matching prediction heads:
                recurrence  – dict(risk_score, survival_curve, subtype_risks)
                late_effects – dict(domain → {grade, probs})
                qol         – dict(domain → trajectory)
                functional  – dict(adl_score, rtw_prob, financial_toxicity)
                care_plan   – dict(priority_flags: Tensor[12])
            patient_context: basic clinical & demographic info (age, cancer_site,
                              treatment_exposure, months_since_treatment, etc.)
        """
        recs: list[Recommendation] = []
        schedule: list[SurveillanceScheduleItem] = []

        recurrence = model_outputs.get("recurrence", {})
        late_effects = model_outputs.get("late_effects", {})
        qol = model_outputs.get("qol", {})
        func = model_outputs.get("functional", {})
        cp_flags = model_outputs.get("care_plan", {})

        prob_5yr = recurrence.get("survival_5yr_risk", 0.1)
        tier = _risk_tier(prob_5yr)

        # ── Surveillance schedule ──
        schedule = self._build_surveillance(
            tier, patient_context, recurrence
        )

        # ── Recurrence recommendations ──
        recs.extend(self._recurrence_recs(tier, recurrence))

        # ── Late-effect symptom management ──
        recs.extend(self._late_effect_recs(late_effects))

        # ── QoL trajectory concerns ──
        recs.extend(self._qol_recs(qol))

        # ── Functional / financial ──
        recs.extend(self._functional_recs(func, patient_context))

        # ── Care-plan flag → recommendation mapping ──
        recs.extend(self._flag_recs(cp_flags))

        return CarePlanDocument(
            patient_id=patient_id,
            generated_at=datetime.datetime.now(datetime.timezone.utc),
            cancer_summary=patient_context.get("cancer_summary", ""),
            treatment_summary=patient_context.get("treatment_summary", ""),
            recurrence_risk_tier=tier,
            recurrence_5yr_prob=prob_5yr,
            surveillance_schedule=schedule,
            recommendations=recs,
        )

    # ── internal helpers ──

    def _build_surveillance(
        self, tier: str, ctx: dict, recurrence: dict
    ) -> list[SurveillanceScheduleItem]:
        """Adjust baseline ASCO surveillance by risk tier."""
        schedule = list(_BREAST_SURVEILLANCE_BASELINE)

        if tier == "high":
            # Shorten H&P from q6m to q3m for first 2 years
            schedule.append(SurveillanceScheduleItem(
                "history_and_physical", 3, 0, 24,
                urgency=UrgencyLevel.ELEVATED,
                notes="High recurrence risk → intensified follow-up",
            ))
            # Add breast MRI
            schedule.append(SurveillanceScheduleItem(
                "breast_mri", 12, 0, None,
                urgency=UrgencyLevel.ELEVATED,
                notes="Annual MRI for high-risk survivors",
            ))

        if tier == "intermediate":
            schedule.append(SurveillanceScheduleItem(
                "history_and_physical", 4, 0, 36,
                urgency=UrgencyLevel.ROUTINE,
                notes="Intermediate risk → every 4 months for 3 yrs",
            ))

        # Remote subtype risk: if distant recurrence probability is
        # notably higher, recommend cross-sectional imaging
        distant_risk = recurrence.get("subtype_risks", {}).get("distant", 0)
        if distant_risk > 0.15:
            schedule.append(SurveillanceScheduleItem(
                "ct_chest_abdomen", 12, 0, 60,
                urgency=UrgencyLevel.ELEVATED,
                notes="Elevated distant recurrence risk → annual CT",
            ))

        return schedule

    def _recurrence_recs(
        self, tier: str, recurrence: dict
    ) -> list[Recommendation]:
        recs = []
        urgency = {
            "low": UrgencyLevel.ROUTINE,
            "intermediate": UrgencyLevel.ELEVATED,
            "high": UrgencyLevel.URGENT,
        }[tier]

        recs.append(Recommendation(
            category=RecommendationCategory.SURVEILLANCE,
            title=f"Recurrence risk: {tier.upper()}",
            body=(
                f"Estimated 5-year recurrence probability: "
                f"{recurrence.get('survival_5yr_risk', 0):.1%}.  "
                f"Follow intensified surveillance schedule."
            ),
            urgency=urgency,
            evidence=[
                Evidence(EvidenceSource.MODEL_PRED, "Digital-twin recurrence head"),
                Evidence(EvidenceSource.ASCO_GUIDELINE, "ASCO breast surveillance 2023"),
            ],
        ))
        return recs

    def _late_effect_recs(self, late_effects: dict) -> list[Recommendation]:
        recs = []
        domain_specialties = {
            "cardiac": "cardio-oncology",
            "endocrine": "endocrinology",
            "neuropathy": "neurology",
            "fatigue": "rehabilitation medicine",
            "cognitive": "neuropsychology",
            "bone": "endocrinology",
            "lymphedema": "physical therapy",
            "sexual": "gynecology/sexual health",
        }

        for domain, preds in late_effects.items():
            grade = preds.get("grade", 0)
            if grade >= 2:
                urgency = UrgencyLevel.URGENT if grade >= 3 else UrgencyLevel.ELEVATED
                specialty = domain_specialties.get(domain)
                recs.append(Recommendation(
                    category=RecommendationCategory.SYMPTOM_MGMT,
                    title=f"{domain.title()} late effect — Grade {grade}",
                    body=(
                        f"Predicted CTCAE grade {grade} {domain} toxicity.  "
                        f"Recommend specialist evaluation."
                    ),
                    urgency=urgency,
                    referral_specialty=specialty,
                    evidence=[
                        Evidence(EvidenceSource.MODEL_PRED,
                                 f"Late-effects head – {domain} ordinal classifier"),
                        Evidence(EvidenceSource.NCCN_GUIDELINE,
                                 "NCCN survivorship: management of late effects"),
                    ],
                ))
        return recs

    def _qol_recs(self, qol: dict) -> list[Recommendation]:
        recs = []
        for domain, trajectory in qol.items():
            if trajectory is None:
                continue
            # Flag if predicted QoL drops >10 T-score points below baseline
            if hasattr(trajectory, "__len__") and len(trajectory) >= 2:
                import numpy as np
                arr = np.asarray(trajectory)
                decline = arr[0] - arr[-1] if not np.isnan(arr[-1]) else 0
                if decline > 10:
                    recs.append(Recommendation(
                        category=RecommendationCategory.PSYCHOSOCIAL,
                        title=f"Declining {domain} QoL trajectory",
                        body=(
                            f"Predicted {decline:.0f}-point decline in {domain} "
                            f"quality of life.  Consider proactive intervention."
                        ),
                        urgency=UrgencyLevel.ELEVATED,
                        evidence=[
                            Evidence(EvidenceSource.MODEL_PRED,
                                     f"QoL trajectory head – {domain}"),
                        ],
                    ))
        return recs

    def _functional_recs(
        self, func: dict, ctx: dict
    ) -> list[Recommendation]:
        recs = []

        if func.get("financial_toxicity", 0) > 0.6:
            recs.append(Recommendation(
                category=RecommendationCategory.FINANCIAL,
                title="High financial toxicity risk",
                body=(
                    "Model predicts elevated risk of cancer-related financial "
                    "hardship.  Refer to financial navigation / social work."
                ),
                urgency=UrgencyLevel.ELEVATED,
                referral_specialty="financial navigation / social work",
                evidence=[
                    Evidence(EvidenceSource.MODEL_PRED, "Functional head – financial"),
                    Evidence(EvidenceSource.NCI_SCP, "NCI SCP template – practical concerns"),
                ],
            ))

        if func.get("rtw_prob", 1.0) < 0.5:
            recs.append(Recommendation(
                category=RecommendationCategory.RETURN_TO_WORK,
                title="Return-to-work support",
                body=(
                    "Predicted <50% probability of full return to work.  "
                    "Consider vocational rehabilitation referral."
                ),
                urgency=UrgencyLevel.ELEVATED,
                referral_specialty="vocational rehabilitation",
                evidence=[
                    Evidence(EvidenceSource.MODEL_PRED, "Functional head – RTW classifier"),
                ],
            ))

        if func.get("adl_score", 1.0) < 0.7:
            recs.append(Recommendation(
                category=RecommendationCategory.REHAB,
                title="ADL rehabilitation",
                body=(
                    "Predicted ADL limitation score indicates functional "
                    "impairment.  Recommend occupational therapy evaluation."
                ),
                urgency=UrgencyLevel.ELEVATED,
                referral_specialty="occupational therapy",
                evidence=[
                    Evidence(EvidenceSource.MODEL_PRED, "Functional head – ADL score"),
                ],
            ))

        return recs

    def _flag_recs(self, cp_flags: dict) -> list[Recommendation]:
        """Map the 12 binary care-plan priority flags → recommendations."""
        FLAG_MAP = {
            0:  ("Intensive surveillance protocol", RecommendationCategory.SURVEILLANCE),
            1:  ("Cardio-oncology referral", RecommendationCategory.REFERRAL),
            2:  ("Endocrine management consult", RecommendationCategory.REFERRAL),
            3:  ("Neuropathy intervention", RecommendationCategory.SYMPTOM_MGMT),
            4:  ("Fatigue management program", RecommendationCategory.REHAB),
            5:  ("Cognitive rehabilitation", RecommendationCategory.REHAB),
            6:  ("Bone health intervention", RecommendationCategory.SCREENING),
            7:  ("Lymphedema prevention/treatment", RecommendationCategory.REHAB),
            8:  ("Psychosocial support referral", RecommendationCategory.PSYCHOSOCIAL),
            9:  ("Lifestyle / exercise program", RecommendationCategory.LIFESTYLE),
            10: ("Financial navigation referral", RecommendationCategory.FINANCIAL),
            11: ("Fertility preservation consult", RecommendationCategory.FERTILITY),
        }

        recs = []
        flags = cp_flags.get("priority_flags", [])
        if hasattr(flags, "tolist"):
            flags = flags.tolist()

        for idx, prob in enumerate(flags):
            if prob > 0.5 and idx in FLAG_MAP:
                title, cat = FLAG_MAP[idx]
                recs.append(Recommendation(
                    category=cat,
                    title=title,
                    body=f"Model priority flag #{idx} activated (p={prob:.2f}).",
                    urgency=UrgencyLevel.ELEVATED if prob > 0.75 else UrgencyLevel.ROUTINE,
                    evidence=[
                        Evidence(EvidenceSource.MODEL_PRED, f"Care-plan head flag #{idx}"),
                    ],
                ))

        return recs


# ═══════════════════════════════════════════════════════════════════
# Export Renderers
# ═══════════════════════════════════════════════════════════════════

def render_care_plan_markdown(doc: CarePlanDocument) -> str:
    """Render a CarePlanDocument as a Markdown report."""
    lines = [
        f"# Survivorship Care Plan",
        f"**Patient**: {doc.patient_id}",
        f"**Generated**: {doc.generated_at:%Y-%m-%d %H:%M UTC}",
        "",
        "## Cancer and Treatment Summary",
        doc.cancer_summary or "_Not available._",
        "",
        doc.treatment_summary or "",
        "",
        "## Recurrence Risk Assessment",
        f"- **Risk tier**: {doc.recurrence_risk_tier.upper()}",
        f"- **5-year probability**: {doc.recurrence_5yr_prob:.1%}",
        "",
        "## Surveillance Schedule",
        "",
        "| Modality | Interval | Period | Notes |",
        "|----------|----------|--------|-------|",
    ]
    for s in doc.surveillance_schedule:
        end = f"→ month {s.end_month_post_treatment}" if s.end_month_post_treatment else "ongoing"
        lines.append(
            f"| {s.modality} | q{s.interval_months}m | "
            f"month {s.start_month_post_treatment} {end} | {s.notes} |"
        )

    lines.extend(["", "## Recommendations", ""])

    for r in doc.recommendations:
        icon = {"routine": "🟢", "elevated": "🟡", "urgent": "🔴"}[r.urgency.value]
        lines.append(f"### {icon} {r.title}")
        lines.append(f"*Category: {r.category.value}*")
        lines.append("")
        lines.append(r.body)
        if r.referral_specialty:
            lines.append(f"\n**Referral → {r.referral_specialty}**")
        if r.evidence:
            lines.append("\n**Evidence:**")
            for e in r.evidence:
                lines.append(f"- [{e.source.value}] {e.detail}")
        lines.append("")

    return "\n".join(lines)


def render_care_plan_dict(doc: CarePlanDocument) -> dict:
    """Render a CarePlanDocument as a JSON-serializable dict (for API / UI)."""
    return {
        "patient_id": doc.patient_id,
        "generated_at": doc.generated_at.isoformat(),
        "cancer_summary": doc.cancer_summary,
        "treatment_summary": doc.treatment_summary,
        "recurrence_risk_tier": doc.recurrence_risk_tier,
        "recurrence_5yr_prob": doc.recurrence_5yr_prob,
        "surveillance_schedule": [
            {
                "modality": s.modality,
                "interval_months": s.interval_months,
                "start_month": s.start_month_post_treatment,
                "end_month": s.end_month_post_treatment,
                "urgency": s.urgency.value,
                "notes": s.notes,
            }
            for s in doc.surveillance_schedule
        ],
        "recommendations": [
            {
                "category": r.category.value,
                "title": r.title,
                "body": r.body,
                "urgency": r.urgency.value,
                "referral_specialty": r.referral_specialty,
                "evidence": [
                    {"source": e.source.value, "detail": e.detail, "strength": e.strength}
                    for e in r.evidence
                ],
            }
            for r in doc.recommendations
        ],
    }
