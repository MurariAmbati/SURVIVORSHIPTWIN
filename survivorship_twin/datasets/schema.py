"""Common survivor-state ontology shared across all cohorts and models."""

from __future__ import annotations

from datetime import date
from enum import IntEnum, auto
from typing import Optional

from pydantic import BaseModel, Field


# ── Enumerations ───────────────────────────────────────────────────

class CancerSite(IntEnum):
    BREAST = 0
    LUNG = auto()
    COLORECTAL = auto()
    PROSTATE = auto()
    MELANOMA = auto()
    HEMATOLOGIC = auto()
    GYN = auto()
    GU = auto()
    HEAD_NECK = auto()
    OTHER = auto()


class BreastSubtype(IntEnum):
    HR_POS_HER2_NEG = 0
    HR_POS_HER2_POS = auto()
    HR_NEG_HER2_POS = auto()
    TRIPLE_NEGATIVE = auto()
    INFLAMMATORY = auto()
    UNKNOWN = auto()


class RecurrenceType(IntEnum):
    NONE = 0
    LOCAL = auto()
    REGIONAL = auto()
    DISTANT = auto()


class SeverityGrade(IntEnum):
    """CTCAE-aligned 0-4 grading."""
    NONE = 0
    MILD = 1
    MODERATE = 2
    SEVERE = 3
    LIFE_THREATENING = 4


# ── Core Data Models ──────────────────────────────────────────────

class DiseaseState(BaseModel):
    """Tumor and disease characteristics at diagnosis / surgery."""
    cancer_site: CancerSite = CancerSite.BREAST
    stage_ajcc: Optional[str] = None          # e.g. "IIA"
    stage_numeric: Optional[int] = None       # 0-4
    grade: Optional[int] = None               # 1-3
    tumor_size_mm: Optional[float] = None
    nodes_positive: Optional[int] = None
    nodes_examined: Optional[int] = None
    subtype: Optional[BreastSubtype] = None
    er_status: Optional[str] = None       # "positive" / "negative"
    pr_status: Optional[str] = None        # "positive" / "negative"
    her2_status: Optional[str] = None      # "positive" / "negative"
    ki67_percent: Optional[float] = None
    histology: Optional[str] = None
    genomic_risk_score: Optional[float] = None   # e.g. Oncotype DX
    gene_expression: Optional[list[float]] = None
    protein_features: Optional[list[float]] = None


class TreatmentEvent(BaseModel):
    """A single treatment modality with timing."""
    modality: str                               # surgery, chemo, radiation, endocrine, anti_her2, immunotherapy
    subtype: Optional[str] = None               # e.g. "lumpectomy", "AC-T", "trastuzumab"
    start_day: Optional[int] = None             # days from diagnosis
    end_day: Optional[int] = None
    dose_intensity: Optional[float] = None      # relative dose intensity 0-1
    neoadjuvant: bool = False
    completed: bool = True


class TreatmentExposure(BaseModel):
    """Full treatment history for a patient."""
    events: list[TreatmentEvent] = Field(default_factory=list)
    surgery_type: Optional[str] = None
    chemotherapy_received: bool = False
    radiation_received: bool = False
    endocrine_therapy_received: bool = False
    anti_her2_received: bool = False
    immunotherapy_received: bool = False
    treatment_end_day: Optional[int] = None     # days from diagnosis


class PROutcome(BaseModel):
    """A single patient-reported outcome measurement at a timepoint."""
    instrument: str                              # sf36, vr12, promis_global, pro_ctcae, etc.
    domain: Optional[str] = None                 # physical, mental, social, symptom-specific
    timepoint_day: int                           # days from treatment end
    raw_score: Optional[float] = None
    t_score: Optional[float] = None              # PROMIS T-score if applicable
    item_responses: Optional[list[float]] = None # individual item-level responses


class SurvivorExperience(BaseModel):
    """Longitudinal survivor-reported and care-experience data."""
    pro_measurements: list[PROutcome] = Field(default_factory=list)
    # ADL and functional
    adl_score: Optional[float] = None
    iadl_score: Optional[float] = None
    # Social
    social_support_score: Optional[float] = None
    marital_status: Optional[str] = None
    # Work and financial
    employment_status: Optional[str] = None
    returned_to_work: Optional[bool] = None
    days_to_return_work: Optional[int] = None
    financial_toxicity_score: Optional[float] = None
    # Care experience
    care_satisfaction_score: Optional[float] = None
    physician_communication_score: Optional[float] = None
    access_timeliness_score: Optional[float] = None
    has_survivorship_care_plan: Optional[bool] = None
    follow_up_provider: Optional[str] = None     # oncology, primary_care, shared


class RecurrenceOutcome(BaseModel):
    """Recurrence event and timing data."""
    recurrence_type: RecurrenceType = RecurrenceType.NONE
    days_to_local_recurrence: Optional[int] = None
    days_to_regional_recurrence: Optional[int] = None
    days_to_distant_recurrence: Optional[int] = None
    days_to_last_recurrence_free: Optional[int] = None
    censored: bool = True                        # True = no event observed


class LateEffectProfile(BaseModel):
    """Observed late and long-term effects after treatment."""
    cardiotoxicity: SeverityGrade = SeverityGrade.NONE
    bone_loss: SeverityGrade = SeverityGrade.NONE
    lymphedema: SeverityGrade = SeverityGrade.NONE
    neuropathy_pain: SeverityGrade = SeverityGrade.NONE
    endocrine_sexual: SeverityGrade = SeverityGrade.NONE
    cognitive: SeverityGrade = SeverityGrade.NONE
    fatigue: SeverityGrade = SeverityGrade.NONE
    mood_anxiety: SeverityGrade = SeverityGrade.NONE


class QualityOfLifeSnapshot(BaseModel):
    """Quality-of-life at a single timepoint."""
    timepoint_day: int
    physical_score: Optional[float] = None
    mental_score: Optional[float] = None
    social_score: Optional[float] = None
    global_health_score: Optional[float] = None


class ImagingData(BaseModel):
    """Pointers to imaging modalities for the CV branch."""
    mri_path: Optional[str] = None
    mri_sequence_info: Optional[dict] = None
    histopathology_path: Optional[str] = None
    histopathology_magnification: Optional[int] = None


# ── Unified Survivor Record ──────────────────────────────────────

class SurvivorRecord(BaseModel):
    """
    The unified patient record in the SurvivorshipTwin ontology.
    Every cohort loader maps its raw data into this schema.
    """
    patient_id: str
    cohort_source: str                           # duke, tcga, lilac, seer_mhos, etc.
    # Demographics
    age_at_diagnosis: Optional[int] = None
    sex: Optional[str] = None
    race_ethnicity: Optional[str] = None
    bmi: Optional[float] = None
    menopausal_status: Optional[str] = None
    # Core components
    disease: DiseaseState = Field(default_factory=DiseaseState)
    treatment: TreatmentExposure = Field(default_factory=TreatmentExposure)
    experience: SurvivorExperience = Field(default_factory=SurvivorExperience)
    imaging: ImagingData = Field(default_factory=ImagingData)
    # Outcomes
    recurrence: RecurrenceOutcome = Field(default_factory=RecurrenceOutcome)
    late_effects: LateEffectProfile = Field(default_factory=LateEffectProfile)
    qol_trajectory: list[QualityOfLifeSnapshot] = Field(default_factory=list)
    # Follow-up
    vital_status: Optional[str] = None           # alive, deceased
    days_to_last_follow_up: Optional[int] = None
    days_to_death: Optional[int] = None
    cause_of_death: Optional[str] = None
    lost_to_follow_up: bool = False
