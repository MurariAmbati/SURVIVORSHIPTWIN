"""
Synthetic / demo data generator for development and testing.

Generates realistic-looking SurvivorRecords without real patient data,
enabling end-to-end pipeline testing and demo deployment.
"""

from __future__ import annotations

import random

import numpy as np

from survivorship_twin.datasets.schema import (
    BreastSubtype,
    CancerSite,
    DiseaseState,
    ImagingData,
    LateEffectProfile,
    PROutcome,
    QualityOfLifeSnapshot,
    RecurrenceOutcome,
    RecurrenceType,
    SeverityGrade,
    SurvivorExperience,
    SurvivorRecord,
    TreatmentEvent,
    TreatmentExposure,
)


def generate_synthetic_cohort(
    n: int = 200,
    seed: int = 42,
    cancer_site: CancerSite = CancerSite.BREAST,
) -> list[SurvivorRecord]:
    """Generate n synthetic SurvivorRecords for testing."""
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    records = []
    for i in range(n):
        # Demographics
        age = rng.randint(30, 80)
        stage = rng.choices([1, 2, 3, 4], weights=[0.3, 0.35, 0.25, 0.1])[0]
        grade = rng.choices([1, 2, 3], weights=[0.2, 0.5, 0.3])[0]
        er_bool = rng.random() > 0.25
        pr_bool = er_bool and rng.random() > 0.3
        her2_bool = rng.random() > 0.75
        er = "positive" if er_bool else "negative"
        pr = "positive" if pr_bool else "negative"
        her2 = "positive" if her2_bool else "negative"

        # Subtype
        hr_pos = er_bool or pr_bool
        if hr_pos and her2_bool:
            subtype = BreastSubtype.HR_POS_HER2_POS
        elif hr_pos:
            subtype = BreastSubtype.HR_POS_HER2_NEG
        elif her2_bool:
            subtype = BreastSubtype.HR_NEG_HER2_POS
        else:
            subtype = BreastSubtype.TRIPLE_NEGATIVE

        disease = DiseaseState(
            cancer_site=cancer_site,
            stage_numeric=stage,
            stage_ajcc=["I", "II", "III", "IV"][stage - 1],
            grade=grade,
            tumor_size_mm=rng.uniform(5, 80),
            nodes_positive=rng.randint(0, stage * 4),
            nodes_examined=rng.randint(5, 25),
            subtype=subtype,
            er_status=er,
            pr_status=pr,
            her2_status=her2,
            ki67_percent=rng.uniform(5, 80),
            genomic_risk_score=rng.uniform(0, 100) if er_bool else None,
        )

        # Treatment
        events = [TreatmentEvent(modality="surgery", subtype=rng.choice(["lumpectomy", "mastectomy"]))]
        chemo = stage >= 2 or subtype == BreastSubtype.TRIPLE_NEGATIVE or rng.random() > 0.4
        if chemo:
            events.append(TreatmentEvent(
                modality="chemo",
                subtype=rng.choice(["AC-T", "TC", "CMF"]),
                start_day=rng.randint(14, 60),
                end_day=rng.randint(120, 200),
                neoadjuvant=rng.random() > 0.6,
            ))
        radiation = rng.random() > 0.3
        if radiation:
            events.append(TreatmentEvent(modality="radiation", start_day=rng.randint(180, 250)))
        endocrine = er_bool and rng.random() > 0.1
        if endocrine:
            events.append(TreatmentEvent(modality="endocrine", start_day=rng.randint(200, 300)))
        anti_her2_rx = her2_bool and rng.random() > 0.15
        if anti_her2_rx:
            events.append(TreatmentEvent(modality="anti_her2", subtype="trastuzumab"))

        treatment = TreatmentExposure(
            events=events,
            surgery_type=events[0].subtype,
            chemotherapy_received=chemo,
            radiation_received=radiation,
            endocrine_therapy_received=endocrine,
            anti_her2_received=anti_her2_rx,
            treatment_end_day=rng.randint(200, 400),
        )

        # Recurrence — higher risk for higher stage / TNBC
        recur_prob = 0.05 + stage * 0.08 + (0.15 if subtype == BreastSubtype.TRIPLE_NEGATIVE else 0)
        has_recurrence = rng.random() < recur_prob
        if has_recurrence:
            rtype = rng.choices(
                [RecurrenceType.LOCAL, RecurrenceType.REGIONAL, RecurrenceType.DISTANT],
                weights=[0.4, 0.15, 0.45],
            )[0]
            days_recur = rng.randint(180, 2000)
        else:
            rtype = RecurrenceType.NONE
            days_recur = None

        recurrence = RecurrenceOutcome(
            recurrence_type=rtype,
            days_to_local_recurrence=days_recur if rtype == RecurrenceType.LOCAL else None,
            days_to_distant_recurrence=days_recur if rtype == RecurrenceType.DISTANT else None,
            days_to_last_recurrence_free=rng.randint(1000, 3000) if not has_recurrence else days_recur,
            censored=not has_recurrence,
        )

        # Late effects (correlate with treatment)
        def _grade(base_prob: float) -> SeverityGrade:
            if rng.random() > base_prob:
                return SeverityGrade.NONE
            return SeverityGrade(rng.randint(1, 3))

        late_effects = LateEffectProfile(
            cardiotoxicity=_grade(0.15 + 0.2 * chemo),
            bone_loss=_grade(0.1 + 0.15 * endocrine),
            lymphedema=_grade(0.2 if disease.nodes_positive and disease.nodes_positive > 3 else 0.05),
            neuropathy_pain=_grade(0.1 + 0.2 * chemo),
            endocrine_sexual=_grade(0.15 + 0.2 * endocrine),
            cognitive=_grade(0.1 + 0.15 * chemo),
            fatigue=_grade(0.3),
            mood_anxiety=_grade(0.25),
        )

        # QoL trajectory (recovery curve with noise)
        qol_traj = []
        for day in [0, 90, 365, 730, 1825]:
            recovery = min(1.0, day / 1000.0)  # slow recovery
            base_phys = 30 + 20 * recovery + np_rng.normal(0, 5)
            base_ment = 35 + 15 * recovery + np_rng.normal(0, 5)
            base_soc = 30 + 20 * recovery + np_rng.normal(0, 5)
            # Late effects drag QoL down
            drag = sum(int(v) for v in [
                late_effects.fatigue, late_effects.mood_anxiety, late_effects.neuropathy_pain
            ]) * 2
            qol_traj.append(QualityOfLifeSnapshot(
                timepoint_day=day,
                physical_score=max(10, base_phys - drag),
                mental_score=max(10, base_ment - drag * 0.8),
                social_score=max(10, base_soc - drag * 0.5),
            ))

        # PRO measurements
        pro_measurements = []
        for day in [0, 90, 365, 730]:
            pro_measurements.append(PROutcome(
                instrument="promis_global",
                domain="global",
                timepoint_day=day,
                t_score=50 + np_rng.normal(0, 10),
                raw_score=rng.uniform(20, 80),
            ))

        experience = SurvivorExperience(
            pro_measurements=pro_measurements,
            adl_score=rng.uniform(0.7, 1.0),
            social_support_score=rng.uniform(0.3, 1.0),
            employment_status=rng.choice(["employed", "retired", "unemployed", "disabled"]),
            returned_to_work=rng.random() > 0.3 if age < 65 else None,
            financial_toxicity_score=rng.uniform(0, 1),
        )

        records.append(SurvivorRecord(
            patient_id=f"SYN-{i:05d}",
            cohort_source="synthetic",
            age_at_diagnosis=age,
            sex="F",
            race_ethnicity=rng.choice(["White", "Black", "Hispanic", "Asian", "Other"]),
            bmi=rng.uniform(18, 40),
            disease=disease,
            treatment=treatment,
            experience=experience,
            recurrence=recurrence,
            late_effects=late_effects,
            qol_trajectory=qol_traj,
            days_to_last_follow_up=rng.randint(1000, 3000),
            vital_status="alive" if rng.random() > 0.05 else "deceased",
        ))

    return records
