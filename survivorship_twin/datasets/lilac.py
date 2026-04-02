"""
WHI LILAC survivorship cohort loader.

Loads 7,751 survivors (including 4,173 breast cancer) with baseline treatment,
symptoms after treatment completion, quality of life, annual follow-up, and
social support variables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from survivorship_twin.datasets.base_loader import CohortLoader
from survivorship_twin.datasets.schema import (
    CancerSite,
    DiseaseState,
    PROutcome,
    QualityOfLifeSnapshot,
    SurvivorExperience,
    SurvivorRecord,
    TreatmentEvent,
    TreatmentExposure,
)


class LILACLoader(CohortLoader):
    """Loader for the WHI LILAC survivorship study."""

    cohort_name = "lilac"

    def _load_raw(self) -> pd.DataFrame:
        candidates = list(self.root_dir.glob("*.csv")) + list(self.root_dir.glob("*.sas7bdat"))
        if not candidates:
            raise FileNotFoundError(f"No data files in {self.root_dir}")
        fpath = candidates[0]
        if fpath.suffix == ".sas7bdat":
            return pd.read_sas(fpath, format="sas7bdat")
        return pd.read_csv(fpath)

    def _extract_annual_qol(self, row: pd.Series) -> list[QualityOfLifeSnapshot]:
        """Extract baseline + annual follow-up QoL."""
        snapshots = []
        # Convention: baseline cols = qol_baseline_*, y1 = qol_y1_*, etc.
        for year in range(6):  # up to 5 annual follow-ups
            prefix = "qol_baseline" if year == 0 else f"qol_y{year}"
            day = year * 365

            phys = self.safe_float(row.get(f"{prefix}_physical"))
            ment = self.safe_float(row.get(f"{prefix}_mental"))
            soc = self.safe_float(row.get(f"{prefix}_social"))
            glob = self.safe_float(row.get(f"{prefix}_global"))

            if any(v is not None for v in [phys, ment, soc, glob]):
                snapshots.append(QualityOfLifeSnapshot(
                    timepoint_day=day,
                    physical_score=phys,
                    mental_score=ment,
                    social_score=soc,
                    global_health_score=glob,
                ))
        return snapshots

    def _extract_symptoms_pro(self, row: pd.Series) -> list[PROutcome]:
        """Extract symptom burden from LILAC survey columns."""
        measurements = []
        symptom_domains = [
            "fatigue", "pain", "neuropathy", "cognitive",
            "hot_flashes", "sleep", "anxiety", "depression"
        ]
        for year in range(6):
            prefix = "sym_baseline" if year == 0 else f"sym_y{year}"
            day = year * 365
            items = []
            for dom in symptom_domains:
                v = self.safe_float(row.get(f"{prefix}_{dom}"))
                if v is not None:
                    items.append(v)
            if items:
                measurements.append(PROutcome(
                    instrument="lilac_symptom_survey",
                    domain="symptoms",
                    timepoint_day=day,
                    item_responses=items,
                    raw_score=sum(items) / len(items),
                ))
        return measurements

    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        pid = str(row.get("participant_id", row.get("whi_id", row.name)))

        cancer_type = str(row.get("cancer_type", "breast")).lower()
        if "breast" in cancer_type:
            site = CancerSite.BREAST
        elif "colorectal" in cancer_type or "colon" in cancer_type:
            site = CancerSite.COLORECTAL
        elif "lung" in cancer_type:
            site = CancerSite.LUNG
        else:
            site = CancerSite.OTHER

        disease = DiseaseState(cancer_site=site)

        # Treatment from LILAC baseline survey
        events = []
        if self.safe_bool(row.get("had_surgery")):
            events.append(TreatmentEvent(modality="surgery", completed=True))
        if self.safe_bool(row.get("had_chemotherapy")):
            events.append(TreatmentEvent(modality="chemo", completed=True))
        if self.safe_bool(row.get("had_radiation")):
            events.append(TreatmentEvent(modality="radiation", completed=True))
        if self.safe_bool(row.get("had_endocrine_therapy")):
            events.append(TreatmentEvent(modality="endocrine", completed=True))

        treatment = TreatmentExposure(
            events=events,
            chemotherapy_received=self.safe_bool(row.get("had_chemotherapy"), False),
            radiation_received=self.safe_bool(row.get("had_radiation"), False),
            endocrine_therapy_received=self.safe_bool(row.get("had_endocrine_therapy"), False),
        )

        experience = SurvivorExperience(
            pro_measurements=self._extract_symptoms_pro(row),
            social_support_score=self.safe_float(row.get("social_support_score")),
            marital_status=str(row.get("marital_status", "")) or None,
        )

        return SurvivorRecord(
            patient_id=pid,
            cohort_source="lilac",
            age_at_diagnosis=self.safe_int(row.get("age_at_diagnosis")),
            sex="F",  # WHI is a women's health study
            race_ethnicity=str(row.get("race_ethnicity", "")) or None,
            bmi=self.safe_float(row.get("bmi")),
            disease=disease,
            treatment=treatment,
            experience=experience,
            qol_trajectory=self._extract_annual_qol(row),
        )
