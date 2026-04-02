"""
Duke Breast Cancer MRI dataset loader.

Maps the Duke dataset (922 patients, biopsy-confirmed invasive breast cancer)
into the SurvivorshipTwin ontology.  Key variables: demographics, clinical,
pathology, treatment, outcome (recurrence events + days), and genomic data.

Reference: Saha et al., Duke Breast Cancer MRI dataset.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from survivorship_twin.datasets.base_loader import CohortLoader
from survivorship_twin.datasets.schema import (
    BreastSubtype,
    CancerSite,
    DiseaseState,
    ImagingData,
    RecurrenceOutcome,
    RecurrenceType,
    SurvivorRecord,
    TreatmentEvent,
    TreatmentExposure,
)


class DukeBreastLoader(CohortLoader):
    """Loader for the Duke Breast Cancer MRI cohort."""

    cohort_name = "duke"

    # Expected column mapping — adjust to match actual Duke CSV/TSV headers
    COL_MAP = {
        "patient_id": "Patient_ID",
        "age": "Age_at_Diagnosis",
        "race": "Race",
        "er": "ER_Status",
        "pr": "PR_Status",
        "her2": "HER2_Status",
        "stage": "Clinical_Stage",
        "grade": "Tumor_Grade",
        "tumor_size": "Tumor_Size_mm",
        "nodes_pos": "Nodes_Positive",
        "nodes_exam": "Nodes_Examined",
        "histology": "Histology",
        "surgery": "Surgery_Type",
        "chemo": "Chemotherapy",
        "radiation": "Radiation",
        "endocrine": "Endocrine_Therapy",
        "anti_her2": "Anti_HER2_Therapy",
        "neoadjuvant": "Neoadjuvant",
        "oncotype": "Oncotype_DX_Score",
        "recurrence_local": "Local_Recurrence",
        "recurrence_distant": "Distant_Recurrence",
        "days_local_recur": "Days_to_Local_Recurrence",
        "days_distant_recur": "Days_to_Distant_Recurrence",
        "days_last_rf": "Days_to_Last_Recurrence_Free",
        "vital_status": "Vital_Status",
        "days_last_fu": "Days_to_Last_Follow_Up",
        "days_death": "Days_to_Death",
        "mri_path": "MRI_Path",
    }

    def _load_raw(self) -> pd.DataFrame:
        # Support both CSV and TSV
        for ext in ("csv", "tsv", "xlsx"):
            candidates = list(self.root_dir.glob(f"*clinical*.{ext}"))
            if not candidates:
                candidates = list(self.root_dir.glob(f"*.{ext}"))
            if candidates:
                fpath = candidates[0]
                sep = "\t" if ext == "tsv" else ","
                if ext == "xlsx":
                    return pd.read_excel(fpath)
                return pd.read_csv(fpath, sep=sep)
        raise FileNotFoundError(f"No clinical data file found in {self.root_dir}")

    def _resolve_subtype(self, er: bool | None, pr: bool | None, her2: bool | None) -> BreastSubtype:
        if er is None and pr is None and her2 is None:
            return BreastSubtype.UNKNOWN
        hr_pos = (er is True) or (pr is True)
        if hr_pos and her2 is True:
            return BreastSubtype.HR_POS_HER2_POS
        if hr_pos and her2 is not True:
            return BreastSubtype.HR_POS_HER2_NEG
        if not hr_pos and her2 is True:
            return BreastSubtype.HR_NEG_HER2_POS
        if not hr_pos and her2 is not True:
            return BreastSubtype.TRIPLE_NEGATIVE
        return BreastSubtype.UNKNOWN

    def _parse_stage_numeric(self, stage_str: str | None) -> int | None:
        if stage_str is None:
            return None
        s = str(stage_str).upper().strip()
        for digit, patterns in [
            (0, ["0"]),
            (1, ["I", "IA", "IB"]),
            (2, ["II", "IIA", "IIB"]),
            (3, ["III", "IIIA", "IIIB", "IIIC"]),
            (4, ["IV"]),
        ]:
            if s in patterns:
                return digit
        return None

    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        g = lambda key: row.get(self.COL_MAP.get(key, key))

        er = self.safe_bool(g("er"))
        pr = self.safe_bool(g("pr"))
        her2 = self.safe_bool(g("her2"))
        stage_str = str(g("stage")) if g("stage") is not None else None

        disease = DiseaseState(
            cancer_site=CancerSite.BREAST,
            stage_ajcc=stage_str,
            stage_numeric=self._parse_stage_numeric(stage_str),
            grade=self.safe_int(g("grade")),
            tumor_size_mm=self.safe_float(g("tumor_size")),
            nodes_positive=self.safe_int(g("nodes_pos")),
            nodes_examined=self.safe_int(g("nodes_exam")),
            subtype=self._resolve_subtype(er, pr, her2),
            er_status=er,
            pr_status=pr,
            her2_status=her2,
            histology=str(g("histology")) if g("histology") is not None else None,
            genomic_risk_score=self.safe_float(g("oncotype")),
        )

        events = []
        if g("surgery"):
            events.append(TreatmentEvent(modality="surgery", subtype=str(g("surgery"))))
        if self.safe_bool(g("chemo")):
            events.append(TreatmentEvent(
                modality="chemo",
                neoadjuvant=self.safe_bool(g("neoadjuvant"), False),
            ))
        if self.safe_bool(g("radiation")):
            events.append(TreatmentEvent(modality="radiation"))
        if self.safe_bool(g("endocrine")):
            events.append(TreatmentEvent(modality="endocrine"))
        if self.safe_bool(g("anti_her2")):
            events.append(TreatmentEvent(modality="anti_her2"))

        treatment = TreatmentExposure(
            events=events,
            surgery_type=str(g("surgery")) if g("surgery") else None,
            chemotherapy_received=self.safe_bool(g("chemo"), False),
            radiation_received=self.safe_bool(g("radiation"), False),
            endocrine_therapy_received=self.safe_bool(g("endocrine"), False),
            anti_her2_received=self.safe_bool(g("anti_her2"), False),
        )

        # Recurrence
        has_local = self.safe_bool(g("recurrence_local"), False)
        has_distant = self.safe_bool(g("recurrence_distant"), False)
        if has_distant:
            rtype = RecurrenceType.DISTANT
        elif has_local:
            rtype = RecurrenceType.LOCAL
        else:
            rtype = RecurrenceType.NONE

        recurrence = RecurrenceOutcome(
            recurrence_type=rtype,
            days_to_local_recurrence=self.safe_int(g("days_local_recur")),
            days_to_distant_recurrence=self.safe_int(g("days_distant_recur")),
            days_to_last_recurrence_free=self.safe_int(g("days_last_rf")),
            censored=(rtype == RecurrenceType.NONE),
        )

        imaging = ImagingData(
            mri_path=str(g("mri_path")) if g("mri_path") else None,
        )

        pid = str(g("patient_id")) if g("patient_id") else self.deterministic_id(
            "duke", str(row.name)
        )

        return SurvivorRecord(
            patient_id=pid,
            cohort_source="duke",
            age_at_diagnosis=self.safe_int(g("age")),
            race_ethnicity=str(g("race")) if g("race") else None,
            sex="F",   # Duke breast cancer cohort is female
            disease=disease,
            treatment=treatment,
            imaging=imaging,
            recurrence=recurrence,
            vital_status=str(g("vital_status")) if g("vital_status") else None,
            days_to_last_follow_up=self.safe_int(g("days_last_fu")),
            days_to_death=self.safe_int(g("days_death")),
        )
