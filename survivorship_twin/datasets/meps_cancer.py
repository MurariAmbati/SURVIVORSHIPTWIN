"""
MEPS Cancer SAQ loader — financial toxicity, employment, long-lasting effects.

The Cancer Self-Administered Questionnaire in MEPS captures burden of cancer,
long-lasting effects, financial impact, and employment outcomes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from survivorship_twin.datasets.base_loader import CohortLoader
from survivorship_twin.datasets.schema import (
    CancerSite,
    DiseaseState,
    SurvivorExperience,
    SurvivorRecord,
)


class MEPSCancerLoader(CohortLoader):
    """Loader for MEPS Cancer SAQ / Experiences with Cancer Survivorship."""

    cohort_name = "meps_cancer"

    def _load_raw(self) -> pd.DataFrame:
        candidates = (
            list(self.root_dir.glob("*.csv"))
            + list(self.root_dir.glob("*.sas7bdat"))
            + list(self.root_dir.glob("*.dta"))
        )
        if not candidates:
            raise FileNotFoundError(f"No data files in {self.root_dir}")
        fpath = candidates[0]
        if fpath.suffix == ".sas7bdat":
            return pd.read_sas(fpath, format="sas7bdat")
        if fpath.suffix == ".dta":
            return pd.read_stata(fpath)
        return pd.read_csv(fpath)

    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        pid = str(row.get("dupersid", row.get("person_id", row.name)))

        # Cancer type mapping
        cancer_str = str(row.get("cancer_type", "")).lower()
        if "breast" in cancer_str:
            site = CancerSite.BREAST
        elif "lung" in cancer_str:
            site = CancerSite.LUNG
        elif "colon" in cancer_str or "colorectal" in cancer_str:
            site = CancerSite.COLORECTAL
        elif "prostate" in cancer_str:
            site = CancerSite.PROSTATE
        else:
            site = CancerSite.OTHER

        experience = SurvivorExperience(
            employment_status=str(row.get("employment_status", "")) or None,
            returned_to_work=self.safe_bool(row.get("returned_to_work")),
            financial_toxicity_score=self.safe_float(row.get("financial_burden_score",
                                                              row.get("cost_burden"))),
        )

        return SurvivorRecord(
            patient_id=pid,
            cohort_source="meps_cancer",
            age_at_diagnosis=self.safe_int(row.get("age_at_diagnosis", row.get("age"))),
            sex=str(row.get("sex", "")) or None,
            race_ethnicity=str(row.get("race_ethnicity", row.get("race", ""))) or None,
            disease=DiseaseState(cancer_site=site),
            experience=experience,
        )
