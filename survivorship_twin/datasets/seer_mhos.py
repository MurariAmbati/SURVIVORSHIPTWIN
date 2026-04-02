"""
SEER-MHOS longitudinal HRQOL and ADL loader.

Maps SEER cancer-registry data linked to Medicare Health Outcomes Survey
(baseline + 2-year follow-up) into the SurvivorshipTwin ontology.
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
)


class SEERMHOSLoader(CohortLoader):
    """Loader for SEER-MHOS linked data (request-based)."""

    cohort_name = "seer_mhos"

    # SF-36 / VR-12 domain columns typically present in MHOS
    SF36_PHYSICAL_COLS = [
        "pf_score", "rp_score", "bp_score", "gh_score"
    ]
    SF36_MENTAL_COLS = [
        "vt_score", "sf_score", "re_score", "mh_score"
    ]
    ADL_COLS = [
        "adl_bathing", "adl_dressing", "adl_eating",
        "adl_transfer", "adl_toileting", "adl_walking"
    ]

    def _load_raw(self) -> pd.DataFrame:
        candidates = list(self.root_dir.glob("*.csv")) + list(self.root_dir.glob("*.sas7bdat"))
        if not candidates:
            raise FileNotFoundError(f"No data files in {self.root_dir}")
        fpath = candidates[0]
        if fpath.suffix == ".sas7bdat":
            return pd.read_sas(fpath, format="sas7bdat")
        return pd.read_csv(fpath)

    def _extract_qol_snapshots(self, row: pd.Series) -> list[QualityOfLifeSnapshot]:
        """Extract baseline and follow-up QoL snapshots."""
        snapshots = []

        for prefix, day in [("bl_", 0), ("fu_", 730)]:
            phys_cols = [f"{prefix}{c}" for c in self.SF36_PHYSICAL_COLS]
            ment_cols = [f"{prefix}{c}" for c in self.SF36_MENTAL_COLS]

            phys_scores = [self.safe_float(row.get(c)) for c in phys_cols]
            ment_scores = [self.safe_float(row.get(c)) for c in ment_cols]

            phys_valid = [s for s in phys_scores if s is not None]
            ment_valid = [s for s in ment_scores if s is not None]

            if phys_valid or ment_valid:
                snapshots.append(QualityOfLifeSnapshot(
                    timepoint_day=day,
                    physical_score=sum(phys_valid) / len(phys_valid) if phys_valid else None,
                    mental_score=sum(ment_valid) / len(ment_valid) if ment_valid else None,
                ))

        return snapshots

    def _extract_pro_measurements(self, row: pd.Series) -> list[PROutcome]:
        """Extract SF-36/VR-12 item-level PRO data."""
        measurements = []

        for prefix, day, instrument in [("bl_", 0, "sf36"), ("fu_", 730, "sf36")]:
            all_cols = self.SF36_PHYSICAL_COLS + self.SF36_MENTAL_COLS
            items = []
            for c in all_cols:
                v = self.safe_float(row.get(f"{prefix}{c}"))
                if v is not None:
                    items.append(v)
            if items:
                measurements.append(PROutcome(
                    instrument=instrument,
                    timepoint_day=day,
                    item_responses=items,
                    raw_score=sum(items) / len(items),
                ))

        return measurements

    def _compute_adl_score(self, row: pd.Series, prefix: str = "bl_") -> float | None:
        """Compute ADL composite from binary difficulty items."""
        vals = [self.safe_float(row.get(f"{prefix}{c}")) for c in self.ADL_COLS]
        valid = [v for v in vals if v is not None]
        if not valid:
            return None
        return sum(valid) / len(valid)

    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        pid = str(row.get("patient_id", row.get("seer_id", row.name)))

        cancer_site_str = str(row.get("cancer_site", "breast")).lower()
        if "breast" in cancer_site_str:
            cancer_site = CancerSite.BREAST
        elif "lung" in cancer_site_str:
            cancer_site = CancerSite.LUNG
        elif "colo" in cancer_site_str:
            cancer_site = CancerSite.COLORECTAL
        elif "prostate" in cancer_site_str:
            cancer_site = CancerSite.PROSTATE
        else:
            cancer_site = CancerSite.OTHER

        disease = DiseaseState(
            cancer_site=cancer_site,
            stage_ajcc=str(row.get("stage", "")) or None,
        )

        experience = SurvivorExperience(
            pro_measurements=self._extract_pro_measurements(row),
            adl_score=self._compute_adl_score(row, "bl_"),
        )

        return SurvivorRecord(
            patient_id=pid,
            cohort_source="seer_mhos",
            age_at_diagnosis=self.safe_int(row.get("age_at_diagnosis")),
            sex=str(row.get("sex", "")) or None,
            race_ethnicity=str(row.get("race", "")) or None,
            disease=disease,
            experience=experience,
            qol_trajectory=self._extract_qol_snapshots(row),
            vital_status=str(row.get("vital_status", "")) or None,
        )
