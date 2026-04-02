"""
TCGA-BRCA / CPTAC-BRCA biological context loader.

Maps TCGA and CPTAC data into disease-state features for the biology branch.
Provides gene expression, protein features, and extended biomarker context.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from survivorship_twin.datasets.base_loader import CohortLoader
from survivorship_twin.datasets.schema import (
    BreastSubtype,
    CancerSite,
    DiseaseState,
    SurvivorRecord,
)


class TCGABreastLoader(CohortLoader):
    """Loader for TCGA-BRCA clinical + genomic data."""

    cohort_name = "tcga_brca"

    def _load_raw(self) -> pd.DataFrame:
        candidates = list(self.root_dir.glob("*clinical*"))
        if not candidates:
            candidates = list(self.root_dir.glob("*.tsv")) + list(self.root_dir.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No clinical data in {self.root_dir}")
        fpath = candidates[0]
        sep = "\t" if fpath.suffix == ".tsv" else ","
        return pd.read_csv(fpath, sep=sep, comment="#")

    def _load_expression(self) -> dict[str, np.ndarray]:
        """Load gene expression matrix if available. Returns {patient_id: embedding}."""
        expr_files = list(self.root_dir.glob("*expression*"))
        if not expr_files:
            return {}
        df = pd.read_csv(expr_files[0], sep="\t", index_col=0)
        # Transpose so rows are patients, columns are genes
        if df.shape[0] < df.shape[1]:
            df = df.T
        result = {}
        for pid in df.index:
            vals = df.loc[pid].values.astype(np.float32)
            # Simple PCA-like dimensionality reduction placeholder
            if len(vals) > 512:
                # Take top-variance genes
                var_idx = np.argsort(np.nanvar(df.values, axis=0))[-512:]
                vals = vals[var_idx]
            result[str(pid)] = vals
        return result

    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        pid = str(row.get("bcr_patient_barcode", row.get("submitter_id", row.name)))

        er = self.safe_bool(row.get("er_status_by_ihc", row.get("er_status")))
        pr = self.safe_bool(row.get("pr_status_by_ihc", row.get("pr_status")))
        her2 = self.safe_bool(row.get("her2_status_by_ihc", row.get("her2_status")))

        # Determine subtype
        hr_pos = (er is True) or (pr is True)
        if hr_pos and her2 is True:
            subtype = BreastSubtype.HR_POS_HER2_POS
        elif hr_pos:
            subtype = BreastSubtype.HR_POS_HER2_NEG
        elif her2 is True:
            subtype = BreastSubtype.HR_NEG_HER2_POS
        elif er is False and pr is False and her2 is False:
            subtype = BreastSubtype.TRIPLE_NEGATIVE
        else:
            subtype = BreastSubtype.UNKNOWN

        stage_str = str(row.get("ajcc_pathologic_stage", "")).upper().strip()
        stage_num = None
        for digit, patterns in [(0, ["STAGE 0"]), (1, ["STAGE I", "STAGE IA", "STAGE IB"]),
                                 (2, ["STAGE II", "STAGE IIA", "STAGE IIB"]),
                                 (3, ["STAGE III", "STAGE IIIA", "STAGE IIIB", "STAGE IIIC"]),
                                 (4, ["STAGE IV"])]:
            if stage_str in patterns:
                stage_num = digit
                break

        disease = DiseaseState(
            cancer_site=CancerSite.BREAST,
            stage_ajcc=stage_str if stage_str else None,
            stage_numeric=stage_num,
            grade=self.safe_int(row.get("neoplasm_histologic_grade")),
            tumor_size_mm=self.safe_float(row.get("tumor_size")),
            nodes_positive=self.safe_int(row.get("lymph_nodes_examined_he_count",
                                                   row.get("number_of_lymphnodes_positive"))),
            subtype=subtype,
            er_status=er,
            pr_status=pr,
            her2_status=her2,
            histology=str(row.get("histological_type", "")) or None,
        )

        return SurvivorRecord(
            patient_id=pid,
            cohort_source="tcga_brca",
            age_at_diagnosis=self.safe_int(row.get("age_at_initial_pathologic_diagnosis",
                                                     row.get("age_at_diagnosis"))),
            sex=str(row.get("gender", "F")).upper()[:1],
            race_ethnicity=str(row.get("race", "")) or None,
            disease=disease,
            vital_status=str(row.get("vital_status", "")).lower() or None,
            days_to_last_follow_up=self.safe_int(row.get("days_to_last_followup",
                                                           row.get("days_to_last_follow_up"))),
            days_to_death=self.safe_int(row.get("days_to_death")),
        )


class CPTACBreastLoader(CohortLoader):
    """Loader for CPTAC-BRCA proteogenomic data — extends disease context."""

    cohort_name = "cptac_brca"

    def _load_raw(self) -> pd.DataFrame:
        candidates = list(self.root_dir.glob("*clinical*")) + list(self.root_dir.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"No clinical file in {self.root_dir}")
        return pd.read_csv(candidates[0])

    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        pid = str(row.get("case_id", row.get("participant_id", row.name)))
        disease = DiseaseState(
            cancer_site=CancerSite.BREAST,
            stage_ajcc=str(row.get("ajcc_stage", "")) or None,
            er_status=self.safe_bool(row.get("er_status")),
            pr_status=self.safe_bool(row.get("pr_status")),
            her2_status=self.safe_bool(row.get("her2_status")),
            histology=str(row.get("histologic_type", "")) or None,
        )
        return SurvivorRecord(
            patient_id=pid,
            cohort_source="cptac_brca",
            age_at_diagnosis=self.safe_int(row.get("age_at_diagnosis")),
            sex="F",
            disease=disease,
        )
