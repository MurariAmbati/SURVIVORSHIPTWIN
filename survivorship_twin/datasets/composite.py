"""
Composite cohort dataset — aligns multiple cohorts into a unified training set.

This is the key integration layer: it takes records from multiple CohortLoaders,
each contributing different parts of the survivor-state ontology, and produces
PyTorch-compatible tensored batches.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from survivorship_twin.datasets.schema import (
    SeverityGrade,
    SurvivorRecord,
)

logger = logging.getLogger(__name__)


class SurvivorTensorizer:
    """Converts SurvivorRecord fields into fixed-dim tensors for the model."""

    # ── Disease features ────────────────────────────────────────────

    @staticmethod
    def encode_disease(rec: SurvivorRecord) -> torch.Tensor:
        """Encode disease state into a fixed-size vector."""
        d = rec.disease
        feats = [
            float(d.cancer_site),
            float(d.stage_numeric or 0),
            float(d.grade or 0),
            float(d.tumor_size_mm or 0) / 100.0,  # normalize
            float(d.nodes_positive or 0) / 20.0,
            float(d.nodes_examined or 0) / 30.0,
            float(d.subtype or 0),
            float(d.er_status or 0),
            float(d.pr_status or 0),
            float(d.her2_status or 0),
            float(d.ki67_percent or 0) / 100.0,
            float(d.genomic_risk_score or 0) / 100.0,
        ]
        # Pad to 48 dims
        feats.extend([0.0] * (48 - len(feats)))
        return torch.tensor(feats[:48], dtype=torch.float32)

    # ── Treatment features ──────────────────────────────────────────

    @staticmethod
    def encode_treatment(rec: SurvivorRecord, max_events: int = 20) -> torch.Tensor:
        """Encode treatment timeline as (max_events, event_dim) tensor."""
        event_dim = 8  # modality_onehot(6) + start_day_norm + neoadjuvant
        modalities = {"surgery": 0, "chemo": 1, "radiation": 2,
                      "endocrine": 3, "anti_her2": 4, "immunotherapy": 5}
        events = torch.zeros(max_events, event_dim)
        for i, ev in enumerate(rec.treatment.events[:max_events]):
            mod_idx = modalities.get(ev.modality, 5)
            events[i, mod_idx] = 1.0
            events[i, 6] = float(ev.start_day or 0) / 1000.0
            events[i, 7] = float(ev.neoadjuvant)
        return events

    # ── Treatment summary ───────────────────────────────────────────

    @staticmethod
    def encode_treatment_summary(rec: SurvivorRecord) -> torch.Tensor:
        """Flat summary vector of treatment exposure."""
        t = rec.treatment
        feats = [
            float(t.chemotherapy_received),
            float(t.radiation_received),
            float(t.endocrine_therapy_received),
            float(t.anti_her2_received),
            float(t.immunotherapy_received),
            float(t.treatment_end_day or 0) / 1000.0,
            float(len(t.events)) / 10.0,
        ]
        feats.extend([0.0] * (36 - len(feats)))
        return torch.tensor(feats[:36], dtype=torch.float32)

    # ── Experience / PRO features ───────────────────────────────────

    @staticmethod
    def encode_experience(rec: SurvivorRecord, max_timepoints: int = 24) -> torch.Tensor:
        """Encode survivor experience as (max_timepoints, item_dim) tensor."""
        item_dim = 16
        tensor = torch.zeros(max_timepoints, item_dim)
        exp = rec.experience

        for i, pro in enumerate(exp.pro_measurements[:max_timepoints]):
            tensor[i, 0] = float(pro.timepoint_day) / 2000.0
            tensor[i, 1] = float(pro.raw_score or 0)
            if pro.item_responses:
                for j, v in enumerate(pro.item_responses[:item_dim - 2]):
                    tensor[i, 2 + j] = float(v)
        return tensor

    # ── Experience summary ──────────────────────────────────────────

    @staticmethod
    def encode_experience_summary(rec: SurvivorRecord) -> torch.Tensor:
        """Flat summary of survivor experience features."""
        exp = rec.experience
        feats = [
            float(exp.adl_score or 0),
            float(exp.iadl_score or 0),
            float(exp.social_support_score or 0),
            float(exp.returned_to_work or 0),
            float(exp.days_to_return_work or 0) / 1000.0,
            float(exp.financial_toxicity_score or 0),
            float(exp.care_satisfaction_score or 0),
            float(exp.physician_communication_score or 0),
            float(exp.access_timeliness_score or 0),
            float(exp.has_survivorship_care_plan or 0),
        ]
        feats.extend([0.0] * (80 - len(feats)))
        return torch.tensor(feats[:80], dtype=torch.float32)

    # ── QoL trajectory target ───────────────────────────────────────

    @staticmethod
    def encode_qol_trajectory(
        rec: SurvivorRecord,
        horizons_days: Sequence[int] = (90, 365, 730, 1825),
    ) -> torch.Tensor:
        """Encode QoL target trajectory: (n_horizons, 3) for physical/mental/social."""
        n = len(horizons_days)
        target = torch.full((n, 3), float("nan"))
        for snap in rec.qol_trajectory:
            for i, h in enumerate(horizons_days):
                if abs(snap.timepoint_day - h) < 90:  # within 3-month window
                    if snap.physical_score is not None:
                        target[i, 0] = snap.physical_score
                    if snap.mental_score is not None:
                        target[i, 1] = snap.mental_score
                    if snap.social_score is not None:
                        target[i, 2] = snap.social_score
        return target

    # ── Recurrence target ───────────────────────────────────────────

    @staticmethod
    def encode_recurrence_target(
        rec: SurvivorRecord,
        horizons_days: Sequence[int] = (365, 1095, 1825),
    ) -> dict[str, torch.Tensor]:
        """Encode recurrence survival targets."""
        r = rec.recurrence
        # Event time (minimum of local/distant recurrence)
        event_times = []
        if r.days_to_local_recurrence is not None:
            event_times.append(r.days_to_local_recurrence)
        if r.days_to_distant_recurrence is not None:
            event_times.append(r.days_to_distant_recurrence)

        if event_times:
            event_time = min(event_times)
            event_occurred = True
        else:
            event_time = r.days_to_last_recurrence_free or rec.days_to_last_follow_up or 0
            event_occurred = False

        # Binary indicators at each horizon
        labels = torch.zeros(len(horizons_days))
        for i, h in enumerate(horizons_days):
            if event_occurred and event_time <= h:
                labels[i] = 1.0

        return {
            "event_time": torch.tensor(float(event_time)),
            "event_occurred": torch.tensor(float(event_occurred)),
            "horizon_labels": labels,
            "recurrence_type": torch.tensor(float(r.recurrence_type)),
        }

    # ── Late effects target ─────────────────────────────────────────

    @staticmethod
    def encode_late_effects(rec: SurvivorRecord) -> torch.Tensor:
        """Encode late-effect severity grades as (8,) ordinal target."""
        le = rec.late_effects
        return torch.tensor([
            float(le.cardiotoxicity),
            float(le.bone_loss),
            float(le.lymphedema),
            float(le.neuropathy_pain),
            float(le.endocrine_sexual),
            float(le.cognitive),
            float(le.fatigue),
            float(le.mood_anxiety),
        ], dtype=torch.float32)


class CompositeSurvivorDataset(Dataset):
    """
    PyTorch dataset wrapping multiple cohort records into a unified tensor
    interface.  Each sample returns a dict of tensors keyed by encoder input
    or prediction target.
    """

    def __init__(self, records: list[SurvivorRecord]):
        self.records = records
        self.tensorizer = SurvivorTensorizer()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        t = self.tensorizer

        recurrence_targets = t.encode_recurrence_target(rec)

        return {
            # Encoder inputs
            "disease_features": t.encode_disease(rec),
            "treatment_timeline": t.encode_treatment(rec),
            "treatment_summary": t.encode_treatment_summary(rec),
            "experience_timeline": t.encode_experience(rec),
            "experience_summary": t.encode_experience_summary(rec),
            # Targets
            "recurrence_event_time": recurrence_targets["event_time"],
            "recurrence_event_occurred": recurrence_targets["event_occurred"],
            "recurrence_horizon_labels": recurrence_targets["horizon_labels"],
            "recurrence_type": recurrence_targets["recurrence_type"],
            "late_effects": t.encode_late_effects(rec),
            "qol_trajectory": t.encode_qol_trajectory(rec),
            # Metadata
            "cohort_source": torch.tensor(
                hash(rec.cohort_source) % (2**31), dtype=torch.long
            ),
            "has_recurrence_labels": torch.tensor(
                float(rec.recurrence.days_to_last_recurrence_free is not None
                      or rec.recurrence.recurrence_type.value > 0)
            ),
            "has_qol_labels": torch.tensor(
                float(len(rec.qol_trajectory) > 0)
            ),
            "has_experience_labels": torch.tensor(
                float(len(rec.experience.pro_measurements) > 0)
            ),
        }
