"""
SurvivorshipTwin — Full Model Assembly.

Wires together all encoders, the world model, and prediction heads into
a single unified model with configurable freezing and multi-stage training.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from survivorship_twin.models.encoders.disease_encoder import DiseaseStateEncoder
from survivorship_twin.models.encoders.treatment_encoder import TreatmentExposureEncoder
from survivorship_twin.models.encoders.experience_encoder import SurvivorExperienceEncoder
from survivorship_twin.models.heads.prediction_heads import (
    CarePlanHead,
    FunctionalHead,
    LateEffectsHead,
    QoLTrajectoryHead,
    RecurrenceHead,
)
from survivorship_twin.models.world_model.survivor_state import SurvivorStateWorldModel


class SurvivorshipTwinModel(nn.Module):
    """
    The full SurvivorshipTwin model.

    Encoders → Harmonizer → World Model → Prediction Heads

    Supports:
      - Partial inputs (missing modalities handled gracefully)
      - Multi-stage training with selective freezing
      - Interpretable subspace extraction
      - Uncertainty propagation throughout
    """

    def __init__(
        self,
        # Encoder dims
        disease_input_dim: int = 48,
        treatment_event_dim: int = 8,
        treatment_summary_dim: int = 36,
        experience_timeline_dim: int = 16,
        experience_summary_dim: int = 80,
        # Encoder output dims
        disease_emb_dim: int = 256,
        treatment_emb_dim: int = 192,
        experience_emb_dim: int = 256,
        imaging_emb_dim: int = 512,
        harmonized_emb_dim: int = 64,
        # World model
        state_dim: int = 256,
        num_subspaces: int = 9,
        ode_hidden: int = 512,
        ode_layers: int = 3,
        # Head configs
        recurrence_horizons: list[int] | None = None,
        severity_levels: int = 5,
        qol_horizons: list[int] | None = None,
        # General
        dropout: float = 0.15,
        use_genomic: bool = True,
        use_imaging: bool = True,
    ):
        super().__init__()

        # ── Encoders ────────────────────────────────────────────────
        self.disease_encoder = DiseaseStateEncoder(
            input_dim=disease_input_dim,
            output_dim=disease_emb_dim,
            use_genomic=use_genomic,
            dropout=dropout,
        )

        self.treatment_encoder = TreatmentExposureEncoder(
            event_dim=treatment_event_dim,
            summary_dim=treatment_summary_dim,
            output_dim=treatment_emb_dim,
            dropout=dropout,
        )

        self.experience_encoder = SurvivorExperienceEncoder(
            timeline_item_dim=experience_timeline_dim,
            summary_dim=experience_summary_dim,
            output_dim=experience_emb_dim,
            dropout=dropout,
        )

        # Imaging encoder (optional — only if imaging data available)
        self.use_imaging = use_imaging
        self.imaging_emb_dim = imaging_emb_dim

        # ── World Model ─────────────────────────────────────────────
        self.world_model = SurvivorStateWorldModel(
            state_dim=state_dim,
            num_subspaces=num_subspaces,
            disease_dim=disease_emb_dim,
            treatment_dim=treatment_emb_dim,
            experience_dim=experience_emb_dim,
            imaging_dim=imaging_emb_dim,
            harmonized_dim=harmonized_emb_dim,
            ode_hidden=ode_hidden,
            ode_layers=ode_layers,
        )

        # ── Prediction Heads ────────────────────────────────────────
        self.recurrence_head = RecurrenceHead(
            state_dim=state_dim,
            horizons=recurrence_horizons or [365, 1095, 1825],
        )

        self.late_effects_head = LateEffectsHead(
            state_dim=state_dim,
            severity_levels=severity_levels,
        )

        self.qol_head = QoLTrajectoryHead(
            state_dim=state_dim,
            horizons_days=qol_horizons or [90, 365, 730, 1825],
        )

        self.functional_head = FunctionalHead(state_dim=state_dim)
        self.care_plan_head = CarePlanHead(state_dim=state_dim)

        # ── EMA tracking ────────────────────────────────────────────
        self.state_dim = state_dim

    def forward(
        self,
        disease_features: torch.Tensor,
        treatment_summary: torch.Tensor,
        treatment_timeline: torch.Tensor | None = None,
        experience_summary: torch.Tensor | None = None,
        experience_timeline: torch.Tensor | None = None,
        genomic_features: torch.Tensor | None = None,
        imaging_emb: torch.Tensor | None = None,
        harmonized_emb: torch.Tensor | None = None,
        time_points: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """
        Full forward pass through the SurvivorshipTwin.

        Returns a comprehensive prediction dictionary.
        """
        B = disease_features.shape[0]
        device = disease_features.device

        # ── Encode ──────────────────────────────────────────────────
        disease_emb = self.disease_encoder(disease_features, genomic_features)
        treatment_emb = self.treatment_encoder(treatment_summary, treatment_timeline)

        if experience_summary is not None:
            experience_emb = self.experience_encoder(experience_summary, experience_timeline)
        else:
            experience_emb = None

        # ── World Model ─────────────────────────────────────────────
        world_out = self.world_model(
            disease_emb=disease_emb,
            treatment_emb=treatment_emb,
            experience_emb=experience_emb,
            imaging_emb=imaging_emb,
            harmonized_emb=harmonized_emb,
            time_points=time_points,
        )

        z_trajectory = world_out["z_trajectory"]
        z_final = world_out["z_final"]

        # ── Prediction Heads ────────────────────────────────────────
        recurrence_preds = self.recurrence_head(z_final)
        late_effects_preds = self.late_effects_head(z_final)
        qol_preds = self.qol_head(z_trajectory)
        functional_preds = self.functional_head(z_final)
        care_plan_preds = self.care_plan_head(z_final)

        return {
            "world_model": world_out,
            "recurrence": recurrence_preds,
            "late_effects": late_effects_preds,
            "qol": qol_preds,
            "functional": functional_preds,
            "care_plan": care_plan_preds,
            # Embeddings for analysis/visualization
            "embeddings": {
                "disease": disease_emb,
                "treatment": treatment_emb,
                "experience": experience_emb,
                "z0": world_out["z0"],
                "z_final": z_final,
            },
        }

    def freeze_modules(self, module_names: list[str]):
        """Freeze named modules for staged training."""
        name_to_module = {
            "disease": self.disease_encoder,
            "treatment": self.treatment_encoder,
            "experience": self.experience_encoder,
            "world_model": self.world_model,
            "recurrence": self.recurrence_head,
            "late_effects": self.late_effects_head,
            "qol": self.qol_head,
            "functional": self.functional_head,
            "care_plan": self.care_plan_head,
        }
        for name in module_names:
            if name in name_to_module:
                for param in name_to_module[name].parameters():
                    param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True

    def get_parameter_groups(self, base_lr: float = 1e-4) -> list[dict]:
        """Get parameter groups with differential learning rates."""
        return [
            {"params": self.disease_encoder.parameters(), "lr": base_lr},
            {"params": self.treatment_encoder.parameters(), "lr": base_lr},
            {"params": self.experience_encoder.parameters(), "lr": base_lr},
            {"params": self.world_model.parameters(), "lr": base_lr * 0.5},
            {"params": self.recurrence_head.parameters(), "lr": base_lr * 2},
            {"params": self.late_effects_head.parameters(), "lr": base_lr * 2},
            {"params": self.qol_head.parameters(), "lr": base_lr * 2},
            {"params": self.functional_head.parameters(), "lr": base_lr * 2},
            {"params": self.care_plan_head.parameters(), "lr": base_lr * 2},
        ]
