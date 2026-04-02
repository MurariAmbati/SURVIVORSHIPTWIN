"""
Staged Training Pipeline for SurvivorshipTwin.

Implements the 6-stage training plan:
  1) Recurrence core (disease + treatment + imaging → recurrence)
  2) Survivorship PRO core (experience → QoL + late effects)
  3) Care experience & life impact (experience → functional)
  4) Instrument harmonization (VAE training)
  5) Joint world model (all encoders → all heads)
  6) Care plan fine-tuning (freeze backbone, fine-tune care plan head)
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader

from survivorship_twin.training.losses import (
    AutoBalancedMultiTaskLoss,
    CoxPartialLikelihoodLoss,
    DiscreteTimeSurvivalLoss,
    MaskedMSELoss,
    OrdinalCrossEntropyLoss,
)

logger = logging.getLogger(__name__)


@dataclass
class StageConfig:
    """Configuration for a single training stage."""
    name: str
    epochs: int
    lr: float
    batch_size: int
    active_encoders: list[str]
    freeze: list[str]
    loss_weights: dict[str, float] = field(default_factory=dict)


class ExponentialMovingAverage:
    """EMA model weight tracker for stable inference."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {name: p.clone().detach() for name, p in model.named_parameters()}

    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply(self, model: nn.Module):
        """Apply EMA weights to model (for evaluation)."""
        self.original = {name: p.clone() for name, p in model.named_parameters()}
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        """Restore original weights after evaluation."""
        for name, p in model.named_parameters():
            if name in self.original:
                p.data.copy_(self.original[name])


class SurvivorshipTrainer:
    """
    Multi-stage trainer for SurvivorshipTwin.

    Handles:
      - Staged training with selective module freezing
      - Auto-balanced multi-task objectives
      - Mixed-precision training
      - EMA weight tracking
      - Gradient clipping
      - Checkpoint management
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cuda",
        output_dir: str | Path = "./checkpoints",
        gradient_clip: float = 1.0,
        use_amp: bool = True,
        ema_decay: float = 0.999,
    ):
        self.model = model.to(device)
        self.device = torch.device(device) if isinstance(device, str) else device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gradient_clip = gradient_clip
        self.use_amp = use_amp and self.device.type == "cuda"
        self.ema = ExponentialMovingAverage(model, ema_decay)

        # Loss functions
        self.cox_loss = CoxPartialLikelihoodLoss()
        self.survival_loss = DiscreteTimeSurvivalLoss()
        self.ordinal_loss = OrdinalCrossEntropyLoss()
        self.mse_loss = MaskedMSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

        # AMP scaler
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

    def train_stage(
        self,
        stage: StageConfig,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, list[float]]:
        """Run a single training stage."""
        logger.info("═" * 60)
        logger.info(f"Stage: {stage.name} | epochs={stage.epochs} lr={stage.lr}")
        logger.info("═" * 60)

        # Configure freezing
        self.model.unfreeze_all()
        if stage.freeze:
            self.model.freeze_modules(stage.freeze)

        # Optimizer (only trainable params)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(trainable_params, lr=stage.lr, weight_decay=0.01)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=max(1, stage.epochs // 3))

        # Auto-balanced loss
        num_tasks = len(stage.loss_weights) if stage.loss_weights else 5
        auto_loss = AutoBalancedMultiTaskLoss(num_tasks).to(self.device)
        optimizer.add_param_group({"params": auto_loss.parameters(), "lr": stage.lr * 10})

        history = {"train_loss": [], "val_loss": []}

        for epoch in range(stage.epochs):
            # ── Train ───────────────────────────────────────────────
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in train_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}

                optimizer.zero_grad()

                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        loss = self._compute_batch_loss(batch, stage, auto_loss)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable_params, self.gradient_clip)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    loss = self._compute_batch_loss(batch, stage, auto_loss)
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_params, self.gradient_clip)
                    optimizer.step()

                self.ema.update(self.model)
                epoch_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_loss)

            # ── Validate ────────────────────────────────────────────
            if val_loader is not None and (epoch + 1) % 5 == 0:
                val_loss = self._validate(val_loader, stage, auto_loss)
                history["val_loss"].append(val_loss)
                logger.info(
                    f"  Epoch {epoch+1}/{stage.epochs} | "
                    f"train_loss={avg_loss:.4f} | val_loss={val_loss:.4f}"
                )
            elif (epoch + 1) % 10 == 0:
                logger.info(f"  Epoch {epoch+1}/{stage.epochs} | train_loss={avg_loss:.4f}")

        # Save stage checkpoint
        self._save_checkpoint(stage.name)
        return history

    def _compute_batch_loss(
        self,
        batch: dict[str, torch.Tensor],
        stage: StageConfig,
        auto_loss: AutoBalancedMultiTaskLoss,
    ) -> torch.Tensor:
        """Compute multi-task loss for a batch."""
        # Forward pass
        preds = self.model(
            disease_features=batch["disease_features"],
            treatment_summary=batch["treatment_summary"],
            treatment_timeline=batch.get("treatment_timeline"),
            experience_summary=batch.get("experience_summary"),
            experience_timeline=batch.get("experience_timeline"),
        )

        losses = []

        # Recurrence loss (only for samples with recurrence labels)
        if "recurrence" in stage.loss_weights or not stage.loss_weights:
            has_recur = batch.get("has_recurrence_labels", torch.ones(1))
            if has_recur.sum() > 0:
                recur_loss = self.survival_loss(
                    preds["recurrence"]["hazard_composite"],
                    batch["recurrence_event_time"],
                    batch["recurrence_event_occurred"],
                    horizons=[365, 1095, 1825],
                )
                losses.append(recur_loss * stage.loss_weights.get("recurrence", 1.0))

        # Late effects loss
        if "late_effects" in stage.loss_weights or not stage.loss_weights:
            le_preds = preds["late_effects"]
            le_targets = batch.get("late_effects")
            if le_targets is not None:
                le_losses = []
                for i, domain in enumerate(le_preds):
                    if domain in le_preds:
                        le_losses.append(self.ordinal_loss(
                            le_preds[domain]["probs"],
                            le_targets[:, i],
                        ))
                if le_losses:
                    losses.append(
                        torch.stack(le_losses).mean()
                        * stage.loss_weights.get("late_effects", 0.7)
                    )

        # QoL trajectory loss
        if "qol" in stage.loss_weights or not stage.loss_weights:
            has_qol = batch.get("has_qol_labels", torch.ones(1))
            if has_qol.sum() > 0:
                qol_target = batch.get("qol_trajectory")
                if qol_target is not None:
                    qol_preds_out = preds["qol"]
                    qol_losses = []
                    for d_idx, domain in enumerate(["physical", "mental", "social"]):
                        if domain in qol_preds_out and qol_target.shape[-1] > d_idx:
                            pred_vals = qol_preds_out[domain]
                            target_vals = qol_target[..., d_idx]
                            # Align timepoints
                            min_t = min(pred_vals.shape[1], target_vals.shape[1])
                            qol_losses.append(self.mse_loss(
                                pred_vals[:, :min_t],
                                target_vals[:, :min_t],
                            ))
                    if qol_losses:
                        losses.append(
                            torch.stack(qol_losses).mean()
                            * stage.loss_weights.get("qol", 0.8)
                        )

        # Functional loss
        if "functional" in stage.loss_weights:
            func_preds = preds["functional"]
            func_loss = torch.tensor(0.0, device=self.device)
            if "adl_capacity" in func_preds and "adl_score" in batch:
                func_loss = func_loss + F.mse_loss(
                    func_preds["adl_capacity"], batch["adl_score"]
                )
            losses.append(func_loss * stage.loss_weights.get("functional", 0.6))

        # Care plan loss
        if "care_plan" in stage.loss_weights:
            cp_preds = preds["care_plan"]
            cp_target = batch.get("care_plan_targets")
            if cp_target is not None:
                losses.append(
                    self.bce_loss(cp_preds["priority_logits"], cp_target)
                    * stage.loss_weights.get("care_plan", 0.3)
                )

        if not losses:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        total, _ = auto_loss(losses)
        return total

    @torch.no_grad()
    def _validate(
        self,
        val_loader: DataLoader,
        stage: StageConfig,
        auto_loss: AutoBalancedMultiTaskLoss,
    ) -> float:
        """Run validation and return average loss."""
        self.ema.apply(self.model)
        self.model.eval()
        total_loss = 0.0
        n = 0

        for batch in val_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            loss = self._compute_batch_loss(batch, stage, auto_loss)
            total_loss += loss.item()
            n += 1

        self.ema.restore(self.model)
        return total_loss / max(n, 1)

    def _save_checkpoint(self, stage_name: str):
        """Save model checkpoint after a stage."""
        path = self.output_dir / f"checkpoint_{stage_name}.pt"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "ema_shadow": self.ema.shadow,
            "stage": stage_name,
        }, path)
        logger.info(f"Saved checkpoint: {path}")

    def run_full_training(
        self,
        stages: list[StageConfig],
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict[str, Any]:
        """Run the complete multi-stage training pipeline."""
        all_history = {}
        for stage in stages:
            history = self.train_stage(stage, train_loader, val_loader)
            all_history[stage.name] = history
        logger.info("Training complete across all stages.")
        return all_history


# ── Default stage configurations ───────────────────────────────────

DEFAULT_STAGES = [
    StageConfig(
        name="recurrence_core",
        epochs=100,
        lr=1e-4,
        batch_size=32,
        active_encoders=["disease", "treatment", "imaging"],
        freeze=[],
        loss_weights={"recurrence": 1.0},
    ),
    StageConfig(
        name="survivorship_pro_core",
        epochs=80,
        lr=5e-5,
        batch_size=64,
        active_encoders=["experience"],
        freeze=[],
        loss_weights={"qol": 1.0, "late_effects": 0.8},
    ),
    StageConfig(
        name="care_experience_impact",
        epochs=60,
        lr=3e-5,
        batch_size=64,
        active_encoders=["experience"],
        freeze=[],
        loss_weights={"functional": 1.0},
    ),
    StageConfig(
        name="joint_world_model",
        epochs=120,
        lr=2e-5,
        batch_size=24,
        active_encoders=["disease", "treatment", "experience", "imaging"],
        freeze=[],
        loss_weights={
            "recurrence": 1.0,
            "late_effects": 0.7,
            "qol": 0.8,
            "functional": 0.6,
            "care_plan": 0.3,
        },
    ),
    StageConfig(
        name="care_plan_finetuning",
        epochs=30,
        lr=1e-5,
        batch_size=32,
        active_encoders=["all"],
        freeze=["disease", "treatment", "experience", "world_model"],
        loss_weights={"care_plan": 1.0},
    ),
]
