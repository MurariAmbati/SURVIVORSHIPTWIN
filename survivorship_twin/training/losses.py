"""
Loss functions for SurvivorshipTwin multi-task training.

Includes:
  - Cox partial likelihood loss (recurrence)
  - Ordinal cross-entropy loss (late effects)
  - Masked MSE loss (QoL trajectories with missing data)
  - BCE loss (care plan priorities)
  - Composite multi-task loss with auto-balancing
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoxPartialLikelihoodLoss(nn.Module):
    """
    Cox proportional hazards partial likelihood loss.

    For censored survival data: maximizes the likelihood that patients
    who experienced events had higher predicted risk than those who
    survived longer.
    """

    def forward(
        self,
        log_hazard: torch.Tensor,
        event_time: torch.Tensor,
        event_occurred: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            log_hazard: (B,) predicted log-hazard ratios
            event_time: (B,) time to event or censoring
            event_occurred: (B,) 1.0 if event, 0.0 if censored
        """
        # Sort by event time descending
        sorted_idx = torch.argsort(event_time, descending=True)
        log_hazard = log_hazard[sorted_idx]
        event_occurred = event_occurred[sorted_idx]

        # Log-sum-exp of risk set
        log_cumsum = torch.logcumsumexp(log_hazard, dim=0)

        # Partial likelihood
        loss = -torch.mean((log_hazard - log_cumsum) * event_occurred)
        return loss


class DiscreteTimeSurvivalLoss(nn.Module):
    """
    Discrete-time survival loss for interval-censored data.
    Matches the RecurrenceHead's discrete hazard output.
    """

    def forward(
        self,
        hazard: torch.Tensor,
        event_time: torch.Tensor,
        event_occurred: torch.Tensor,
        horizons: list[int],
    ) -> torch.Tensor:
        """
        Args:
            hazard: (B, K) predicted hazard at K intervals
            event_time: (B,) time to event/censoring in days
            event_occurred: (B,) event indicator
            horizons: list of K interval boundaries in days
        """
        B, K = hazard.shape
        device = hazard.device

        # Determine which interval each event falls in
        horizon_t = torch.tensor(horizons, device=device, dtype=torch.float32)
        # For each patient, which intervals they survive through
        survived = event_time.unsqueeze(1) > horizon_t.unsqueeze(0)  # (B, K)

        # For uncensored: contribute to hazard in event interval
        # For censored: contribute to survival in all observed intervals
        log_survival = torch.log(1 - hazard + 1e-8)
        log_hazard = torch.log(hazard + 1e-8)

        # Log-likelihood
        ll = torch.where(survived, log_survival, torch.zeros_like(log_survival))

        # Add event contribution for uncensored
        event_interval = (event_time.unsqueeze(1) <= horizon_t.unsqueeze(0)).float()
        event_interval[:, 1:] = event_interval[:, 1:] - event_interval[:, :-1]
        event_interval = event_interval * event_occurred.unsqueeze(1)

        ll = ll + event_interval * log_hazard
        return -ll.sum(dim=1).mean()


class OrdinalCrossEntropyLoss(nn.Module):
    """
    Ordinal cross-entropy loss for CTCAE-like severity grades.
    Penalizes predictions further from the true grade more heavily.
    """

    def __init__(self, num_levels: int = 5, unimodal_weight: float = 0.1):
        super().__init__()
        self.num_levels = num_levels
        self.unimodal_weight = unimodal_weight

    def forward(
        self,
        probs: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            probs: (B, K) predicted probability over K severity levels
            target: (B,) true severity grade (0 to K-1)
        """
        target_long = target.long().clamp(0, self.num_levels - 1)

        # Standard cross-entropy
        ce_loss = F.cross_entropy(
            torch.log(probs + 1e-8),
            target_long,
        )

        # Unimodal regularization — penalize multi-modal distributions
        if self.unimodal_weight > 0:
            diff = probs[:, 1:] - probs[:, :-1]
            # After the mode, differences should be non-positive
            # Before the mode, differences should be non-negative
            unimodal_penalty = torch.mean(F.relu(diff[:, :-1]) * F.relu(-diff[:, 1:]))
            ce_loss = ce_loss + self.unimodal_weight * unimodal_penalty

        return ce_loss


class MaskedMSELoss(nn.Module):
    """MSE loss that handles NaN/missing values in QoL trajectory targets."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, T) or (B, T, D) predictions
            target: same shape, with NaN for missing values
        """
        mask = ~torch.isnan(target)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        return F.mse_loss(pred[mask], target[mask])


class AutoBalancedMultiTaskLoss(nn.Module):
    """
    Uncertainty-weighted multi-task loss (Kendall et al., 2018).

    Learns task-specific uncertainty parameters σ_i that balance
    the losses automatically:  L_total = Σ (1/2σ²_i) L_i + log(σ_i)
    """

    def __init__(self, num_tasks: int):
        super().__init__()
        # Log-variance parameters (initialized to 0 → σ=1)
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            losses: list of N scalar loss values

        Returns:
            total: balanced total loss
            weights: dict of effective weights per task
        """
        total = torch.tensor(0.0, device=losses[0].device)
        weights = {}

        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total = total + precision * loss + self.log_vars[i]
            weights[f"task_{i}_weight"] = precision.item()

        return total, weights
