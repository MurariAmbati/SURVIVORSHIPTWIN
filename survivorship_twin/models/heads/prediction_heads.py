"""
Prediction Heads for SurvivorshipTwin.

Five families of outputs, each with a specialized head on top of the
survivor-state z:

1) RecurrenceHead — time-to-event survival model (local/regional/distant)
2) LateEffectsHead — multi-task ordinal regression for 8 late-effect domains
3) QoLTrajectoryHead — continuous trajectory prediction (physical/mental/social)
4) FunctionalHead — ADL, return-to-work, financial toxicity
5) CarePlanHead — priority classifier for care-plan flags
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════
# 1. Recurrence Head — Survival Analysis
# ═══════════════════════════════════════════════════════════════════

class RecurrenceHead(nn.Module):
    """
    Time-to-event survival head for local, regional, and distant recurrence.

    Outputs:
      - Hazard function values at each horizon for each recurrence subtype
      - Survival probabilities S(t) = P(T > t)
      - Uncertainty estimates

    Uses a discrete-time survival model with MTLR (multi-task logistic regression)
    for interval-censored data.
    """

    def __init__(
        self,
        state_dim: int = 256,
        hidden_dim: int = 128,
        horizons: list[int] | None = None,
        subtypes: list[str] | None = None,
    ):
        super().__init__()
        self.horizons = horizons or [365, 1095, 1825]
        self.subtypes = subtypes or ["local", "regional", "distant"]
        n_intervals = len(self.horizons)
        n_subtypes = len(self.subtypes)

        # Extract recurrence-relevant subspace
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Per-subtype hazard heads
        self.hazard_heads = nn.ModuleDict({
            st: nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, n_intervals),
            )
            for st in self.subtypes
        })

        # Composite risk head
        self.composite_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_intervals),
        )

        # Uncertainty (aleatoric)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden_dim, n_intervals * n_subtypes),
            nn.Softplus(),
        )

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            z: (B, state_dim) or (T, B, state_dim) survivor state

        Returns:
            Dict with hazard, survival, and uncertainty per subtype.
        """
        if z.dim() == 3:
            z = z[-1]  # use final timepoint state

        h = self.state_proj(z)

        results = {}

        # Per-subtype hazards and survival
        for st in self.subtypes:
            logits = self.hazard_heads[st](h)
            hazard = torch.sigmoid(logits)  # P(event in interval | survived to interval)
            survival = torch.cumprod(1 - hazard, dim=-1)  # S(t) = cumulative survival
            results[f"hazard_{st}"] = hazard
            results[f"survival_{st}"] = survival

        # Composite (any recurrence)
        comp_logits = self.composite_head(h)
        comp_hazard = torch.sigmoid(comp_logits)
        comp_survival = torch.cumprod(1 - comp_hazard, dim=-1)
        results["hazard_composite"] = comp_hazard
        results["survival_composite"] = comp_survival

        # Uncertainty
        unc = self.uncertainty_head(h)
        results["uncertainty"] = unc.view(-1, len(self.subtypes), len(self.horizons))

        return results


# ═══════════════════════════════════════════════════════════════════
# 2. Late Effects Head — Multi-Task Ordinal Regression
# ═══════════════════════════════════════════════════════════════════

class OrdinalHead(nn.Module):
    """Single ordinal regression head for one late-effect domain."""

    def __init__(self, input_dim: int, num_levels: int = 5):
        super().__init__()
        self.num_levels = num_levels
        # Ordinal regression: K-1 cumulative thresholds
        self.linear = nn.Linear(input_dim, 1)
        self.thresholds = nn.Parameter(torch.arange(num_levels - 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        logit = self.linear(x)  # (B, 1)
        cum_probs = torch.sigmoid(logit - self.thresholds)  # (B, K-1)
        # P(Y >= k) = cum_probs[:, k-1], so P(Y = k) via differences
        probs = torch.ones(x.shape[0], self.num_levels, device=x.device)
        probs[:, 0] = 1 - cum_probs[:, 0]
        for k in range(1, self.num_levels - 1):
            probs[:, k] = cum_probs[:, k - 1] - cum_probs[:, k]
        probs[:, -1] = cum_probs[:, -1]
        probs = F.relu(probs) + 1e-8  # ensure non-negative
        probs = probs / probs.sum(dim=-1, keepdim=True)

        predicted_grade = (probs * torch.arange(self.num_levels, device=x.device, dtype=torch.float32)).sum(dim=-1)

        return {"probs": probs, "predicted_grade": predicted_grade}


class LateEffectsHead(nn.Module):
    """
    Multi-task ordinal prediction for 8 late-effect domains:
      cardiotoxicity, bone_loss, lymphedema, neuropathy_pain,
      endocrine_sexual, cognitive, fatigue, mood_anxiety

    Each domain uses ordinal regression (CTCAE-like 0-4 grading).
    Shared trunk + domain-specific ordinal heads.
    """

    DOMAINS = [
        "cardiotoxicity", "bone_loss", "lymphedema", "neuropathy_pain",
        "endocrine_sexual", "cognitive", "fatigue", "mood_anxiety",
    ]

    def __init__(
        self,
        state_dim: int = 256,
        hidden_dim: int = 128,
        severity_levels: int = 5,
    ):
        super().__init__()
        self.shared_trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        self.domain_heads = nn.ModuleDict({
            domain: OrdinalHead(hidden_dim, severity_levels)
            for domain in self.DOMAINS
        })

    def forward(self, z: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        if z.dim() == 3:
            z = z[-1]
        h = self.shared_trunk(z)
        return {domain: self.domain_heads[domain](h) for domain in self.DOMAINS}


# ═══════════════════════════════════════════════════════════════════
# 3. Quality-of-Life Trajectory Head
# ═══════════════════════════════════════════════════════════════════

class QoLTrajectoryHead(nn.Module):
    """
    Forecasts physical, mental, and social QoL domain scores at
    multiple future horizons from the evolving survivor state.

    Uses time-aware decoding: at each timepoint in the trajectory,
    extracts domain-specific predictions.
    """

    QOL_DOMAINS = ["physical", "mental", "social"]

    def __init__(
        self,
        state_dim: int = 256,
        hidden_dim: int = 96,
        horizons_days: list[int] | None = None,
    ):
        super().__init__()
        self.horizons_days = horizons_days or [90, 365, 730, 1825]

        self.domain_decoders = nn.ModuleDict({
            domain: nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            for domain in self.QOL_DOMAINS
        })

        # Uncertainty per domain
        self.uncertainty_decoders = nn.ModuleDict({
            domain: nn.Sequential(
                nn.Linear(state_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Softplus(),
            )
            for domain in self.QOL_DOMAINS
        })

    def forward(self, z_trajectory: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            z_trajectory: (T, B, state_dim) evolved states at T timepoints

        Returns:
            {domain: (B, T)} predicted QoL scores per domain
            {domain_unc: (B, T)} uncertainty per domain
        """
        T, B, D = z_trajectory.shape
        results = {}

        for domain in self.QOL_DOMAINS:
            scores = []
            uncs = []
            for t in range(T):
                scores.append(self.domain_decoders[domain](z_trajectory[t]).squeeze(-1))
                uncs.append(self.uncertainty_decoders[domain](z_trajectory[t]).squeeze(-1))
            results[domain] = torch.stack(scores, dim=1)          # (B, T)
            results[f"{domain}_uncertainty"] = torch.stack(uncs, dim=1)

        return results


# ═══════════════════════════════════════════════════════════════════
# 4. Functional Recovery Head
# ═══════════════════════════════════════════════════════════════════

class FunctionalHead(nn.Module):
    """
    Predicts functional recovery outcomes:
      - ADL capacity score (continuous)
      - Return to work probability (binary)
      - Financial toxicity score (continuous)
      - Employment status probability (multi-class)
    """

    def __init__(self, state_dim: int = 256, hidden_dim: int = 96):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        self.adl_head = nn.Linear(hidden_dim, 1)
        self.return_work_head = nn.Linear(hidden_dim, 1)
        self.financial_head = nn.Linear(hidden_dim, 1)
        self.employment_head = nn.Linear(hidden_dim, 4)  # employed, retired, unemployed, disabled

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        if z.dim() == 3:
            z = z[-1]
        h = self.trunk(z)
        return {
            "adl_capacity": self.adl_head(h).squeeze(-1),
            "return_to_work_prob": torch.sigmoid(self.return_work_head(h)).squeeze(-1),
            "financial_toxicity": self.financial_head(h).squeeze(-1),
            "employment_probs": F.softmax(self.employment_head(h), dim=-1),
        }


# ═══════════════════════════════════════════════════════════════════
# 5. Care Plan Priority Head
# ═══════════════════════════════════════════════════════════════════

class CarePlanHead(nn.Module):
    """
    Generates care-plan priority flags — not prescriptions, but
    discussion prompts and monitoring priorities.

    Priorities:
      recurrence_vigilance, cardiac_followup, bone_health,
      lymphedema_screening, neuropathy_management, endocrine_monitoring,
      cognitive_screening, fatigue_intervention, mood_support,
      social_support, return_to_work_planning, loss_to_followup_risk
    """

    PRIORITIES = [
        "recurrence_vigilance", "cardiac_followup", "bone_health",
        "lymphedema_screening", "neuropathy_management", "endocrine_monitoring",
        "cognitive_screening", "fatigue_intervention", "mood_support",
        "social_support", "return_to_work_planning", "loss_to_followup_risk",
    ]

    def __init__(self, state_dim: int = 256, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.PRIORITIES)),
        )

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        if z.dim() == 3:
            z = z[-1]
        logits = self.net(z)
        probs = torch.sigmoid(logits)  # independent binary priorities
        return {
            "priority_logits": logits,
            "priority_probs": probs,
            "priority_names": self.PRIORITIES,
        }
