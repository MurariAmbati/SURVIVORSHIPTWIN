"""
Survivor-State World Model.

At time t, the patient is represented by a latent survivor state z_t containing
interpretable subspaces:
  - Recurrence pressure
  - Cardiac risk
  - Bone & endocrine state
  - Lymphatic burden
  - Neurologic / pain burden
  - Mood & fear burden
  - Functional capacity
  - Social recovery
  - Uncertainty

The state evolves via:
  1) Neural ODE:  dz/dt = f(z, t; θ)  — continuous-time dynamics
  2) Observation updates: Bayesian-style corrections when new data arrives
  3) Subspace interaction: cross-subspace attention for co-evolving risks

This is what makes it a twin instead of a collection of calculators.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Neural ODE dynamics ────────────────────────────────────────────

class SurvivorODEFunc(nn.Module):
    """
    The dynamics function dz/dt = f(z, t; θ).

    Models how the survivor state evolves continuously between observations.
    Uses subspace-aware architecture: each subspace has local dynamics,
    plus cross-subspace interactions.
    """

    def __init__(
        self,
        state_dim: int = 256,
        num_subspaces: int = 9,
        hidden_dim: int = 512,
        num_layers: int = 3,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_subspaces = num_subspaces
        self.subspace_dim = state_dim // num_subspaces

        # Local dynamics per subspace
        self.local_dynamics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.subspace_dim + 1, hidden_dim // num_subspaces),
                nn.Tanh(),
                nn.Linear(hidden_dim // num_subspaces, self.subspace_dim),
            )
            for _ in range(num_subspaces)
        ])

        # Cross-subspace interaction via attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.subspace_dim,
            num_heads=max(1, self.subspace_dim // 8),
            batch_first=True,
            dropout=0.05,
        )
        self.cross_norm = nn.LayerNorm(self.subspace_dim)

        # Global coupling layer
        self.global_coupling = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),
            nn.Tanh(),
            *[layer for _ in range(num_layers - 2)
              for layer in (nn.Linear(hidden_dim, hidden_dim), nn.Tanh())],
            nn.Linear(hidden_dim, state_dim),
        )

        # Gating: balance local + global dynamics
        self.gate = nn.Sequential(
            nn.Linear(state_dim * 2, state_dim),
            nn.Sigmoid(),
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: scalar time (or (B,) batch of times)
            z: (B, state_dim) current survivor state

        Returns:
            dz_dt: (B, state_dim) state derivative
        """
        B = z.shape[0]
        t_expanded = t.expand(B, 1) if t.dim() == 0 else t.unsqueeze(-1)

        # --- Local subspace dynamics ---
        subspaces = z.view(B, self.num_subspaces, self.subspace_dim)
        local_derivs = []
        for i in range(self.num_subspaces):
            sub_in = torch.cat([subspaces[:, i], t_expanded], dim=-1)
            local_derivs.append(self.local_dynamics[i](sub_in))
        local_dz = torch.stack(local_derivs, dim=1)  # (B, S, D_sub)

        # Cross-subspace attention
        cross_out, _ = self.cross_attn(subspaces, subspaces, subspaces)
        cross_out = self.cross_norm(subspaces + cross_out)
        local_dz = local_dz + 0.1 * (cross_out - subspaces)  # residual coupling

        local_dz_flat = local_dz.view(B, -1)

        # --- Global dynamics ---
        global_in = torch.cat([z, t_expanded], dim=-1)
        global_dz = self.global_coupling(global_in)

        # --- Gated fusion ---
        gate = self.gate(torch.cat([local_dz_flat, global_dz], dim=-1))
        dz_dt = gate * local_dz_flat + (1 - gate) * global_dz

        return dz_dt


class EulerODESolver(nn.Module):
    """Simple fixed-step Euler ODE solver (for when torchdiffeq is not available)."""

    def __init__(self, func: SurvivorODEFunc, step_size: float = 0.1):
        super().__init__()
        self.func = func
        self.step_size = step_size

    def forward(
        self, z0: torch.Tensor, t_span: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            z0: (B, state_dim) initial state
            t_span: (T,) time points to evaluate

        Returns:
            (T, B, state_dim) states at each timepoint
        """
        states = [z0]
        z = z0
        t_prev = t_span[0]

        for t_next in t_span[1:]:
            dt = t_next - t_prev
            n_steps = max(1, int(dt / self.step_size))
            h = dt / n_steps
            for _ in range(n_steps):
                dz = self.func(t_prev, z)
                z = z + h * dz
                t_prev = t_prev + h
            states.append(z)
            t_prev = t_next

        return torch.stack(states, dim=0)


class RungeKuttaSolver(nn.Module):
    """RK4 solver for more accurate integration."""

    def __init__(self, func: SurvivorODEFunc, step_size: float = 0.05):
        super().__init__()
        self.func = func
        self.step_size = step_size

    def forward(self, z0: torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
        states = [z0]
        z = z0
        t_prev = t_span[0]

        for t_next in t_span[1:]:
            dt = t_next - t_prev
            n_steps = max(1, int(dt / self.step_size))
            h = dt / n_steps
            t = t_prev
            for _ in range(n_steps):
                k1 = self.func(t, z)
                k2 = self.func(t + h / 2, z + h / 2 * k1)
                k3 = self.func(t + h / 2, z + h / 2 * k2)
                k4 = self.func(t + h, z + h * k3)
                z = z + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
                t = t + h
            states.append(z)
            t_prev = t_next

        return torch.stack(states, dim=0)


# ── Observation update (Bayesian correction) ──────────────────────

class ObservationUpdate(nn.Module):
    """
    When new data arrives (lab results, survey, imaging), update the
    survivor state using a learned Bayesian-style correction.
    """

    def __init__(self, state_dim: int, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.innovation = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.kalman_gain = nn.Sequential(
            nn.Linear(state_dim + obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, state_dim) predicted state
            obs: (B, obs_dim) new observation

        Returns:
            (B, state_dim) corrected state
        """
        innovation = self.innovation(obs)
        gain = self.kalman_gain(torch.cat([z, obs], dim=-1))
        return z + gain * (innovation - z)


# ── Survivor-State World Model ────────────────────────────────────

class SurvivorStateWorldModel(nn.Module):
    """
    The full survivor-state world model.

    Fuses all encoder outputs into an initial survivor state z_0, then
    evolves it over time using Neural ODE dynamics with observation updates.

    Subspaces in z:
      [0] recurrence_pressure
      [1] cardiac_risk
      [2] bone_endocrine
      [3] lymphatic_burden
      [4] neuro_pain
      [5] mood_fear
      [6] functional_capacity
      [7] social_recovery
      [8] uncertainty
    """

    SUBSPACE_NAMES = [
        "recurrence_pressure", "cardiac_risk", "bone_endocrine",
        "lymphatic_burden", "neuro_pain", "mood_fear",
        "functional_capacity", "social_recovery", "uncertainty",
    ]

    def __init__(
        self,
        state_dim: int = 256,
        num_subspaces: int = 9,
        disease_dim: int = 256,
        treatment_dim: int = 192,
        experience_dim: int = 256,
        imaging_dim: int = 512,
        harmonized_dim: int = 64,
        ode_hidden: int = 512,
        ode_layers: int = 3,
        solver: str = "rk4",
        solver_step: float = 0.05,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_subspaces = num_subspaces

        # Initial state projection — fuse all encoder outputs into z_0
        total_input = disease_dim + treatment_dim + experience_dim + imaging_dim + harmonized_dim
        self.initial_state_net = nn.Sequential(
            nn.Linear(total_input, state_dim * 2),
            nn.LayerNorm(state_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(state_dim * 2, state_dim),
            nn.LayerNorm(state_dim),
        )

        # Modality availability mask — handle missing inputs gracefully
        self.modality_dims = {
            "disease": disease_dim,
            "treatment": treatment_dim,
            "experience": experience_dim,
            "imaging": imaging_dim,
            "harmonized": harmonized_dim,
        }

        # ODE dynamics
        self.ode_func = SurvivorODEFunc(
            state_dim=state_dim,
            num_subspaces=num_subspaces,
            hidden_dim=ode_hidden,
            num_layers=ode_layers,
        )

        if solver == "rk4":
            self.solver = RungeKuttaSolver(self.ode_func, step_size=solver_step)
        else:
            self.solver = EulerODESolver(self.ode_func, step_size=solver_step)

        # Observation updaters for different data types
        self.obs_updaters = nn.ModuleDict({
            "clinical": ObservationUpdate(state_dim, disease_dim),
            "survey": ObservationUpdate(state_dim, experience_dim),
            "imaging": ObservationUpdate(state_dim, imaging_dim),
        })

        # Uncertainty estimation
        self.uncertainty_head = nn.Sequential(
            nn.Linear(state_dim, state_dim // 2),
            nn.GELU(),
            nn.Linear(state_dim // 2, state_dim),
            nn.Softplus(),
        )

    def compute_initial_state(
        self,
        disease_emb: torch.Tensor,
        treatment_emb: torch.Tensor,
        experience_emb: torch.Tensor | None = None,
        imaging_emb: torch.Tensor | None = None,
        harmonized_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse all encoder outputs into initial survivor state z_0."""
        B = disease_emb.shape[0]
        device = disease_emb.device

        if experience_emb is None:
            experience_emb = torch.zeros(B, self.modality_dims["experience"], device=device)
        if imaging_emb is None:
            imaging_emb = torch.zeros(B, self.modality_dims["imaging"], device=device)
        if harmonized_emb is None:
            harmonized_emb = torch.zeros(B, self.modality_dims["harmonized"], device=device)

        fused = torch.cat([
            disease_emb, treatment_emb, experience_emb, imaging_emb, harmonized_emb
        ], dim=-1)

        return self.initial_state_net(fused)

    def evolve(
        self,
        z0: torch.Tensor,
        time_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evolve survivor state forward in time.

        Args:
            z0: (B, state_dim) initial state
            time_points: (T,) normalized time points (0 = treatment end, 1 = 5 years)

        Returns:
            (T, B, state_dim) states at each timepoint
        """
        return self.solver(z0, time_points)

    def update(
        self,
        z: torch.Tensor,
        observation: torch.Tensor,
        obs_type: str = "survey",
    ) -> torch.Tensor:
        """Apply Bayesian-style observation update to current state."""
        return self.obs_updaters[obs_type](z, observation)

    def get_uncertainty(self, z: torch.Tensor) -> torch.Tensor:
        """Estimate per-dimension uncertainty of the survivor state."""
        return self.uncertainty_head(z)

    def get_subspace(self, z: torch.Tensor, name: str) -> torch.Tensor:
        """Extract a named subspace from the survivor state."""
        idx = self.SUBSPACE_NAMES.index(name)
        sub_dim = self.state_dim // self.num_subspaces
        return z[..., idx * sub_dim : (idx + 1) * sub_dim]

    def forward(
        self,
        disease_emb: torch.Tensor,
        treatment_emb: torch.Tensor,
        experience_emb: torch.Tensor | None = None,
        imaging_emb: torch.Tensor | None = None,
        harmonized_emb: torch.Tensor | None = None,
        time_points: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Full forward pass: fuse → evolve → return states + uncertainty.

        Returns dict with:
            z0: initial state
            z_trajectory: (T, B, D) evolved states
            uncertainty: (T, B, D) per-state uncertainty
            subspaces: dict of named subspace tensors at final time
        """
        z0 = self.compute_initial_state(
            disease_emb, treatment_emb, experience_emb, imaging_emb, harmonized_emb
        )

        if time_points is None:
            # Default: evaluate at 0, 3mo, 1yr, 2yr, 5yr (normalized to 0-1)
            time_points = torch.tensor(
                [0.0, 0.05, 0.2, 0.4, 1.0], device=z0.device
            )

        trajectory = self.evolve(z0, time_points)
        uncertainty = torch.stack([self.get_uncertainty(trajectory[t]) for t in range(len(time_points))])

        # Extract subspaces at final time
        z_final = trajectory[-1]
        subspaces = {
            name: self.get_subspace(z_final, name)
            for name in self.SUBSPACE_NAMES
        }

        return {
            "z0": z0,
            "z_trajectory": trajectory,
            "uncertainty": uncertainty,
            "z_final": z_final,
            "subspaces": subspaces,
            "time_points": time_points,
        }
