"""
Instrument Harmonizer — Cross-Survey HRQOL Latent Space Alignment.

The core novelty: real survivorship data come from different measurement systems
(SF-36, VR-12, PROMIS, PRO-CTCAE, MHOS-ADL, cohort-specific surveys).  Rather
than forcing all data into one format, we learn a shared latent survivor
representation using a multi-encoder VAE with an alignment loss.

Each instrument gets its own encoder/decoder pair.  The shared latent space z is
trained to be instrument-invariant via:
  1) Reconstruction loss per instrument (ELBO)
  2) Cross-instrument alignment loss (distributional matching between bridge pairs)
  3) Optional cross-reconstruction (encode with instrument A, decode with B)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence


class InstrumentEncoder(nn.Module):
    """Single-instrument encoder → shared latent distribution q(z|x_i)."""

    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int):
        super().__init__()
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.1)])
            in_d = h
        self.backbone = nn.Sequential(*layers)
        self.mu_head = nn.Linear(in_d, latent_dim)
        self.logvar_head = nn.Linear(in_d, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.mu_head(h), self.logvar_head(h)


class InstrumentDecoder(nn.Module):
    """Reconstruct instrument items from shared latent z."""

    def __init__(self, latent_dim: int, hidden_dims: list[int], output_dim: int):
        super().__init__()
        layers = []
        in_d = latent_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.1)])
            in_d = h
        layers.append(nn.Linear(in_d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class InstrumentHarmonizer(nn.Module):
    """
    Multi-encoder VAE for cross-instrument HRQOL harmonization.

    Each instrument has its own encoder/decoder.  The shared latent z lives
    in a common survivor-QoL space.

    Key losses:
      - ELBO (reconstruction + KL) per instrument
      - Alignment loss between bridge pairs (MMD or distributional matching)
      - Cross-reconstruction loss (optional)
    """

    def __init__(
        self,
        instrument_dims: dict[str, int],
        latent_dim: int = 64,
        encoder_hidden: list[int] | None = None,
        decoder_hidden: list[int] | None = None,
    ):
        super().__init__()
        enc_h = encoder_hidden or [128, 96]
        dec_h = decoder_hidden or [96, 128]

        self.instrument_names = sorted(instrument_dims.keys())
        self.latent_dim = latent_dim

        self.encoders = nn.ModuleDict({
            name: InstrumentEncoder(dim, enc_h, latent_dim)
            for name, dim in instrument_dims.items()
        })
        self.decoders = nn.ModuleDict({
            name: InstrumentDecoder(latent_dim, dec_h, dim)
            for name, dim in instrument_dims.items()
        })

        # Domain-discriminator for adversarial alignment (optional)
        self.domain_discriminator = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, len(instrument_dims)),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x: torch.Tensor, instrument: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode instrument data to shared latent."""
        mu, logvar = self.encoders[instrument](x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def decode(self, z: torch.Tensor, instrument: str) -> torch.Tensor:
        """Decode from shared latent to instrument space."""
        return self.decoders[instrument](z)

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass for all available instruments.

        Args:
            inputs: {instrument_name: (batch, item_dim)} for each present instrument

        Returns:
            Dict with reconstruction, mu, logvar, z for each instrument.
        """
        results = {}
        for name, x in inputs.items():
            if name not in self.encoders:
                continue
            z, mu, logvar = self.encode(x, name)
            recon = self.decode(z, name)
            results[name] = {
                "z": z, "mu": mu, "logvar": logvar,
                "recon": recon, "input": x,
            }
        return results

    def compute_loss(
        self,
        results: dict,
        bridge_pairs: list[tuple[str, str]] | None = None,
        beta: float = 0.5,
        alignment_weight: float = 2.0,
        cross_recon_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """
        Compute the harmonization objective.

        Returns dict of loss components and total loss.
        """
        total_loss = torch.tensor(0.0, device=next(self.parameters()).device)
        loss_parts = {}

        # --- Per-instrument ELBO ---
        for name, r in results.items():
            recon_loss = F.mse_loss(r["recon"], r["input"], reduction="mean")
            kl_loss = -0.5 * torch.mean(1 + r["logvar"] - r["mu"].pow(2) - r["logvar"].exp())
            elbo = recon_loss + beta * kl_loss
            loss_parts[f"recon_{name}"] = recon_loss
            loss_parts[f"kl_{name}"] = kl_loss
            total_loss = total_loss + elbo

        # --- Bridge-pair alignment (MMD in latent space) ---
        if bridge_pairs:
            for inst_a, inst_b in bridge_pairs:
                if inst_a in results and inst_b in results:
                    z_a = results[inst_a]["z"]
                    z_b = results[inst_b]["z"]
                    mmd = self._compute_mmd(z_a, z_b)
                    loss_parts[f"align_{inst_a}_{inst_b}"] = mmd
                    total_loss = total_loss + alignment_weight * mmd

        # --- Cross-reconstruction ---
        if cross_recon_weight > 0 and bridge_pairs:
            for inst_a, inst_b in bridge_pairs:
                if inst_a in results and inst_b in results:
                    # Encode with A, decode with B (and vice versa)
                    recon_b_from_a = self.decode(results[inst_a]["z"], inst_b)
                    recon_a_from_b = self.decode(results[inst_b]["z"], inst_a)
                    cross_loss = (
                        F.mse_loss(recon_b_from_a, results[inst_b]["input"])
                        + F.mse_loss(recon_a_from_b, results[inst_a]["input"])
                    ) / 2
                    loss_parts[f"cross_{inst_a}_{inst_b}"] = cross_loss
                    total_loss = total_loss + cross_recon_weight * cross_loss

        loss_parts["total"] = total_loss
        return loss_parts

    @staticmethod
    def _compute_mmd(x: torch.Tensor, y: torch.Tensor, bandwidth: float = 1.0) -> torch.Tensor:
        """Maximum Mean Discrepancy with Gaussian kernel."""
        xx = torch.cdist(x, x).pow(2)
        yy = torch.cdist(y, y).pow(2)
        xy = torch.cdist(x, y).pow(2)

        k_xx = (-xx / (2 * bandwidth)).exp().mean()
        k_yy = (-yy / (2 * bandwidth)).exp().mean()
        k_xy = (-xy / (2 * bandwidth)).exp().mean()

        return k_xx + k_yy - 2 * k_xy

    def harmonize(self, x: torch.Tensor, source_instrument: str) -> torch.Tensor:
        """Map instrument data to the shared latent space (inference mode)."""
        with torch.no_grad():
            mu, _ = self.encoders[source_instrument](x)
        return mu  # Use mean for deterministic embedding

    def translate(
        self, x: torch.Tensor, source: str, target: str
    ) -> torch.Tensor:
        """Translate from one instrument space to another via the shared latent."""
        z = self.harmonize(x, source)
        with torch.no_grad():
            return self.decode(z, target)
