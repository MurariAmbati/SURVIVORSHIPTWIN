"""
Survivor Experience Encoder.

Encodes patient-reported outcomes, ADLs, symptoms, social support,
care experience, and financial/employment burden into a survivor
experience embedding.

Dual-path: longitudinal PRO timeline (transformer) + static summary MLP.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ContinuousTimeTransformer(nn.Module):
    """Transformer for irregularly-sampled PRO time series."""

    def __init__(
        self,
        item_dim: int = 16,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.item_proj = nn.Linear(item_dim, d_model)

        # Learnable continuous-time embeddings
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, timeline: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timeline: (B, T, item_dim) where first column is normalized time

        Returns:
            (B, d_model) pooled experience embedding
        """
        B, T, _ = timeline.shape

        times = timeline[..., :1]  # first col = time
        h = self.item_proj(timeline)
        h = h + self.time_mlp(times)

        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)

        padding_mask = (timeline.abs().sum(dim=-1) == 0)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=timeline.device)
        padding_mask = torch.cat([cls_mask, padding_mask], dim=1)

        h = self.transformer(h, src_key_padding_mask=padding_mask)
        return h[:, 0, :]


class SurvivorExperienceEncoder(nn.Module):
    """
    Encodes all survivor-reported experience data.

    Architecture:
      - PRO timeline transformer (longitudinal symptoms, QoL, function)
      - Static summary MLP (ADL, social, financial, care experience)
      - Gated fusion of both paths
    """

    def __init__(
        self,
        timeline_item_dim: int = 16,
        summary_dim: int = 80,
        hidden_dims: list[int] | None = None,
        output_dim: int = 256,
        temporal: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 256]
        self.temporal = temporal

        # Static summary MLP
        layers = []
        in_d = summary_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_d, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d = h
        self.summary_encoder = nn.Sequential(*layers)
        self.summary_proj = nn.Linear(in_d, output_dim)

        # Longitudinal PRO transformer
        if temporal:
            self.timeline_encoder = ContinuousTimeTransformer(
                item_dim=timeline_item_dim,
                d_model=output_dim,
                nhead=4,
                num_layers=3,
                dropout=dropout,
            )
            self.gate = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.Sigmoid(),
            )

        self.output_norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        experience_summary: torch.Tensor,
        experience_timeline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            experience_summary:  (B, summary_dim)
            experience_timeline: (B, T, item_dim)

        Returns:
            (B, output_dim) survivor experience embedding
        """
        h_summary = self.summary_encoder(experience_summary)
        h_summary = self.summary_proj(h_summary)

        if self.temporal and experience_timeline is not None:
            h_timeline = self.timeline_encoder(experience_timeline)
            gate = self.gate(torch.cat([h_summary, h_timeline], dim=-1))
            h = gate * h_timeline + (1 - gate) * h_summary
        else:
            h = h_summary

        return self.output_norm(h)
