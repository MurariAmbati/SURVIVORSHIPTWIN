"""
Treatment Exposure Encoder.

Models what was actually done to the patient: surgery type, chemo regimen,
endocrine therapy, anti-HER2 therapy, radiation, timing, and sequencing.

Uses a temporal transformer to capture treatment ordering and interactions,
plus a summary MLP for static treatment features.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalTimeEncoding(nn.Module):
    """Continuous-time positional encoding using sinusoidal functions."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.linear = nn.Linear(1, d_model)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        """
        Args:
            times: (B, T, 1) time values (normalized days)
        Returns:
            (B, T, d_model) time embeddings
        """
        t = self.linear(times)
        half = self.d_model // 2
        freqs = torch.exp(
            torch.arange(half, device=times.device, dtype=torch.float32)
            * -(math.log(10000.0) / half)
        )
        angles = t[..., :half] * freqs
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class TreatmentTimelineTransformer(nn.Module):
    """Transformer encoder over treatment event sequences."""

    def __init__(
        self,
        event_dim: int = 8,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.event_proj = nn.Linear(event_dim, d_model)
        self.time_encoding = PositionalTimeEncoding(d_model)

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

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        """
        Args:
            events: (B, T, event_dim) where event_dim includes modality + time

        Returns:
            (B, d_model) pooled treatment embedding
        """
        B, T, _ = events.shape

        # Extract time from the last dimension for positional encoding
        times = events[..., -2:-1]  # assuming time is second-to-last
        h = self.event_proj(events)

        # Add continuous time encoding
        time_emb = self.time_encoding(times)
        h = h + time_emb

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)

        # Create mask for padding (all-zero events)
        padding_mask = (events.abs().sum(dim=-1) == 0)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=events.device)
        padding_mask = torch.cat([cls_mask, padding_mask], dim=1)

        h = self.transformer(h, src_key_padding_mask=padding_mask)

        return h[:, 0, :]  # CLS token output


class TreatmentExposureEncoder(nn.Module):
    """
    Encodes treatment exposure into an embedding vector.

    Dual-path architecture:
      1) Timeline path: transformer over treatment event sequences
      2) Summary path: MLP over flat treatment summary features

    Output: fused treatment embedding
    """

    def __init__(
        self,
        event_dim: int = 8,
        summary_dim: int = 36,
        hidden_dims: list[int] | None = None,
        output_dim: int = 192,
        temporal: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [96, 192]
        self.temporal = temporal

        # Summary MLP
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

        # Timeline transformer
        if temporal:
            self.timeline_encoder = TreatmentTimelineTransformer(
                event_dim=event_dim,
                d_model=output_dim,
                nhead=4,
                num_layers=2,
                dropout=dropout,
            )
            # Gated fusion
            self.gate = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.Sigmoid(),
            )

        self.output_norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        treatment_summary: torch.Tensor,
        treatment_timeline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            treatment_summary:  (B, summary_dim) flat treatment features
            treatment_timeline: (B, T, event_dim) treatment event sequence

        Returns:
            (B, output_dim) treatment embedding
        """
        h_summary = self.summary_encoder(treatment_summary)
        h_summary = self.summary_proj(h_summary)

        if self.temporal and treatment_timeline is not None:
            h_timeline = self.timeline_encoder(treatment_timeline)
            gate = self.gate(torch.cat([h_summary, h_timeline], dim=-1))
            h = gate * h_timeline + (1 - gate) * h_summary
        else:
            h = h_summary

        return self.output_norm(h)
