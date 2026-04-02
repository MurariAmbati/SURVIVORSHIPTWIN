"""
Disease-State Encoder.

Ingests cancer stage, nodal status, subtype, grade, pathology, biomarkers,
and optional gene/protein context into a disease embedding.

This encoder supports two modes:
  1) Structured-only: clinical + pathology features → MLP embedding
  2) Genomic-augmented: clinical features + gene expression embedding → cross-attention fusion
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GenomicProjector(nn.Module):
    """Project high-dimensional gene expression into a compact embedding."""

    def __init__(self, input_dim: int = 512, output_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossModalFusion(nn.Module):
    """Cross-attention fusion between clinical and genomic features."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, clinical: torch.Tensor, genomic: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clinical: (B, D) clinical embedding
            genomic:  (B, D) genomic embedding
        Returns:
            (B, D) fused embedding
        """
        # Treat as length-1 sequences for cross-attention
        c = clinical.unsqueeze(1)  # (B, 1, D)
        g = genomic.unsqueeze(1)   # (B, 1, D)
        attn_out, _ = self.cross_attn(c, g, g)
        fused = self.norm(c + attn_out)
        fused = self.norm2(fused + self.ffn(fused))
        return fused.squeeze(1)


class DiseaseStateEncoder(nn.Module):
    """
    Encodes disease characteristics into an embedding vector.

    Input: structured disease features (48-dim) + optional genomic vector
    Output: (B, output_dim) disease embedding
    """

    def __init__(
        self,
        input_dim: int = 48,
        hidden_dims: list[int] | None = None,
        output_dim: int = 256,
        use_genomic: bool = True,
        genomic_input_dim: int = 512,
        dropout: float = 0.15,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 256]

        # Clinical feature MLP
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_d, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d = h
        self.clinical_encoder = nn.Sequential(*layers)
        self.clinical_proj = nn.Linear(in_d, output_dim)

        # Genomic branch
        self.use_genomic = use_genomic
        if use_genomic:
            self.genomic_projector = GenomicProjector(genomic_input_dim, output_dim)
            self.fusion = CrossModalFusion(output_dim)

        self.output_norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        clinical_features: torch.Tensor,
        genomic_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            clinical_features: (B, 48) structured disease features
            genomic_features:  (B, genomic_dim) optional gene expression

        Returns:
            (B, output_dim) disease embedding
        """
        h_clin = self.clinical_encoder(clinical_features)
        h_clin = self.clinical_proj(h_clin)

        if self.use_genomic and genomic_features is not None:
            h_gen = self.genomic_projector(genomic_features)
            h = self.fusion(h_clin, h_gen)
        else:
            h = h_clin

        return self.output_norm(h)
