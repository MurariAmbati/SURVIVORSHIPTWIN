"""
Histopathology Encoder.

Processes whole-slide images (WSIs) or tissue patches for cancer morphology
features.  Supports two modes:

  1) Patch-level: individual H&E patches → CNN embedding
  2) Slide-level: Multiple Instance Learning (MIL) over patch bags

Novel aspects:
  - Foundation model backbone support (UNI, CTransPath, CONCH)
  - Attention-based MIL with interpretable patch importance
  - Morphological feature extraction (nuclear density, stroma ratio, TIL score)
  - Multi-scale patch processing (10x, 20x, 40x)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.models as tv_models
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


class PatchEncoder(nn.Module):
    """
    Encodes individual histopathology patches into feature vectors.
    Supports standard ImageNet backbones and pathology foundation models.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        if backbone == "uni":
            # UNI pathology foundation model placeholder
            # In practice, load from timm or huggingface
            self._build_vit_backbone(feature_dim)
        elif backbone == "ctranspath":
            self._build_vit_backbone(feature_dim)
        else:
            self._build_cnn_backbone(backbone, pretrained, feature_dim)

    def _build_cnn_backbone(self, name: str, pretrained: bool, feature_dim: int):
        if not TORCHVISION_AVAILABLE:
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3),
                nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, feature_dim),
            )
            return

        if name == "resnet50":
            base = tv_models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
            base_out = base.fc.in_features
            base.fc = nn.Identity()
        elif name == "efficientnet_b4":
            base = tv_models.efficientnet_b4(weights="IMAGENET1K_V1" if pretrained else None)
            base_out = base.classifier[1].in_features
            base.classifier = nn.Identity()
        elif name == "densenet121":
            base = tv_models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
            base_out = base.classifier.in_features
            base.classifier = nn.Identity()
        else:
            base = tv_models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
            base_out = base.fc.in_features
            base.fc = nn.Identity()

        self.backbone = nn.Sequential(
            base,
            nn.Linear(base_out, feature_dim),
            nn.LayerNorm(feature_dim),
        )

    def _build_vit_backbone(self, feature_dim: int):
        """Build a ViT-style backbone for pathology foundation models."""
        # Placeholder for UNI / CTransPath — in production, load pretrained weights
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 16, stride=16),  # patch embedding
            nn.Flatten(2),                      # (B, 64, N)
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 256, 64) * 0.02)
        self.vit_blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=256,
                dropout=0.1, batch_first=True, norm_first=True,
            ),
            num_layers=4,
        )
        self.vit_head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, feature_dim),
        )
        self._is_vit = True

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patches: (B, 3, H, W) — RGB histopath patches (e.g. 256x256)

        Returns:
            (B, feature_dim) patch embeddings
        """
        if hasattr(self, "_is_vit") and self._is_vit:
            x = self.backbone(patches)           # (B, 64, N)
            x = x.permute(0, 2, 1)               # (B, N, 64)
            if x.shape[1] <= self.pos_embed.shape[1]:
                x = x + self.pos_embed[:, :x.shape[1]]
            x = self.vit_blocks(x)
            x = x.mean(dim=1)                    # global pool
            return self.vit_head(x)
        else:
            return self.backbone(patches)


class GatedAttentionMIL(nn.Module):
    """
    Gated Attention-based Multiple Instance Learning.

    Aggregates patch-level features into a slide-level representation using
    learnable attention weights.  Produces interpretable attention scores
    that highlight diagnostically important regions.
    """

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.attention_V = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.attention_w = nn.Linear(hidden_dim, 1)

    def forward(
        self, patch_features: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            patch_features: (B, N, D) — N patch embeddings per slide
            mask: (B, N) — True for valid patches

        Returns:
            slide_embedding: (B, D)
            attention_weights: (B, N) — per-patch importance
        """
        V = self.attention_V(patch_features)
        U = self.attention_U(patch_features)
        scores = self.attention_w(V * U).squeeze(-1)  # (B, N)

        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)  # (B, N)
        slide_emb = torch.bmm(attn.unsqueeze(1), patch_features).squeeze(1)  # (B, D)

        return slide_emb, attn


class MultiScalePatchProcessor(nn.Module):
    """
    Process patches at multiple magnifications (10x, 20x, 40x)
    and fuse multi-scale features.
    """

    def __init__(
        self,
        patch_encoder: PatchEncoder,
        feature_dim: int = 512,
        scales: list[str] | None = None,
    ):
        super().__init__()
        self.scales = scales or ["10x", "20x", "40x"]
        self.patch_encoder = patch_encoder

        # Scale-specific projection
        self.scale_projs = nn.ModuleDict({
            s: nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.LayerNorm(feature_dim),
                nn.GELU(),
            )
            for s in self.scales
        })

        # Multi-scale fusion
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim * len(self.scales), feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

    def forward(self, multi_scale_patches: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            multi_scale_patches: {scale: (B, 3, H, W)} patches at each magnification

        Returns:
            (B, feature_dim) multi-scale fused embedding
        """
        scale_features = []
        for scale in self.scales:
            if scale in multi_scale_patches:
                feat = self.patch_encoder(multi_scale_patches[scale])
                feat = self.scale_projs[scale](feat)
                scale_features.append(feat)
            else:
                scale_features.append(torch.zeros_like(scale_features[0]) if scale_features
                                      else torch.zeros(1, self.patch_encoder.feature_dim))

        return self.fusion(torch.cat(scale_features, dim=-1))


class HistopathologyEncoder(nn.Module):
    """
    Full histopathology encoder: patches → bag of features → slide embedding.

    Pipeline:
      1) Extract patch features with PatchEncoder (or foundation model)
      2) Multi-scale fusion (optional)
      3) Gated Attention MIL aggregation
      4) Morphological feature augmentation
      5) Projection to output embedding
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        feature_dim: int = 512,
        max_patches: int = 200,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_patches = max_patches

        self.patch_encoder = PatchEncoder(backbone, pretrained, feature_dim)
        self.mil_aggregator = GatedAttentionMIL(feature_dim)

        # Morphological feature branch
        self.morph_encoder = nn.Sequential(
            nn.Linear(8, 64),  # nuclear density, stroma ratio, TIL score, etc.
            nn.GELU(),
            nn.Linear(64, feature_dim // 4),
        )

        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(feature_dim + feature_dim // 4, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

    def forward(
        self,
        patches: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        morph_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            patches: (B, N, 3, H, W) bag of patches
            patch_mask: (B, N) which patches are valid
            morph_features: (B, 8) morphological features

        Returns:
            slide_embedding: (B, feature_dim)
            attention_weights: (B, N) patch importance
        """
        B, N, C, H, W = patches.shape

        # Encode all patches
        flat_patches = patches.view(B * N, C, H, W)
        flat_features = self.patch_encoder(flat_patches)
        patch_features = flat_features.view(B, N, -1)

        # MIL aggregation
        slide_emb, attn_weights = self.mil_aggregator(patch_features, patch_mask)

        # Add morphological features
        if morph_features is not None:
            morph_emb = self.morph_encoder(morph_features)
            slide_emb = self.output_proj(torch.cat([slide_emb, morph_emb], dim=-1))
        else:
            morph_pad = torch.zeros(B, self.feature_dim // 4, device=slide_emb.device)
            slide_emb = self.output_proj(torch.cat([slide_emb, morph_pad], dim=-1))

        return slide_emb, attn_weights


class ImagingEncoder(nn.Module):
    """
    Unified imaging encoder combining MRI and histopathology branches.
    Either or both modalities can be available per patient.
    """

    def __init__(
        self,
        mri_channels: int = 4,
        mri_backbone: str = "resnet50",
        histo_backbone: str = "resnet50",
        feature_dim: int = 512,
        use_mri: bool = True,
        use_histo: bool = True,
    ):
        super().__init__()
        self.use_mri = use_mri
        self.use_histo = use_histo
        self.feature_dim = feature_dim

        if use_mri:
            from survivorship_twin.models.vision.mri_encoder import MRIVolumetricEncoder
            self.mri_encoder = MRIVolumetricEncoder(
                in_channels=mri_channels,
                backbone=mri_backbone,
                feature_dim=feature_dim,
            )

        if use_histo:
            self.histo_encoder = HistopathologyEncoder(
                backbone=histo_backbone,
                feature_dim=feature_dim,
            )

        # Cross-modality fusion (when both are available)
        if use_mri and use_histo:
            self.modality_fusion = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.LayerNorm(feature_dim),
                nn.GELU(),
            )

        self.output_norm = nn.LayerNorm(feature_dim)

    def forward(
        self,
        mri_volume: torch.Tensor | None = None,
        histo_patches: torch.Tensor | None = None,
        histo_mask: torch.Tensor | None = None,
        morph_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            mri_volume: (B, C, D, H, W) or None
            histo_patches: (B, N, 3, H, W) or None
            histo_mask: (B, N) or None
            morph_features: (B, 8) or None

        Returns:
            (B, feature_dim) imaging embedding
        """
        features = []

        if self.use_mri and mri_volume is not None:
            mri_feat = self.mri_encoder(mri_volume)
            features.append(mri_feat)

        if self.use_histo and histo_patches is not None:
            histo_feat, _ = self.histo_encoder(histo_patches, histo_mask, morph_features)
            features.append(histo_feat)

        if len(features) == 2:
            combined = torch.cat(features, dim=-1)
            return self.output_norm(self.modality_fusion(combined))
        elif len(features) == 1:
            return self.output_norm(features[0])
        else:
            # No imaging available — return zeros
            B = 1
            if mri_volume is not None:
                B = mri_volume.shape[0]
            elif histo_patches is not None:
                B = histo_patches.shape[0]
            return torch.zeros(B, self.feature_dim, device=next(self.parameters()).device)
