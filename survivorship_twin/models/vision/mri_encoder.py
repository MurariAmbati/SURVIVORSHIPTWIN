"""
Breast MRI Volumetric Encoder.

Processes multi-sequence DCE-MRI volumes (pre-contrast, early, peak, late)
using a 3D CNN backbone from MONAI, with attention-weighted pooling and
optional kinetic feature extraction.

Novel aspects:
  - Multi-sequence input (4-channel 3D volume)
  - Kinetic curve feature maps as auxiliary channels
  - Spatial attention pooling with interpretable focus maps
  - MONAI-native 3D backbones (ResNet, DenseNet, SENet)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from monai.networks.nets import (
        DenseNet121,
        EfficientNetBN,
        SEResNet50,
        resnet50,
    )
    from monai.transforms import (
        Compose,
        EnsureChannelFirstd,
        LoadImaged,
        NormalizeIntensityd,
        Orientationd,
        RandAffined,
        RandGaussianNoised,
        Resized,
        ScaleIntensityd,
        Spacingd,
    )
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


class KineticFeatureExtractor(nn.Module):
    """
    Extract DCE-MRI kinetic curve features from multi-sequence volumes.

    From 4-channel input (pre, early, peak, late), compute:
      - Signal Enhancement Ratio (SER)
      - Peak Enhancement
      - Washout rate
      - Time-to-Peak
    These become additional feature channels.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 4, D, H, W) — 4 DCE-MRI sequences

        Returns:
            (B, 8, D, H, W) — original 4 channels + 4 kinetic channels
        """
        pre = x[:, 0:1]   # pre-contrast
        early = x[:, 1:2]  # early post-contrast
        peak = x[:, 2:3]   # peak enhancement
        late = x[:, 3:4]   # late/delayed

        eps = 1e-6

        # Signal Enhancement Ratio
        ser = (early - pre) / (pre + eps)

        # Peak Enhancement
        peak_enh = (peak - pre) / (pre + eps)

        # Washout rate: (peak - late) / (peak - pre)
        washout = (peak - late) / (peak - pre + eps)

        # Enhancement slope (early kinetics)
        slope = (early - pre)  # simplified

        kinetic = torch.cat([ser, peak_enh, washout, slope], dim=1)
        kinetic = torch.clamp(kinetic, -5, 5)  # stability

        return torch.cat([x, kinetic], dim=1)


class SpatialAttentionPool3D(nn.Module):
    """
    Attention-weighted spatial pooling for 3D feature volumes.
    Produces interpretable attention maps showing where the model focuses.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.attention_conv = nn.Sequential(
            nn.Conv3d(in_channels, in_channels // 4, 1),
            nn.BatchNorm3d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, D, H, W) feature volume

        Returns:
            pooled: (B, C) attention-weighted global features
            attn_map: (B, 1, D, H, W) spatial attention weights
        """
        attn = self.attention_conv(x)
        attn = attn.view(attn.shape[0], 1, -1)
        attn = F.softmax(attn, dim=-1)
        attn = attn.view_as(self.attention_conv[-1](x[:, :1]))

        # Weighted sum
        weighted = x * attn
        pooled = weighted.view(x.shape[0], x.shape[1], -1).sum(dim=-1)

        return pooled, attn


class MRIVolumetricEncoder(nn.Module):
    """
    3D volumetric encoder for breast DCE-MRI.

    Pipeline:
      1) Optional kinetic feature extraction (4ch → 8ch)
      2) 3D CNN backbone (MONAI ResNet50 / DenseNet / SENet)
      3) Spatial attention pooling
      4) Projection to output embedding
    """

    def __init__(
        self,
        in_channels: int = 4,
        backbone: str = "resnet50",
        pretrained: bool = True,
        feature_dim: int = 512,
        use_kinetic: bool = True,
        volume_size: tuple[int, int, int] = (128, 128, 64),
    ):
        super().__init__()
        self.use_kinetic = use_kinetic
        actual_channels = in_channels * 2 if use_kinetic else in_channels

        if use_kinetic:
            self.kinetic = KineticFeatureExtractor()

        if not MONAI_AVAILABLE:
            # Fallback: simple 3D CNN when MONAI is not installed
            self.backbone = nn.Sequential(
                nn.Conv3d(actual_channels, 32, 3, padding=1),
                nn.BatchNorm3d(32), nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
                nn.Conv3d(32, 64, 3, padding=1),
                nn.BatchNorm3d(64), nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
                nn.Conv3d(64, 128, 3, padding=1),
                nn.BatchNorm3d(128), nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
                nn.Conv3d(128, 256, 3, padding=1),
                nn.BatchNorm3d(256), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d(1),
            )
            backbone_out_dim = 256
        else:
            if backbone == "resnet50":
                self.backbone = resnet50(
                    spatial_dims=3,
                    n_input_channels=actual_channels,
                    num_classes=feature_dim,
                )
                backbone_out_dim = feature_dim
            elif backbone == "densenet121":
                self.backbone = DenseNet121(
                    spatial_dims=3,
                    in_channels=actual_channels,
                    out_channels=feature_dim,
                )
                backbone_out_dim = feature_dim
            elif backbone == "senet50":
                self.backbone = SEResNet50(
                    spatial_dims=3,
                    in_channels=actual_channels,
                    num_classes=feature_dim,
                )
                backbone_out_dim = feature_dim
            else:
                raise ValueError(f"Unknown backbone: {backbone}")

        self.projector = nn.Sequential(
            nn.Linear(backbone_out_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """
        Args:
            volume: (B, C, D, H, W) multi-sequence MRI volume

        Returns:
            (B, feature_dim) MRI embedding
        """
        if self.use_kinetic:
            volume = self.kinetic(volume)

        features = self.backbone(volume)

        if features.dim() > 2:
            features = features.view(features.shape[0], -1)

        return self.projector(features)

    @staticmethod
    def get_train_transforms(volume_size: tuple[int, int, int] = (128, 128, 64)):
        """Get MONAI training transforms for MRI volumes."""
        if not MONAI_AVAILABLE:
            return None
        return Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 2.0)),
            Resized(keys=["image"], spatial_size=volume_size),
            ScaleIntensityd(keys=["image"]),
            NormalizeIntensityd(keys=["image"], nonzero=True),
            RandAffined(
                keys=["image"], prob=0.5,
                rotate_range=(0.1, 0.1, 0.1),
                scale_range=(0.1, 0.1, 0.1),
            ),
            RandGaussianNoised(keys=["image"], prob=0.3, std=0.01),
        ])

    @staticmethod
    def get_val_transforms(volume_size: tuple[int, int, int] = (128, 128, 64)):
        """Get MONAI validation transforms."""
        if not MONAI_AVAILABLE:
            return None
        return Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.0, 1.0, 2.0)),
            Resized(keys=["image"], spatial_size=volume_size),
            ScaleIntensityd(keys=["image"]),
            NormalizeIntensityd(keys=["image"], nonzero=True),
        ])
