"""Quantitative imaging feature extraction: shape, texture, wavelet, delta-radiomics."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class RadiomicsResult:
    """Feature extraction result for a single ROI."""
    patient_id: str
    roi_label: str = "tumor"
    shape_features: dict[str, float] = field(default_factory=dict)
    first_order_features: dict[str, float] = field(default_factory=dict)
    texture_features: dict[str, float] = field(default_factory=dict)
    wavelet_features: dict[str, float] = field(default_factory=dict)


@dataclass
class DeltaRadiomicsResult:
    """Change in radiomics features between two time-points."""
    patient_id: str
    baseline_day: int
    followup_day: int
    delta_features: dict[str, float] = field(default_factory=dict)
    response_category: str = ""  # CR / PR / SD / PD


# ── Volume Ingest ───────────────────────────────────────────────────

class DicomIngester:
    """DICOM series → standardised numpy volume."""

    def __init__(self, target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.target_spacing = target_spacing

    def load(self, volume: np.ndarray, spacing: tuple[float, ...] = (1.0, 1.0, 1.0)) -> np.ndarray:
        """Resample volume to target spacing via trilinear interpolation."""
        if np.allclose(spacing, self.target_spacing):
            return volume.astype(np.float32)
        from scipy.ndimage import zoom
        factors = tuple(s / t for s, t in zip(spacing, self.target_spacing))
        resampled = zoom(volume.astype(np.float64), factors, order=1)
        return resampled.astype(np.float32)

    @staticmethod
    def zscore_normalise(volume: np.ndarray) -> np.ndarray:
        """Intensity z-score normalisation."""
        mu = float(np.mean(volume))
        sigma = float(np.std(volume)) + 1e-8
        return ((volume - mu) / sigma).astype(np.float32)


class NiftiIngester:
    """NIfTI loader with resampling (delegates to DicomIngester internally)."""

    def __init__(self, target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self._ingester = DicomIngester(target_spacing)

    def load(self, volume: np.ndarray, affine_spacing: tuple[float, ...] = (1.0, 1.0, 1.0)) -> np.ndarray:
        return self._ingester.load(volume, affine_spacing)


# ── Shape Extractor ─────────────────────────────────────────────────

class ShapeExtractor:
    """3-D shape descriptors from a binary mask volume."""

    def extract(self, mask: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> dict[str, float]:
        """Compute shape features from a 3-D binary mask."""
        voxel_vol = float(np.prod(spacing))
        n_voxels = int(np.sum(mask > 0))
        volume = n_voxels * voxel_vol

        # Surface area (approximate via voxel face counting)
        padded = np.pad(mask > 0, 1, mode="constant", constant_values=0)
        surface_voxels = 0
        for axis in range(3):
            diff = np.diff(padded.astype(np.int8), axis=axis)
            surface_voxels += int(np.sum(np.abs(diff)))
        face_area = float(np.mean([spacing[0] * spacing[1],
                                   spacing[0] * spacing[2],
                                   spacing[1] * spacing[2]]))
        surface_area = surface_voxels * face_area

        # Sphericity
        sphericity = 0.0
        if volume > 0 and surface_area > 0:
            sphericity = (np.pi ** (1 / 3) * (6 * volume) ** (2 / 3)) / surface_area

        # Bounding box diameters
        coords = np.argwhere(mask > 0)
        if len(coords) == 0:
            return {"volume_mm3": 0.0, "surface_area_mm2": 0.0, "sphericity": 0.0,
                    "max_3d_diameter_mm": 0.0, "elongation": 0.0}

        phys_coords = coords * np.array(spacing)
        max_diameter = float(np.max(np.ptp(phys_coords, axis=0)))

        # Elongation from PCA
        centered = phys_coords - phys_coords.mean(axis=0)
        cov = np.cov(centered.T) if centered.shape[0] > 1 else np.eye(3)
        eigenvalues = np.sort(np.linalg.eigvalsh(cov))[::-1]
        elongation = float(np.sqrt(eigenvalues[1] / max(eigenvalues[0], 1e-8))) if eigenvalues[0] > 1e-8 else 0.0

        return {
            "volume_mm3": volume,
            "surface_area_mm2": surface_area,
            "sphericity": float(sphericity),
            "max_3d_diameter_mm": max_diameter,
            "elongation": elongation,
        }


# ── Texture Extractor ───────────────────────────────────────────────

class TextureExtractor:
    """GLCM-based texture features from a 3-D volume ROI."""

    def __init__(self, distances: list[int] = None, n_levels: int = 32):
        self.distances = distances or [1]
        self.n_levels = n_levels

    def _quantise(self, roi: np.ndarray) -> np.ndarray:
        """Quantise intensities to discrete levels."""
        roi = roi.astype(np.float64)
        mn, mx = float(np.min(roi)), float(np.max(roi))
        if mx - mn < 1e-8:
            return np.zeros_like(roi, dtype=np.int32)
        return np.clip(((roi - mn) / (mx - mn) * (self.n_levels - 1)).astype(np.int32), 0, self.n_levels - 1)

    def _glcm_2d(self, slice_q: np.ndarray, distance: int) -> np.ndarray:
        """Compute 2-D GLCM for a single slice at given distance (horizontal)."""
        glcm = np.zeros((self.n_levels, self.n_levels), dtype=np.float64)
        rows, cols = slice_q.shape
        for r in range(rows):
            for c in range(cols - distance):
                i, j = int(slice_q[r, c]), int(slice_q[r, c + distance])
                glcm[i, j] += 1
                glcm[j, i] += 1
        total = glcm.sum()
        if total > 0:
            glcm /= total
        return glcm

    def extract(self, volume: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        """Compute GLCM features averaged over axial slices."""
        roi = volume[mask > 0]
        if roi.size == 0:
            return {"contrast": 0.0, "energy": 0.0, "entropy": 0.0,
                    "homogeneity": 0.0, "correlation": 0.0}

        # Use middle axial slices for efficiency
        z_indices = np.unique(np.argwhere(mask > 0)[:, 0])
        if len(z_indices) > 10:
            z_indices = z_indices[len(z_indices) // 4: 3 * len(z_indices) // 4]

        contrast_list, energy_list, entropy_list, homog_list, corr_list = [], [], [], [], []

        for z in z_indices:
            s = volume[z]
            m = mask[z]
            if m.sum() == 0:
                continue
            q = self._quantise(s * m)
            for d in self.distances:
                glcm = self._glcm_2d(q, d)
                i_idx, j_idx = np.meshgrid(range(self.n_levels), range(self.n_levels), indexing="ij")
                diff = (i_idx - j_idx).astype(np.float64)

                contrast_list.append(float(np.sum(glcm * diff ** 2)))
                energy_list.append(float(np.sum(glcm ** 2)))
                log_glcm = np.where(glcm > 0, np.log2(glcm + 1e-12), 0.0)
                entropy_list.append(float(-np.sum(glcm * log_glcm)))
                homog_list.append(float(np.sum(glcm / (1.0 + np.abs(diff)))))

                mu_i = np.sum(i_idx * glcm)
                mu_j = np.sum(j_idx * glcm)
                std_i = np.sqrt(np.sum((i_idx - mu_i) ** 2 * glcm)) + 1e-8
                std_j = np.sqrt(np.sum((j_idx - mu_j) ** 2 * glcm)) + 1e-8
                corr_list.append(float(np.sum((i_idx - mu_i) * (j_idx - mu_j) * glcm) / (std_i * std_j)))

        return {
            "contrast": float(np.mean(contrast_list)) if contrast_list else 0.0,
            "energy": float(np.mean(energy_list)) if energy_list else 0.0,
            "entropy": float(np.mean(entropy_list)) if entropy_list else 0.0,
            "homogeneity": float(np.mean(homog_list)) if homog_list else 0.0,
            "correlation": float(np.mean(corr_list)) if corr_list else 0.0,
        }


# ── Wavelet Extractor ───────────────────────────────────────────────

class WaveletExtractor:
    """Multi-level wavelet decomposition features (Haar-like)."""

    def __init__(self, levels: int = 2):
        self.levels = levels

    def _haar_1d(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Single-level 1-D Haar transform."""
        n = len(signal) - len(signal) % 2
        s = signal[:n].reshape(-1, 2)
        approx = s.mean(axis=1)
        detail = s[:, 0] - s[:, 1]
        return approx, detail

    def extract(self, volume: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        """Extract wavelet-domain statistics from masked ROI."""
        roi = volume[mask > 0].astype(np.float64)
        if roi.size < 4:
            return {f"wavelet_L{l}_{stat}": 0.0
                    for l in range(1, self.levels + 1)
                    for stat in ("mean", "std", "energy")}

        features: dict[str, float] = {}
        signal = roi.copy()
        for level in range(1, self.levels + 1):
            approx, detail = self._haar_1d(signal)
            features[f"wavelet_L{level}_mean"] = float(np.mean(np.abs(detail)))
            features[f"wavelet_L{level}_std"] = float(np.std(detail))
            features[f"wavelet_L{level}_energy"] = float(np.sum(detail ** 2))
            signal = approx
            if len(signal) < 4:
                break
        return features


# ── Delta Radiomics Engine ──────────────────────────────────────────

class DeltaRadiomicsEngine:
    """Longitudinal feature differencing between time-points."""

    RECIST_THRESHOLDS = {"CR": -1.0, "PR": -0.30, "SD": 0.20}

    def compute_delta(
        self,
        baseline: RadiomicsResult,
        followup: RadiomicsResult,
        baseline_day: int = 0,
        followup_day: int = 90,
    ) -> DeltaRadiomicsResult:
        """Compute relative change for each shared feature."""
        delta: dict[str, float] = {}
        for feature_set in ("shape_features", "first_order_features", "texture_features", "wavelet_features"):
            base_feats = getattr(baseline, feature_set)
            fu_feats = getattr(followup, feature_set)
            for key in base_feats:
                if key in fu_feats:
                    bv = base_feats[key]
                    fv = fu_feats[key]
                    delta[f"delta_{key}"] = (fv - bv) / max(abs(bv), 1e-8)

        # RECIST-like categorisation based on volume change
        vol_delta = delta.get("delta_volume_mm3", 0.0)
        if vol_delta <= self.RECIST_THRESHOLDS["CR"]:
            response = "CR"
        elif vol_delta <= self.RECIST_THRESHOLDS["PR"]:
            response = "PR"
        elif vol_delta <= self.RECIST_THRESHOLDS["SD"]:
            response = "SD"
        else:
            response = "PD"

        return DeltaRadiomicsResult(
            patient_id=baseline.patient_id,
            baseline_day=baseline_day, followup_day=followup_day,
            delta_features=delta, response_category=response,
        )


# ── Radiomics Feature Vector ───────────────────────────────────────

class RadiomicsFeatureVector:
    """Encode RadiomicsResult → fixed-length vector for the twin."""

    VECTOR_DIM = 64

    def encode(self, result: RadiomicsResult) -> np.ndarray:
        vec = np.zeros(self.VECTOR_DIM, dtype=np.float32)
        idx = 0
        for feat_dict in (result.shape_features, result.first_order_features,
                          result.texture_features, result.wavelet_features):
            for val in feat_dict.values():
                if idx < self.VECTOR_DIM:
                    vec[idx] = float(val)
                    idx += 1
        return vec
