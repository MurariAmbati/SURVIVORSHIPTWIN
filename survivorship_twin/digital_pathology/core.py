"""Whole-slide image analysis: tiling, TIL scoring, TME profiling, stain normalisation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class Tile:
    """A single tile extracted from a WSI."""
    x: int
    y: int
    level: int
    size: int
    tissue_fraction: float = 0.0
    image: Optional[np.ndarray] = None  # (H, W, 3) RGB


@dataclass
class CellDetection:
    """Detected cell in a histology tile."""
    x: float
    y: float
    cell_type: str = "unknown"  # epithelial / lymphocyte / stromal / other
    confidence: float = 0.0


@dataclass
class TILResult:
    """Tumour-infiltrating lymphocyte assessment."""
    stromal_til_percent: float
    intratumoral_til_percent: float
    til_density_per_mm2: float
    confidence: float = 0.0


@dataclass
class TMEProfile:
    """Tumour microenvironment profile."""
    epithelial_fraction: float = 0.0
    immune_fraction: float = 0.0
    stromal_fraction: float = 0.0
    tme_class: str = "unknown"  # inflamed / excluded / desert
    spatial_score: float = 0.0


# ── WSI Tiler ───────────────────────────────────────────────────────

class WSITiler:
    """Extract tiles from a whole-slide image with tissue detection."""

    def __init__(
        self,
        tile_size: int = 256,
        level: int = 0,
        tissue_threshold: float = 0.5,
        overlap: int = 0,
    ):
        self.tile_size = tile_size
        self.level = level
        self.tissue_threshold = tissue_threshold
        self.overlap = overlap

    @staticmethod
    def _tissue_mask(thumbnail: np.ndarray, threshold: int = 200) -> np.ndarray:
        """Simple Otsu-like tissue detection on a thumbnail."""
        if thumbnail.ndim == 3:
            gray = np.mean(thumbnail[:, :, :3], axis=2)
        else:
            gray = thumbnail.astype(np.float64)
        return (gray < threshold).astype(np.uint8)

    def tile(self, slide_image: np.ndarray) -> list[Tile]:
        """Extract tiles from an (H, W, 3) image array."""
        h, w = slide_image.shape[:2]
        step = self.tile_size - self.overlap
        tissue_mask = self._tissue_mask(slide_image)

        tiles: list[Tile] = []
        for y in range(0, h - self.tile_size + 1, step):
            for x in range(0, w - self.tile_size + 1, step):
                region_mask = tissue_mask[y: y + self.tile_size, x: x + self.tile_size]
                tissue_frac = float(np.mean(region_mask))
                if tissue_frac >= self.tissue_threshold:
                    tile_img = slide_image[y: y + self.tile_size, x: x + self.tile_size]
                    tiles.append(Tile(x, y, self.level, self.tile_size, tissue_frac, tile_img))
        logger.info("Extracted %d tiles (%.0f%% tissue threshold)", len(tiles), self.tissue_threshold * 100)
        return tiles


# ── TIL Scorer ──────────────────────────────────────────────────────

class TILScorer:
    """Stromal TIL density estimation from cell detections."""

    def __init__(self, lymphocyte_diameter_um: float = 7.0):
        self.lymphocyte_diameter = lymphocyte_diameter_um

    def score(
        self,
        cells: list[CellDetection],
        stromal_area_mm2: float = 1.0,
        tumor_area_mm2: float = 1.0,
    ) -> TILResult:
        """Compute TIL metrics from cell detections."""
        lymphocytes = [c for c in cells if c.cell_type == "lymphocyte"]
        stromal_cells = [c for c in cells if c.cell_type == "stromal"]
        epithelial_cells = [c for c in cells if c.cell_type == "epithelial"]

        total_stromal = len(stromal_cells) + len([l for l in lymphocytes])
        stromal_til = len(lymphocytes) / max(total_stromal, 1) * 100

        intratumoral_til = 0.0
        if epithelial_cells:
            # Simple: fraction of lymphocytes near epithelial cells
            intratumoral_til = min(len(lymphocytes) / max(len(epithelial_cells), 1) * 100, 100)

        density = len(lymphocytes) / max(stromal_area_mm2, 0.01)

        return TILResult(
            stromal_til_percent=float(stromal_til),
            intratumoral_til_percent=float(intratumoral_til),
            til_density_per_mm2=float(density),
            confidence=0.8 if len(cells) > 100 else 0.5,
        )


# ── Mitosis Detector ────────────────────────────────────────────────

class MitosisDetector:
    """Mitotic figure detection and counting from tile patches."""

    def __init__(self, confidence_threshold: float = 0.5):
        self.threshold = confidence_threshold

    def detect_in_tile(self, tile_image: np.ndarray) -> list[tuple[int, int, float]]:
        """Detect mitoses in a single tile. Returns [(x, y, confidence)]."""
        # Heuristic: detect dark, small, round blobs as mitosis candidates
        if tile_image.ndim == 3:
            gray = np.mean(tile_image[:, :, :3], axis=2)
        else:
            gray = tile_image.astype(np.float64)
        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray)) + 1e-8

        # Simple threshold-based detection
        dark_mask = gray < (mean_val - 1.5 * std_val)
        coords = np.argwhere(dark_mask)
        # Cluster nearby dark pixels
        detections: list[tuple[int, int, float]] = []
        if len(coords) > 0:
            # Simple grid-based clustering
            grid_size = 16
            visited = set()
            for y, x in coords:
                cell = (y // grid_size, x // grid_size)
                if cell not in visited:
                    visited.add(cell)
                    conf = float(1.0 - gray[y, x] / max(mean_val, 1))
                    if conf >= self.threshold:
                        detections.append((int(x), int(y), conf))
        return detections

    def count_per_10hpf(
        self, tiles: list[Tile], mm2_per_hpf: float = 0.196,
    ) -> tuple[int, float]:
        """Return (mitotic_count, per_10_hpf) from a list of tiles."""
        total_detections = 0
        total_area_mm2 = 0.0
        for tile in tiles:
            if tile.image is not None:
                dets = self.detect_in_tile(tile.image)
                total_detections += len(dets)
                # Assume 0.5 µm/pixel at level 0
                tile_area = (tile.size * 0.0005) ** 2
                total_area_mm2 += tile_area
        hpf_count = total_area_mm2 / max(mm2_per_hpf, 0.01)
        per_10 = total_detections / max(hpf_count / 10, 0.01) if hpf_count > 0 else 0.0
        return total_detections, float(per_10)


# ── TME Profiler ────────────────────────────────────────────────────

class TMEProfiler:
    """Tumour microenvironment classification from cell detections."""

    def profile(self, cells: list[CellDetection]) -> TMEProfile:
        """Classify TME from cell-type counts and spatial distribution."""
        if not cells:
            return TMEProfile(tme_class="unknown")

        type_counts: dict[str, int] = {}
        for c in cells:
            type_counts[c.cell_type] = type_counts.get(c.cell_type, 0) + 1

        total = max(len(cells), 1)
        epi_frac = type_counts.get("epithelial", 0) / total
        imm_frac = type_counts.get("lymphocyte", 0) / total
        strom_frac = type_counts.get("stromal", 0) / total

        # Classify TME
        if imm_frac > 0.20:
            tme_class = "inflamed"
        elif imm_frac > 0.05:
            tme_class = "excluded"
        else:
            tme_class = "desert"

        return TMEProfile(
            epithelial_fraction=float(epi_frac),
            immune_fraction=float(imm_frac),
            stromal_fraction=float(strom_frac),
            tme_class=tme_class,
            spatial_score=float(imm_frac * (1 - strom_frac)),
        )


# ── Stain Normaliser ────────────────────────────────────────────────

class StainNormaliser:
    """Macenko-style H&E stain normalisation."""

    def __init__(self):
        self._target_stain_matrix: Optional[np.ndarray] = None
        self._target_concentrations_99: Optional[np.ndarray] = None

    def _od(self, rgb: np.ndarray) -> np.ndarray:
        """Convert RGB image to optical density."""
        rgb = rgb.astype(np.float64) / 255.0
        rgb = np.clip(rgb, 1e-6, 1.0)
        return -np.log(rgb)

    def _rgb(self, od: np.ndarray) -> np.ndarray:
        """Convert optical density back to RGB [0, 255]."""
        return np.clip(np.exp(-od) * 255, 0, 255).astype(np.uint8)

    def fit(self, target_image: np.ndarray) -> "StainNormaliser":
        """Learn stain matrix from a target / reference image."""
        od = self._od(target_image).reshape(-1, 3)
        # Filter background
        mask = od.sum(axis=1) > 0.15
        od = od[mask]
        if od.shape[0] < 10:
            self._target_stain_matrix = np.eye(3, 2)
            self._target_concentrations_99 = np.ones(2)
            return self

        _, _, Vt = np.linalg.svd(od, full_matrices=False)
        plane = od @ Vt[:2].T
        angles = np.arctan2(plane[:, 1], plane[:, 0])
        min_a, max_a = np.percentile(angles, [1, 99])

        vec1 = np.array([np.cos(min_a), np.sin(min_a)])
        vec2 = np.array([np.cos(max_a), np.sin(max_a)])
        stain_od = np.column_stack([Vt[:2].T @ vec1, Vt[:2].T @ vec2])

        # Ensure H channel is first (longer wavelength absorption)
        if stain_od[0, 0] < stain_od[0, 1]:
            stain_od = stain_od[:, ::-1]

        norm = np.linalg.norm(stain_od, axis=0, keepdims=True) + 1e-8
        self._target_stain_matrix = stain_od / norm

        concentrations = np.linalg.lstsq(self._target_stain_matrix, od.T, rcond=None)[0]
        self._target_concentrations_99 = np.percentile(concentrations, 99, axis=1)
        return self

    def transform(self, source_image: np.ndarray) -> np.ndarray:
        """Normalise a source image to match the target stain profile."""
        if self._target_stain_matrix is None:
            return source_image

        od = self._od(source_image).reshape(-1, 3)
        mask = od.sum(axis=1) > 0.15

        if mask.sum() < 10:
            return source_image

        od_tissue = od[mask]
        _, _, Vt = np.linalg.svd(od_tissue, full_matrices=False)
        plane = od_tissue @ Vt[:2].T
        angles = np.arctan2(plane[:, 1], plane[:, 0])
        min_a, max_a = np.percentile(angles, [1, 99])

        vec1 = np.array([np.cos(min_a), np.sin(min_a)])
        vec2 = np.array([np.cos(max_a), np.sin(max_a)])
        src_stain = np.column_stack([Vt[:2].T @ vec1, Vt[:2].T @ vec2])
        if src_stain[0, 0] < src_stain[0, 1]:
            src_stain = src_stain[:, ::-1]
        src_norm = np.linalg.norm(src_stain, axis=0, keepdims=True) + 1e-8
        src_stain = src_stain / src_norm

        concentrations = np.linalg.lstsq(src_stain, od.T, rcond=None)[0]
        src_99 = np.percentile(concentrations[:, mask], 99, axis=1).reshape(-1, 1) + 1e-8
        concentrations *= (self._target_concentrations_99.reshape(-1, 1) / src_99)
        od_norm = self._target_stain_matrix @ concentrations

        result = self._rgb(od_norm.T.reshape(source_image.shape))
        return result


# ── Pathology Report Parser ─────────────────────────────────────────

class PathologyReportParser:
    """Rule-based extraction of synoptic elements from pathology text."""

    _PATTERNS: dict[str, list[str]] = {
        "margin_status": ["margins positive", "margins negative", "margins clear",
                          "close margin", "involved margin"],
        "lvi": ["lymphovascular invasion present", "lvi present",
                "lymphovascular invasion absent", "lvi absent", "lvi not identified"],
        "pni": ["perineural invasion present", "pni present",
                "perineural invasion absent", "pni absent", "pni not identified"],
        "grade": ["grade 1", "grade 2", "grade 3", "well differentiated",
                  "moderately differentiated", "poorly differentiated"],
    }

    def parse(self, text: str) -> dict[str, Optional[str]]:
        """Extract synoptic elements from narrative pathology text."""
        text_lower = text.lower()
        findings: dict[str, Optional[str]] = {}
        for element, patterns in self._PATTERNS.items():
            findings[element] = None
            for pattern in patterns:
                if pattern in text_lower:
                    findings[element] = pattern
                    break
        return findings
