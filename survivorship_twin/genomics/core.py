"""Genomic variant annotation, ClinVar/COSMIC cross-referencing, and TMB computation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class VariantRecord:
    """Single genomic variant."""
    chrom: str
    pos: int
    ref: str
    alt: str
    gene: str = ""
    consequence: str = ""
    pathogenicity: str = "VUS"
    clinvar_id: Optional[str] = None
    cosmic_id: Optional[str] = None
    allele_frequency: float = 0.0
    depth: int = 0


@dataclass
class PathwayScore:
    """Enrichment result for a single gene set."""
    pathway_name: str
    source: str
    enrichment_score: float
    normalised_score: float = 0.0
    p_value: float = 1.0
    leading_edge_genes: list[str] = field(default_factory=list)


@dataclass
class MutationalSignature:
    """Decomposed mutational-signature contribution."""
    signature_id: str
    contribution: float
    etiology: str = ""
    confidence: float = 0.0


@dataclass
class CopyNumberSegment:
    """Copy-number segment."""
    chrom: str
    start: int
    end: int
    log2_ratio: float
    call: str = "neutral"
    genes: list[str] = field(default_factory=list)


@dataclass
class GenomicProfile:
    """Complete genomic profile for a patient."""
    patient_id: str
    variants: list[VariantRecord] = field(default_factory=list)
    tmb: float = 0.0
    msi_status: str = "MSS"
    pathway_scores: list[PathwayScore] = field(default_factory=list)
    signatures: list[MutationalSignature] = field(default_factory=list)
    cna_segments: list[CopyNumberSegment] = field(default_factory=list)
    expression_embedding: Optional[list[float]] = None
    prs_score: Optional[float] = None


ACMG_LEVELS = ["benign", "likely_benign", "VUS", "likely_pathogenic", "pathogenic"]

_SBS_ETIOLOGY: dict[str, str] = {
    "SBS1": "spontaneous deamination (age-related)",
    "SBS2": "APOBEC activity",
    "SBS3": "defective HR (BRCA1/2)",
    "SBS4": "tobacco smoking",
    "SBS5": "clock-like (age-related)",
    "SBS6": "defective MMR",
    "SBS7a": "UV exposure",
    "SBS13": "APOBEC activity",
    "SBS17a": "5-FU treatment",
    "SBS18": "ROS damage",
}


# ── Variant Annotator ───────────────────────────────────────────────

class VariantAnnotator:
    """Annotate genomic variants with ClinVar / COSMIC clinical evidence."""

    def __init__(
        self,
        clinvar_db: Optional[dict[str, dict[str, Any]]] = None,
        cosmic_db: Optional[dict[str, dict[str, Any]]] = None,
    ):
        self.clinvar_db = clinvar_db or {}
        self.cosmic_db = cosmic_db or {}

    @staticmethod
    def _variant_key(v: VariantRecord) -> str:
        return f"{v.chrom}:{v.pos}:{v.ref}:{v.alt}"

    def annotate(
        self,
        variants: list[VariantRecord],
        genome_size_mb: float = 30.0,
    ) -> tuple[list[VariantRecord], float]:
        """Return (annotated_variants, tmb_per_mb)."""
        annotated: list[VariantRecord] = []
        coding_count = 0
        for v in variants:
            key = self._variant_key(v)
            if key in self.clinvar_db:
                entry = self.clinvar_db[key]
                v.clinvar_id = entry.get("id", v.clinvar_id)
                v.pathogenicity = entry.get("pathogenicity", v.pathogenicity)
            if key in self.cosmic_db:
                v.cosmic_id = self.cosmic_db[key].get("id", v.cosmic_id)
            if v.consequence not in ("synonymous", "intronic", "intergenic", ""):
                coding_count += 1
            annotated.append(v)
        tmb = coding_count / max(genome_size_mb, 0.01)
        logger.info("Annotated %d variants, TMB=%.1f mut/Mb", len(annotated), tmb)
        return annotated, tmb


# ── Pathway Scorer (ssGSEA-like) ────────────────────────────────────

class PathwayScorer:
    """Single-sample gene-set enrichment scoring (ssGSEA-like)."""

    def __init__(
        self,
        gene_sets: Optional[dict[str, list[str]]] = None,
        source: str = "hallmark",
        alpha: float = 0.25,
    ):
        self.gene_sets = gene_sets or {
            "HALLMARK_P53_PATHWAY": ["TP53", "MDM2", "CDKN1A", "BAX", "BBC3"],
            "HALLMARK_DNA_REPAIR": ["BRCA1", "BRCA2", "RAD51", "ATM", "CHEK2"],
            "HALLMARK_APOPTOSIS": ["BCL2", "BAX", "CASP3", "CASP9", "CYCS"],
            "HALLMARK_MYC_TARGETS": ["MYC", "CCND1", "CDK4", "E2F1", "RB1"],
            "HALLMARK_INFLAMMATORY_RESPONSE": ["IL6", "TNF", "NFKB1", "STAT3", "IL1B"],
        }
        self.source = source
        self.alpha = alpha

    def score(self, expression: dict[str, float]) -> list[PathwayScore]:
        """Compute enrichment scores for all gene sets."""
        sorted_genes = sorted(expression, key=expression.get, reverse=True)
        n = len(sorted_genes)
        rank_map = {g: i for i, g in enumerate(sorted_genes)}

        results: list[PathwayScore] = []
        for name, gene_set in self.gene_sets.items():
            hits = [g for g in gene_set if g in rank_map]
            if not hits:
                results.append(PathwayScore(name, self.source, 0.0))
                continue
            n_miss = n - len(hits)
            hit_set = set(hits)
            hit_weight = sum(abs(expression.get(g, 0.0)) ** self.alpha for g in hits)
            if hit_weight < 1e-12:
                results.append(PathwayScore(name, self.source, 0.0))
                continue
            running, max_dev = 0.0, 0.0
            for gene in sorted_genes:
                if gene in hit_set:
                    running += abs(expression.get(gene, 0.0)) ** self.alpha / hit_weight
                else:
                    running -= 1.0 / max(n_miss, 1)
                if abs(running) > abs(max_dev):
                    max_dev = running
            results.append(PathwayScore(name, self.source, float(max_dev),
                                        leading_edge_genes=hits))
        return results


# ── Polygenic Risk Calculator ───────────────────────────────────────

class PolygenicRiskCalculator:
    """Ancestry-aware polygenic risk score computation."""

    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
        ancestry_adjustment: Optional[dict[str, float]] = None,
    ):
        self.weights = weights or {}
        self.ancestry_adjustment = ancestry_adjustment or {}

    def compute(
        self, dosages: dict[str, float], ancestry: str = "EUR",
    ) -> tuple[float, float]:
        """Return (raw_score, adjusted_score)."""
        raw = sum(self.weights.get(snp, 0.0) * d for snp, d in dosages.items())
        shift = self.ancestry_adjustment.get(f"{ancestry}_mean", 0.0)
        scale = self.ancestry_adjustment.get(f"{ancestry}_sd", 1.0)
        adjusted = (raw - shift) / max(scale, 1e-8)
        return raw, adjusted


# ── Expression Reducer ──────────────────────────────────────────────

class ExpressionReducer:
    """PCA-based dimensionality reduction for gene-expression profiles."""

    def __init__(self, n_components: int = 64, log_transform: bool = True):
        self.n_components = n_components
        self.log_transform = log_transform
        self._mean: Optional[np.ndarray] = None
        self._components: Optional[np.ndarray] = None

    def fit(self, expression_matrix: np.ndarray) -> "ExpressionReducer":
        X = expression_matrix.astype(np.float64)
        if self.log_transform:
            X = np.log1p(np.maximum(X, 0))
        self._mean = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self._mean, full_matrices=False)
        self._components = Vt[: min(self.n_components, Vt.shape[0])]
        return self

    def transform(self, expression_matrix: np.ndarray) -> np.ndarray:
        if self._components is None or self._mean is None:
            raise RuntimeError("ExpressionReducer not fitted.")
        X = expression_matrix.astype(np.float64)
        if self.log_transform:
            X = np.log1p(np.maximum(X, 0))
        return (X - self._mean) @ self._components.T

    def fit_transform(self, expression_matrix: np.ndarray) -> np.ndarray:
        return self.fit(expression_matrix).transform(expression_matrix)


# ── Mutational Signature Engine ─────────────────────────────────────

class MutationalSignatureEngine:
    """SBS mutational-signature deconvolution via NNLS."""

    def __init__(
        self,
        reference_signatures: Optional[np.ndarray] = None,
        signature_names: Optional[list[str]] = None,
    ):
        if reference_signatures is not None:
            self.reference = reference_signatures
            self.sig_names = signature_names or [f"SBS{i}" for i in range(reference_signatures.shape[1])]
        else:
            rng = np.random.RandomState(42)
            self.reference = rng.dirichlet(np.ones(96), size=5).T
            self.sig_names = ["SBS1", "SBS2", "SBS3", "SBS5", "SBS13"]

    def deconvolve(
        self, spectrum: np.ndarray, min_contribution: float = 0.01,
    ) -> list[MutationalSignature]:
        from scipy.optimize import nnls

        spectrum = np.asarray(spectrum, dtype=np.float64).ravel()
        weights, _ = nnls(self.reference, spectrum)
        total = weights.sum()
        if total < 1e-12:
            return []
        fractions = weights / total
        results = [
            MutationalSignature(
                name, float(frac),
                etiology=_SBS_ETIOLOGY.get(name, "unknown"),
                confidence=float(min(1.0, frac * total / max(spectrum.sum(), 1))),
            )
            for name, frac in zip(self.sig_names, fractions)
            if frac >= min_contribution
        ]
        results.sort(key=lambda s: s.contribution, reverse=True)
        return results


# ── Copy Number Profiler ────────────────────────────────────────────

class CopyNumberProfiler:
    """Segment and arm-level copy-number summarisation."""

    GAIN_THRESHOLD = 0.3
    AMP_THRESHOLD = 1.0
    LOSS_THRESHOLD = -0.3
    DEEP_DEL_THRESHOLD = -1.0

    def classify_segments(self, segments: list[CopyNumberSegment]) -> list[CopyNumberSegment]:
        for seg in segments:
            if seg.log2_ratio >= self.AMP_THRESHOLD:
                seg.call = "amplification"
            elif seg.log2_ratio >= self.GAIN_THRESHOLD:
                seg.call = "gain"
            elif seg.log2_ratio <= self.DEEP_DEL_THRESHOLD:
                seg.call = "deep_deletion"
            elif seg.log2_ratio <= self.LOSS_THRESHOLD:
                seg.call = "loss"
            else:
                seg.call = "neutral"
        return segments

    def arm_level_summary(self, segments: list[CopyNumberSegment]) -> dict[str, str]:
        arm_vals: dict[str, list[float]] = {}
        for seg in segments:
            arm = f"{seg.chrom}p" if seg.start < (seg.end + seg.start) // 2 else f"{seg.chrom}q"
            length = max((seg.end - seg.start) // 1_000_000, 1)
            arm_vals.setdefault(arm, []).extend([seg.log2_ratio] * length)
        return {
            arm: ("gain" if np.mean(v) >= self.GAIN_THRESHOLD
                  else "loss" if np.mean(v) <= self.LOSS_THRESHOLD
                  else "neutral")
            for arm, v in arm_vals.items()
        }


# ── Genomic Feature Vector ──────────────────────────────────────────

class GenomicFeatureVector:
    """Encode GenomicProfile → fixed-length (128,) vector for the twin."""

    VECTOR_DIM = 128

    def encode(self, profile: GenomicProfile) -> np.ndarray:
        vec = np.zeros(self.VECTOR_DIM, dtype=np.float32)
        vec[0] = min(profile.tmb / 100.0, 1.0)
        vec[1] = 1.0 if profile.msi_status == "MSI-H" else 0.0
        vec[2] = float(profile.prs_score or 0) / 10.0
        for v in profile.variants:
            idx = ACMG_LEVELS.index(v.pathogenicity) if v.pathogenicity in ACMG_LEVELS else 2
            vec[3 + idx] += 1.0
        vec[3:8] /= max(len(profile.variants), 1)
        for i, ps in enumerate(profile.pathway_scores[:20]):
            vec[8 + i] = np.clip(ps.enrichment_score, -3.0, 3.0) / 3.0
        for i, sig in enumerate(profile.signatures[:20]):
            vec[28 + i] = sig.contribution
        total_len = sum(s.end - s.start for s in profile.cna_segments) or 1
        vec[48] = sum(s.end - s.start for s in profile.cna_segments if s.call in ("gain", "amplification")) / total_len
        vec[49] = sum(s.end - s.start for s in profile.cna_segments if s.call in ("loss", "deep_deletion")) / total_len
        if profile.expression_embedding:
            emb = np.array(profile.expression_embedding[:64], dtype=np.float32)
            vec[50: 50 + len(emb)] = emb
        return vec
