"""Pharmacogenomic decision-support: drug-gene interactions, metabolizer phenotyping, dose optimisation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class DrugGeneResult:
    """Single drug-gene interaction record."""
    drug: str
    gene: str
    diplotype: str = ""
    phenotype: str = ""  # ultra-rapid / normal / intermediate / poor
    guideline_source: str = ""  # CPIC / DPWG / FDA
    recommendation: str = ""
    evidence_level: str = ""  # 1A, 1B, 2A, 2B, 3, 4


@dataclass
class DoseRecommendation:
    """PK-model dose recommendation."""
    drug: str
    standard_dose_mg: float
    recommended_dose_mg: float
    adjustment_reason: str = ""
    confidence: float = 0.0


@dataclass
class InteractionResult:
    """Drug-drug interaction result."""
    drug_a: str
    drug_b: str
    severity: str = "minor"  # minor / moderate / major / contraindicated
    mechanism: str = ""
    clinical_effect: str = ""


# ── CYP450 Metabolizer Phenotyping ──────────────────────────────────

_CYP_ACTIVITY: dict[str, dict[str, float]] = {
    "CYP2D6": {"*1/*1": 2.0, "*1/*4": 1.0, "*4/*4": 0.0, "*1/*2": 2.0,
               "*2/*2": 2.0, "*1/*5": 1.0, "*5/*5": 0.0, "*1/*41": 1.5,
               "*1xN/*1": 3.0},
    "CYP2C19": {"*1/*1": 2.0, "*1/*2": 1.0, "*2/*2": 0.0, "*1/*17": 2.5,
                "*17/*17": 3.0, "*2/*17": 1.0},
    "CYP3A4": {"*1/*1": 2.0, "*1/*22": 1.5, "*22/*22": 1.0},
}

_PHENOTYPE_THRESHOLDS = [(0.0, "poor"), (0.5, "intermediate"), (1.5, "normal"), (2.5, "ultra-rapid")]


class MetabolizerPhenotyper:
    """Star-allele diplotype → metabolizer phenotype classification."""

    def __init__(self, activity_db: Optional[dict[str, dict[str, float]]] = None):
        self.activity_db = activity_db or _CYP_ACTIVITY

    def phenotype(self, gene: str, diplotype: str) -> tuple[str, float]:
        """Return (phenotype_label, activity_score)."""
        activity = self.activity_db.get(gene, {}).get(diplotype, 2.0)
        label = "normal"
        for threshold, name in _PHENOTYPE_THRESHOLDS:
            if activity >= threshold:
                label = name
        return label, activity


# ── Drug-Gene Interactor ────────────────────────────────────────────

_CPIC_GUIDELINES: list[dict[str, str]] = [
    {"drug": "tamoxifen", "gene": "CYP2D6", "poor": "avoid or use alternative",
     "intermediate": "consider dose increase or alternative", "normal": "standard dose",
     "ultra-rapid": "standard dose", "source": "CPIC", "level": "1A"},
    {"drug": "codeine", "gene": "CYP2D6", "poor": "avoid — ineffective",
     "intermediate": "reduce dose by 50%", "normal": "standard dose",
     "ultra-rapid": "avoid — toxicity risk", "source": "CPIC", "level": "1A"},
    {"drug": "fluorouracil", "gene": "DPYD", "poor": "contraindicated",
     "intermediate": "reduce dose 50%", "normal": "standard dose",
     "ultra-rapid": "standard dose", "source": "CPIC", "level": "1A"},
    {"drug": "irinotecan", "gene": "UGT1A1", "poor": "reduce dose 30%",
     "intermediate": "reduce dose 20%", "normal": "standard dose",
     "ultra-rapid": "standard dose", "source": "CPIC", "level": "1A"},
    {"drug": "mercaptopurine", "gene": "TPMT", "poor": "reduce dose 90%",
     "intermediate": "reduce dose 50%", "normal": "standard dose",
     "ultra-rapid": "standard dose", "source": "CPIC", "level": "1A"},
]


class DrugGeneInteractor:
    """CPIC-guided drug-gene interaction lookup."""

    def __init__(self, guidelines: Optional[list[dict[str, str]]] = None):
        self.guidelines = guidelines or _CPIC_GUIDELINES

    def lookup(self, drug: str, gene: str, phenotype: str) -> Optional[DrugGeneResult]:
        """Find guideline recommendation for a drug-gene-phenotype triple."""
        drug_lower = drug.lower()
        for g in self.guidelines:
            if g["drug"].lower() == drug_lower and g["gene"].upper() == gene.upper():
                rec = g.get(phenotype, g.get("normal", "standard dose"))
                return DrugGeneResult(
                    drug=drug, gene=gene, phenotype=phenotype,
                    recommendation=rec,
                    guideline_source=g.get("source", ""),
                    evidence_level=g.get("level", ""),
                )
        return None

    def screen_all(
        self, medications: list[str], genotypes: dict[str, str],
        phenotyper: Optional[MetabolizerPhenotyper] = None,
    ) -> list[DrugGeneResult]:
        """Screen all medications against available genotypes."""
        phenotyper = phenotyper or MetabolizerPhenotyper()
        results: list[DrugGeneResult] = []
        for drug in medications:
            for gene, diplotype in genotypes.items():
                pheno, _ = phenotyper.phenotype(gene, diplotype)
                result = self.lookup(drug, gene, pheno)
                if result:
                    result.diplotype = diplotype
                    results.append(result)
        return results


# ── Dose Optimiser ──────────────────────────────────────────────────

class DoseOptimiser:
    """PK-model-informed dosing adjustments based on metabolizer phenotype."""

    # Default dose adjustment multipliers by phenotype
    _ADJUSTMENTS: dict[str, float] = {
        "poor": 0.25,
        "intermediate": 0.5,
        "normal": 1.0,
        "ultra-rapid": 0.75,  # reduced due to toxicity risk for some drugs
    }

    def __init__(self, custom_adjustments: Optional[dict[str, dict[str, float]]] = None):
        self.custom = custom_adjustments or {}

    def recommend(
        self, drug: str, standard_dose_mg: float, phenotype: str,
    ) -> DoseRecommendation:
        """Compute adjusted dose."""
        if drug in self.custom:
            mult = self.custom[drug].get(phenotype, 1.0)
        else:
            mult = self._ADJUSTMENTS.get(phenotype, 1.0)
        adjusted = standard_dose_mg * mult
        reason = f"{phenotype} metabolizer → {mult:.0%} of standard" if mult != 1.0 else "standard dosing"
        return DoseRecommendation(
            drug=drug, standard_dose_mg=standard_dose_mg,
            recommended_dose_mg=round(adjusted, 1),
            adjustment_reason=reason, confidence=0.8 if mult != 1.0 else 1.0,
        )


# ── Genotype Risk Estimator ─────────────────────────────────────────

_GENOTYPE_TOXICITY_RISK: dict[str, dict[str, float]] = {
    "DPYD:poor": 0.95,
    "DPYD:intermediate": 0.50,
    "UGT1A1:poor": 0.70,
    "UGT1A1:intermediate": 0.35,
    "TPMT:poor": 0.90,
    "TPMT:intermediate": 0.45,
    "CYP2D6:ultra-rapid": 0.60,  # codeine → morphine toxicity
}


class GenotypeRiskEstimator:
    """Genotype-specific toxicity-risk prediction."""

    def __init__(self, risk_db: Optional[dict[str, float]] = None):
        self.risk_db: dict[str, float] = {}
        for key, val in (risk_db or _GENOTYPE_TOXICITY_RISK).items():
            self.risk_db[key] = val

    def estimate(self, gene: str, phenotype: str) -> float:
        """Return toxicity risk probability [0, 1]."""
        return self.risk_db.get(f"{gene}:{phenotype}", 0.05)


# ── Polypharmacy Checker ────────────────────────────────────────────

_KNOWN_DDIS: list[dict[str, str]] = [
    {"a": "tamoxifen", "b": "fluoxetine", "severity": "major",
     "mechanism": "CYP2D6 inhibition", "effect": "reduced tamoxifen efficacy"},
    {"a": "tamoxifen", "b": "paroxetine", "severity": "major",
     "mechanism": "CYP2D6 inhibition", "effect": "reduced tamoxifen efficacy"},
    {"a": "warfarin", "b": "fluorouracil", "severity": "major",
     "mechanism": "CYP2C9 inhibition", "effect": "increased bleeding risk"},
    {"a": "methotrexate", "b": "nsaids", "severity": "major",
     "mechanism": "reduced renal clearance", "effect": "methotrexate toxicity"},
    {"a": "doxorubicin", "b": "trastuzumab", "severity": "moderate",
     "mechanism": "additive cardiotoxicity", "effect": "increased LVEF decline risk"},
]


class PolypharmacyChecker:
    """Multi-drug interaction checking for the survivor medication list."""

    def __init__(self, interaction_db: Optional[list[dict[str, str]]] = None):
        self.interactions = interaction_db or _KNOWN_DDIS

    def check(self, medications: list[str]) -> list[InteractionResult]:
        """Screen medication list for known interactions."""
        meds_lower = {m.lower() for m in medications}
        results: list[InteractionResult] = []
        for ddi in self.interactions:
            if ddi["a"].lower() in meds_lower and ddi["b"].lower() in meds_lower:
                results.append(InteractionResult(
                    drug_a=ddi["a"], drug_b=ddi["b"],
                    severity=ddi.get("severity", "moderate"),
                    mechanism=ddi.get("mechanism", ""),
                    clinical_effect=ddi.get("effect", ""),
                ))
        results.sort(key=lambda r: {"contraindicated": 0, "major": 1, "moderate": 2, "minor": 3}.get(r.severity, 4))
        return results


# ── PGx Feature Vector ──────────────────────────────────────────────

class PGxFeatureVector:
    """Encode pharmacogenomic state into a fixed-length numeric vector."""

    VECTOR_DIM = 32
    _GENE_ORDER = ["CYP2D6", "CYP2C19", "CYP3A4", "DPYD", "UGT1A1", "TPMT"]

    def encode(
        self, genotypes: dict[str, str],
        phenotyper: Optional[MetabolizerPhenotyper] = None,
    ) -> list[float]:
        """Return a (32,) feature list."""
        phenotyper = phenotyper or MetabolizerPhenotyper()
        vec = [0.0] * self.VECTOR_DIM
        for i, gene in enumerate(self._GENE_ORDER):
            if gene in genotypes:
                _, activity = phenotyper.phenotype(gene, genotypes[gene])
                vec[i * 2] = activity / 3.0  # normalised activity score
                vec[i * 2 + 1] = 1.0  # genotype available flag
        return vec
