"""Comorbidity index computation, interaction graphs, and adjusted prognostication."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class ComorbidityCategory:
    """A single comorbidity category with weight."""
    name: str
    weight: int
    icd_codes: list[str] = field(default_factory=list)
    present: bool = False


@dataclass
class ComorbidityResult:
    """Full comorbidity assessment."""
    index_name: str
    score: int
    categories_present: list[str] = field(default_factory=list)
    estimated_10yr_survival: Optional[float] = None


@dataclass
class FrailtyResult:
    """Frailty index result."""
    deficit_count: int
    total_assessed: int
    frailty_index: float
    category: str  # robust / pre-frail / frail


# ── Charlson Calculator ─────────────────────────────────────────────

_CHARLSON_CATEGORIES: list[tuple[str, int, list[str]]] = [
    ("myocardial_infarction", 1, ["I21", "I22", "I25.2"]),
    ("congestive_heart_failure", 1, ["I50", "I11.0", "I13.0", "I13.2"]),
    ("peripheral_vascular", 1, ["I70", "I71", "I73.9", "I77.1"]),
    ("cerebrovascular", 1, ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "G45", "G46"]),
    ("dementia", 1, ["F00", "F01", "F02", "F03", "G30"]),
    ("chronic_pulmonary", 1, ["J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47"]),
    ("rheumatic", 1, ["M05", "M06", "M31.5", "M32", "M33", "M34", "M35.1"]),
    ("peptic_ulcer", 1, ["K25", "K26", "K27", "K28"]),
    ("mild_liver", 1, ["B18", "K70.0", "K70.1", "K70.2", "K70.3", "K73", "K74"]),
    ("diabetes_uncomplicated", 1, ["E10.0", "E10.9", "E11.0", "E11.9"]),
    ("diabetes_complicated", 2, ["E10.2", "E10.3", "E10.4", "E10.5", "E11.2", "E11.3", "E11.4", "E11.5"]),
    ("hemiplegia", 2, ["G04.1", "G11.4", "G80.1", "G81", "G82", "G83"]),
    ("renal", 2, ["I12.0", "I13.1", "N03.2", "N03.7", "N05.2", "N18", "N19"]),
    ("malignancy", 2, ["C00", "C01", "C02", "C03"]),  # abbreviated
    ("moderate_severe_liver", 3, ["K70.4", "K71.1", "K72.1", "K72.9", "K76.6", "K76.7"]),
    ("metastatic_solid_tumor", 6, ["C77", "C78", "C79", "C80"]),
    ("aids", 6, ["B20", "B21", "B22", "B23", "B24"]),
]


class CharlsonCalculator:
    """Charlson Comorbidity Index from ICD-10-CM codes."""

    def __init__(self, age_adjust: bool = True):
        self.age_adjust = age_adjust
        self.categories = [
            ComorbidityCategory(name, weight, codes)
            for name, weight, codes in _CHARLSON_CATEGORIES
        ]

    def compute(self, icd_codes: list[str], age: int = 0) -> ComorbidityResult:
        """Compute CCI from a list of ICD-10-CM codes."""
        present = []
        score = 0
        for cat in self.categories:
            cat.present = any(
                any(icd.upper().startswith(prefix.upper()) for prefix in cat.icd_codes)
                for icd in icd_codes
            )
            if cat.present:
                present.append(cat.name)
                score += cat.weight

        if self.age_adjust and age >= 50:
            score += (age - 40) // 10

        # Approximate 10-year survival (Charlson 1987 formula)
        survival_10yr = max(0.0, 0.983 ** (np.exp(score * 0.9)))

        return ComorbidityResult(
            index_name="Charlson", score=score,
            categories_present=present,
            estimated_10yr_survival=float(survival_10yr),
        )


# ── Elixhauser Calculator ───────────────────────────────────────────

_ELIXHAUSER_CATEGORIES: list[tuple[str, list[str]]] = [
    ("congestive_heart_failure", ["I50"]),
    ("cardiac_arrhythmia", ["I44", "I45", "I47", "I48", "I49"]),
    ("valvular_disease", ["A52.0", "I05", "I06", "I07", "I08", "I09.1", "I09.8"]),
    ("pulmonary_circulation", ["I26", "I27"]),
    ("peripheral_vascular", ["I70", "I71", "I73"]),
    ("hypertension_uncomplicated", ["I10"]),
    ("hypertension_complicated", ["I11", "I12", "I13", "I15"]),
    ("paralysis", ["G04.1", "G81", "G82", "G83"]),
    ("neurological", ["G10", "G11", "G12", "G13", "G20", "G21", "G22"]),
    ("chronic_pulmonary", ["J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47"]),
    ("diabetes_uncomplicated", ["E10.0", "E10.9", "E11.0", "E11.9"]),
    ("diabetes_complicated", ["E10.2", "E10.5", "E11.2", "E11.5"]),
    ("hypothyroidism", ["E00", "E01", "E02", "E03"]),
    ("renal_failure", ["N17", "N18", "N19"]),
    ("liver_disease", ["K70", "K71", "K72", "K73", "K74"]),
    ("peptic_ulcer", ["K25", "K26", "K27", "K28"]),
    ("lymphoma", ["C81", "C82", "C83", "C84", "C85"]),
    ("metastatic_cancer", ["C77", "C78", "C79"]),
    ("solid_tumor", ["C00", "C01", "C02"]),
    ("rheumatoid_arthritis", ["M05", "M06"]),
    ("coagulopathy", ["D65", "D66", "D67", "D68"]),
    ("obesity", ["E66"]),
    ("weight_loss", ["E40", "E41", "E42", "E43", "E44", "E45", "E46"]),
    ("fluid_electrolyte", ["E86", "E87"]),
    ("blood_loss_anemia", ["D50.0"]),
    ("deficiency_anemia", ["D50.8", "D50.9", "D51", "D52", "D53"]),
    ("alcohol_abuse", ["F10"]),
    ("drug_abuse", ["F11", "F12", "F13", "F14", "F15", "F16", "F18", "F19"]),
    ("psychoses", ["F20", "F22", "F23", "F24", "F25", "F28", "F29"]),
    ("depression", ["F32", "F33"]),
]


class ElixhauserCalculator:
    """Elixhauser Comorbidity Score from ICD-10-CM codes."""

    def compute(self, icd_codes: list[str]) -> ComorbidityResult:
        present: list[str] = []
        for name, prefixes in _ELIXHAUSER_CATEGORIES:
            if any(
                any(icd.upper().startswith(p.upper()) for p in prefixes)
                for icd in icd_codes
            ):
                present.append(name)
        return ComorbidityResult(
            index_name="Elixhauser", score=len(present),
            categories_present=present,
        )


# ── ICD Comorbidity Mapper ──────────────────────────────────────────

class ICDComorbidityMapper:
    """Map ICD-10-CM codes to Charlson and Elixhauser categories."""

    def __init__(self):
        self.charlson = CharlsonCalculator(age_adjust=False)
        self.elixhauser = ElixhauserCalculator()

    def map(self, icd_codes: list[str]) -> dict[str, list[str]]:
        """Return {system: [category_names]} for both indices."""
        c_result = self.charlson.compute(icd_codes)
        e_result = self.elixhauser.compute(icd_codes)
        return {
            "charlson": c_result.categories_present,
            "elixhauser": e_result.categories_present,
        }


# ── Comorbidity Graph ───────────────────────────────────────────────

class ComorbidityGraph:
    """Pairwise disease-interaction modelling and graph embeddings."""

    def __init__(self):
        self._edges: dict[tuple[str, str], float] = {}

    def add_interaction(self, disease_a: str, disease_b: str, synergy: float = 1.0) -> None:
        key = tuple(sorted([disease_a, disease_b]))
        self._edges[key] = synergy

    def build_from_categories(self, categories: list[str], base_synergy: float = 1.2) -> None:
        """Build pairwise interactions from co-present categories."""
        for i, a in enumerate(categories):
            for b in categories[i + 1 :]:
                self.add_interaction(a, b, base_synergy)

    def get_neighbors(self, disease: str) -> list[tuple[str, float]]:
        neighbors = []
        for (a, b), w in self._edges.items():
            if a == disease:
                neighbors.append((b, w))
            elif b == disease:
                neighbors.append((a, w))
        return neighbors

    def total_synergy(self) -> float:
        return sum(self._edges.values())

    def adjacency_matrix(self, node_order: list[str]) -> np.ndarray:
        n = len(node_order)
        adj = np.zeros((n, n), dtype=np.float32)
        idx_map = {name: i for i, name in enumerate(node_order)}
        for (a, b), w in self._edges.items():
            if a in idx_map and b in idx_map:
                adj[idx_map[a], idx_map[b]] = w
                adj[idx_map[b], idx_map[a]] = w
        return adj


# ── Adjusted Prognosis Engine ───────────────────────────────────────

class AdjustedPrognosisEngine:
    """Comorbidity-adjusted survival estimation."""

    def __init__(self, baseline_5yr_survival: float = 0.85):
        self.baseline = baseline_5yr_survival

    def adjust(
        self, cci_score: int, frailty_index: float = 0.0,
    ) -> float:
        """Return comorbidity-adjusted 5-year survival probability."""
        hazard_mult = np.exp(0.26 * cci_score + 1.5 * frailty_index)
        adjusted = self.baseline ** hazard_mult
        return float(np.clip(adjusted, 0.0, 1.0))


# ── Frailty Indexer ─────────────────────────────────────────────────

_FRAILTY_DEFICITS = [
    "vision_impairment", "hearing_impairment", "urinary_incontinence",
    "difficulty_walking", "difficulty_bathing", "difficulty_dressing",
    "difficulty_eating", "difficulty_toileting", "difficulty_transferring",
    "cognitive_impairment", "depression", "weight_loss", "low_grip_strength",
    "slow_gait_speed", "low_physical_activity", "fatigue", "falls",
    "polypharmacy", "social_isolation", "chronic_pain",
]


class FrailtyIndexer:
    """Deficit-accumulation frailty index."""

    def __init__(self, deficit_list: Optional[list[str]] = None):
        self.deficit_list = deficit_list or _FRAILTY_DEFICITS

    def compute(self, deficits_present: list[str]) -> FrailtyResult:
        present = [d for d in deficits_present if d in self.deficit_list]
        total = len(self.deficit_list)
        fi = len(present) / max(total, 1)
        if fi < 0.1:
            cat = "robust"
        elif fi < 0.25:
            cat = "pre-frail"
        else:
            cat = "frail"
        return FrailtyResult(len(present), total, fi, cat)


# ── Geriatric Assessment ────────────────────────────────────────────

class GeriatricAssessment:
    """G8 screening and CARG chemotoxicity score integration."""

    @staticmethod
    def g8_score(
        food_intake: int = 0,     # 0=severe, 1=moderate, 2=normal
        weight_loss: int = 0,     # 0=>3kg, 1=unknown, 2=1-3kg, 3=none
        mobility: int = 0,        # 0=bed/chair, 1=gets up, 2=goes out
        neuropsych: int = 0,      # 0=severe dementia/depression, 1=mild, 2=none
        bmi: float = 22.0,
        polypharmacy: int = 0,    # 0=yes (>3 drugs), 1=no
        self_health: int = 0,     # 0=not good, 0.5=?, 1=good, 2=better
        age_score: int = 0,       # 0=≥86, 1=80-85, 2=<80
    ) -> tuple[float, str]:
        """Return (score, interpretation). Score ≤14 suggests vulnerability."""
        # BMI category
        if bmi < 19:
            bmi_score = 0
        elif bmi < 21:
            bmi_score = 1
        elif bmi < 23:
            bmi_score = 2
        else:
            bmi_score = 3

        total = (food_intake + weight_loss + mobility + neuropsych +
                 bmi_score + polypharmacy + self_health + age_score)
        interp = "vulnerable (consider CGA)" if total <= 14 else "fit"
        return float(total), interp

    @staticmethod
    def carg_toxicity(
        age_ge_72: bool = False,
        cancer_type_gi: bool = False,
        chemo_standard_dose: bool = True,
        polychemotherapy: bool = False,
        hemoglobin_low: bool = False,
        creatinine_clearance_low: bool = False,
        hearing_impaired: bool = False,
        falls_last_6mo: bool = False,
        limited_walking: bool = False,
        decreased_social: bool = False,
    ) -> tuple[int, str]:
        """CARG chemotoxicity risk score. Returns (score, risk_category)."""
        score = sum([
            age_ge_72, cancer_type_gi, chemo_standard_dose, polychemotherapy,
            hemoglobin_low, creatinine_clearance_low, hearing_impaired,
            falls_last_6mo, limited_walking, decreased_social,
        ])
        if score <= 3:
            cat = "low"
        elif score <= 5:
            cat = "intermediate"
        else:
            cat = "high"
        return score, cat
