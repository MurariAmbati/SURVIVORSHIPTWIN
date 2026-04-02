"""Symptom assessment, clustering, and management recommendation engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class SymptomEntry:
    """Single symptom assessment point."""
    name: str
    severity: float = 0.0  # 0-10
    interference: float = 0.0  # 0-10
    distress: float = 0.0  # 0-10
    day: int = 0
    source: str = "patient"  # patient / clinician / sensor


@dataclass
class SymptomCluster:
    """Co-occurring symptom group."""
    cluster_id: int
    symptoms: list[str]
    centroid_severity: float = 0.0
    prevalence: float = 0.0


@dataclass
class ManagementRecommendation:
    """Symptom management suggestion."""
    symptom: str
    intervention: str
    category: str = "pharmacological"  # pharmacological / behavioral / complementary
    evidence_level: str = "moderate"
    effectiveness_score: float = 0.0


# ── ESAS Tracker ────────────────────────────────────────────────────

class ESASTracker:
    """Edmonton Symptom Assessment System (ESAS-r) tracking."""

    ESAS_SYMPTOMS = [
        "pain", "tiredness", "drowsiness", "nausea", "appetite",
        "shortness_of_breath", "depression", "anxiety", "wellbeing",
    ]

    def __init__(self):
        self._entries: list[list[SymptomEntry]] = []

    def record(self, entries: list[SymptomEntry]) -> None:
        self._entries.append(entries)

    def latest_scores(self) -> dict[str, float]:
        if not self._entries:
            return {}
        return {e.name: e.severity for e in self._entries[-1]}

    def total_symptom_distress(self) -> float:
        """TSDS: sum of all ESAS severities (0-90)."""
        if not self._entries:
            return 0.0
        return sum(e.severity for e in self._entries[-1])

    def trend(self, symptom: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (days, severities) for a given symptom."""
        days, vals = [], []
        for assessment in self._entries:
            for e in assessment:
                if e.name == symptom:
                    days.append(e.day)
                    vals.append(e.severity)
        return np.array(days), np.array(vals)


# ── PRO-CTCAE Mapper ──────────────────────────────────────────────

class PROCTCAEMapper:
    """Map patient-reported outcomes to CTCAE item library."""

    _PRO_CTCAE_ITEMS: dict[str, dict[str, str]] = {
        "fatigue": {"frequency": "How often did you feel tired?",
                    "severity": "How severe was your tiredness?",
                    "interference": "How much did tiredness interfere?"},
        "nausea": {"frequency": "How often did you feel nauseous?",
                   "severity": "How severe was your nausea?"},
        "pain": {"frequency": "How often did you have pain?",
                 "severity": "How severe was your worst pain?",
                 "interference": "How much did pain interfere?"},
        "insomnia": {"severity": "How severe was your insomnia?",
                     "interference": "How much did insomnia interfere?"},
        "neuropathy": {"severity": "How severe was your numbness/tingling?",
                       "interference": "How much did it interfere?"},
    }

    def get_items(self, symptom: str) -> dict[str, str]:
        return self._PRO_CTCAE_ITEMS.get(symptom.lower(), {})

    def score_entry(self, symptom: str, responses: dict[str, int]) -> float:
        """Compute composite PRO-CTCAE score (0-4 per attribute, averaged)."""
        items = self.get_items(symptom)
        if not items or not responses:
            return 0.0
        valid = [responses[k] for k in items if k in responses]
        return float(np.mean(valid)) if valid else 0.0


# ── Symptom Cluster Analyser ───────────────────────────────────────

class SymptomClusterAnalyser:
    """K-means-based symptom cluster identification."""

    def __init__(self, n_clusters: int = 3):
        self.n_clusters = n_clusters

    def analyse(self, patient_symptoms: list[dict[str, float]]) -> list[SymptomCluster]:
        """Identify symptom clusters from population-level severity profiles."""
        if not patient_symptoms:
            return []

        all_names = sorted({k for p in patient_symptoms for k in p})
        n = len(patient_symptoms)
        matrix = np.zeros((n, len(all_names)), dtype=np.float64)
        for i, p in enumerate(patient_symptoms):
            for j, name in enumerate(all_names):
                matrix[i, j] = p.get(name, 0.0)

        # Correlation-based clustering of symptoms (transpose)
        sym_matrix = matrix.T
        if sym_matrix.shape[0] < 2:
            return []

        # Simple agglomerative: pairwise correlation → greedy merge
        n_sym = sym_matrix.shape[0]
        if n_sym == 0:
            return []
        corr = np.corrcoef(sym_matrix)
        corr = np.nan_to_num(corr, 0.0)
        np.fill_diagonal(corr, 0.0)

        assigned = [-1] * n_sym
        cluster_id = 0
        for i in range(n_sym):
            if assigned[i] >= 0:
                continue
            assigned[i] = cluster_id
            for j in range(i + 1, n_sym):
                if assigned[j] < 0 and corr[i, j] > 0.4:
                    assigned[j] = cluster_id
            cluster_id += 1

        clusters: list[SymptomCluster] = []
        for cid in range(cluster_id):
            members = [all_names[i] for i in range(n_sym) if assigned[i] == cid]
            if members:
                sev = float(np.mean([sym_matrix[i].mean() for i in range(n_sym) if assigned[i] == cid]))
                clusters.append(SymptomCluster(cid, members, sev, len(members) / n_sym))

        return clusters[:self.n_clusters]


# ── Intervention Recommender ───────────────────────────────────────

_INTERVENTIONS: list[dict[str, str]] = [
    {"symptom": "pain", "intervention": "acetaminophen 500mg PRN",
     "category": "pharmacological", "evidence": "high"},
    {"symptom": "pain", "intervention": "guided imagery",
     "category": "behavioral", "evidence": "moderate"},
    {"symptom": "fatigue", "intervention": "graded exercise (150 min/wk)",
     "category": "behavioral", "evidence": "high"},
    {"symptom": "fatigue", "intervention": "sleep hygiene counselling",
     "category": "behavioral", "evidence": "moderate"},
    {"symptom": "nausea", "intervention": "ondansetron 4mg PRN",
     "category": "pharmacological", "evidence": "high"},
    {"symptom": "nausea", "intervention": "ginger supplementation",
     "category": "complementary", "evidence": "moderate"},
    {"symptom": "insomnia", "intervention": "CBT-I (6 sessions)",
     "category": "behavioral", "evidence": "high"},
    {"symptom": "anxiety", "intervention": "mindfulness-based stress reduction",
     "category": "behavioral", "evidence": "high"},
    {"symptom": "depression", "intervention": "referral to psycho-oncology",
     "category": "behavioral", "evidence": "high"},
    {"symptom": "neuropathy", "intervention": "duloxetine 60mg daily",
     "category": "pharmacological", "evidence": "high"},
    {"symptom": "lymphedema", "intervention": "manual lymphatic drainage",
     "category": "behavioral", "evidence": "moderate"},
    {"symptom": "hot_flashes", "intervention": "venlafaxine 37.5-75mg",
     "category": "pharmacological", "evidence": "high"},
    {"symptom": "cognitive_changes", "intervention": "cognitive rehabilitation",
     "category": "behavioral", "evidence": "moderate"},
]


class InterventionRecommender:
    """Evidence-based symptom intervention recommender."""

    def __init__(self, db: Optional[list[dict[str, str]]] = None):
        self.db = db or _INTERVENTIONS

    def recommend(self, symptom: str, max_results: int = 3) -> list[ManagementRecommendation]:
        sym_lower = symptom.lower()
        matches = [d for d in self.db if d["symptom"] == sym_lower]
        evidence_order = {"high": 3, "moderate": 2, "low": 1}
        matches.sort(key=lambda d: evidence_order.get(d.get("evidence", "low"), 0), reverse=True)
        return [
            ManagementRecommendation(
                symptom=d["symptom"], intervention=d["intervention"],
                category=d.get("category", ""), evidence_level=d.get("evidence", ""),
                effectiveness_score=evidence_order.get(d.get("evidence", "low"), 0) / 3,
            )
            for d in matches[:max_results]
        ]


# ── Symptom Burden Score ───────────────────────────────────────────

class SymptomBurdenCalculator:
    """Weighted total symptom burden for the digital twin state."""

    def __init__(self, weights: Optional[dict[str, float]] = None):
        self.weights = weights or {}

    def compute(self, entries: list[SymptomEntry]) -> float:
        """Weighted composite burden score (0-100)."""
        if not entries:
            return 0.0
        total = 0.0
        max_possible = 0.0
        for e in entries:
            w = self.weights.get(e.name, 1.0)
            total += w * (e.severity * 0.5 + e.interference * 0.3 + e.distress * 0.2)
            max_possible += w * 10.0
        return float(total / max_possible * 100) if max_possible > 0 else 0.0


# ── Symptom Feature Vector ────────────────────────────────────────

class SymptomFeatureVector:
    """Encode symptom state into a fixed-length numeric vector."""

    VECTOR_DIM = 32
    _ORDERED_SYMPTOMS = ESASTracker.ESAS_SYMPTOMS + [
        "neuropathy", "cognitive_changes", "lymphedema", "hot_flashes",
        "insomnia", "sexual_dysfunction",
    ]

    def encode(self, entries: list[SymptomEntry]) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        entry_map = {e.name: e for e in entries}
        for i, sym in enumerate(self._ORDERED_SYMPTOMS):
            if i * 2 + 1 >= self.VECTOR_DIM:
                break
            if sym in entry_map:
                vec[i * 2] = entry_map[sym].severity / 10.0
                vec[i * 2 + 1] = entry_map[sym].interference / 10.0
        return vec
