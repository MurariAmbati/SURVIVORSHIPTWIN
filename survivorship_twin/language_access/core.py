"""Language access: translation, health literacy, and readability assessment."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class ReadabilityResult:
    """Text readability assessment."""
    text_sample: str = ""
    flesch_kincaid_grade: float = 0.0
    flesch_reading_ease: float = 0.0
    smog_index: float = 0.0
    recommended_grade_level: float = 6.0
    passes_health_literacy: bool = False


@dataclass
class TranslationRequest:
    """Translation request tracking."""
    source_text: str
    source_language: str
    target_language: str
    domain: str = "oncology"  # oncology / general / consent / discharge
    translated_text: Optional[str] = None
    quality_score: Optional[float] = None


@dataclass
class HealthLiteracyResult:
    """Health literacy screening result."""
    tool: str = "BRIEF"  # BRIEF / NVS / REALM-SF
    score: float = 0.0
    level: str = "adequate"  # inadequate / marginal / adequate


# ── Readability Calculator ─────────────────────────────────────────

class ReadabilityCalculator:
    """Compute readability metrics for patient-facing materials."""

    @staticmethod
    def _count_syllables(word: str) -> int:
        word = word.lower().strip()
        if not word:
            return 0
        vowels = "aeiouy"
        count = 0
        prev_vowel = False
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_vowel:
                count += 1
            prev_vowel = is_vowel
        if word.endswith("e") and count > 1:
            count -= 1
        return max(count, 1)

    def analyse(self, text: str) -> ReadabilityResult:
        """Compute Flesch-Kincaid, Flesch Reading Ease, SMOG."""
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        words = re.findall(r'\b[a-zA-Z]+\b', text)

        n_sentences = max(len(sentences), 1)
        n_words = max(len(words), 1)
        n_syllables = sum(self._count_syllables(w) for w in words)
        n_complex = sum(1 for w in words if self._count_syllables(w) >= 3)

        # Flesch-Kincaid Grade Level
        fk_grade = 0.39 * (n_words / n_sentences) + 11.8 * (n_syllables / n_words) - 15.59

        # Flesch Reading Ease
        fre = 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (n_syllables / n_words)

        # SMOG Index
        smog = 1.0430 * np.sqrt(n_complex * (30 / max(n_sentences, 1))) + 3.1291

        passes = fk_grade <= 6.0

        return ReadabilityResult(
            text_sample=text[:100],
            flesch_kincaid_grade=float(max(fk_grade, 0)),
            flesch_reading_ease=float(np.clip(fre, 0, 100)),
            smog_index=float(smog),
            recommended_grade_level=6.0,
            passes_health_literacy=passes,
        )


# ── Health Literacy Screener ──────────────────────────────────────

class HealthLiteracyScreener:
    """BRIEF / NVS / REALM-SF health literacy assessment."""

    def brief_screen(self, responses: dict[str, int]) -> HealthLiteracyResult:
        """4-item BRIEF Health Literacy Screening Tool (each 1-5)."""
        items = [
            responses.get("confident_filling_forms", 5),
            responses.get("help_reading_materials", 5),
            responses.get("problems_learning_condition", 5),
            responses.get("confident_following_instructions", 5),
        ]
        items = [max(1, min(i, 5)) for i in items]
        total = sum(items)
        if total <= 12:
            level = "inadequate"
        elif total <= 16:
            level = "marginal"
        else:
            level = "adequate"
        return HealthLiteracyResult("BRIEF", float(total), level)

    def nvs_score(self, correct_answers: int) -> HealthLiteracyResult:
        """Newest Vital Sign (NVS). 0-6 correct answers."""
        correct_answers = max(0, min(correct_answers, 6))
        if correct_answers <= 1:
            level = "inadequate"
        elif correct_answers <= 3:
            level = "marginal"
        else:
            level = "adequate"
        return HealthLiteracyResult("NVS", float(correct_answers), level)


# ── Plain Language Simplifier ─────────────────────────────────────

class PlainLanguageSimplifier:
    """Rule-based medical text simplification."""

    _REPLACEMENTS: dict[str, str] = {
        "malignant neoplasm": "cancer",
        "neoplasm": "growth",
        "metastasis": "cancer spread",
        "metastatic": "cancer that has spread",
        "chemotherapy": "cancer medicine",
        "radiation therapy": "radiation treatment",
        "radiotherapy": "radiation treatment",
        "prognosis": "outlook",
        "benign": "not cancer",
        "biopsy": "tissue sample",
        "carcinoma": "cancer",
        "lymphadenopathy": "swollen lymph nodes",
        "dyspnea": "shortness of breath",
        "edema": "swelling",
        "erythema": "redness",
        "fatigue": "feeling very tired",
        "nausea": "feeling sick to your stomach",
        "emesis": "throwing up",
        "alopecia": "hair loss",
        "neutropenia": "low white blood cell count",
        "thrombocytopenia": "low platelet count",
        "anemia": "low red blood cell count",
        "adjuvant": "additional",
        "neoadjuvant": "given before surgery",
        "palliative": "comfort-focused",
        "remission": "cancer is not active",
        "recurrence": "cancer coming back",
        "immunotherapy": "treatment that helps your immune system fight cancer",
    }

    def simplify(self, text: str) -> str:
        """Replace medical jargon with plain language equivalents."""
        result = text
        for medical, plain in sorted(self._REPLACEMENTS.items(),
                                     key=lambda x: len(x[0]), reverse=True):
            pattern = re.compile(re.escape(medical), re.IGNORECASE)
            result = pattern.sub(plain, result)
        return result

    def flag_complex_terms(self, text: str) -> list[str]:
        """Return medical terms found in text that could be simplified."""
        found = []
        text_lower = text.lower()
        for medical in self._REPLACEMENTS:
            if medical.lower() in text_lower:
                found.append(medical)
        return found


# ── Language Access Feature Vector ────────────────────────────────

class LanguageAccessFeatureVector:
    """Encode language access factors for the digital twin."""

    VECTOR_DIM = 8

    def encode(
        self,
        primary_language: str = "english",
        health_literacy: Optional[HealthLiteracyResult] = None,
        readability: Optional[ReadabilityResult] = None,
    ) -> list[float]:
        vec = [0.0] * self.VECTOR_DIM
        vec[0] = 0.0 if primary_language.lower() == "english" else 1.0
        if health_literacy:
            lit_map = {"inadequate": 0.0, "marginal": 0.5, "adequate": 1.0}
            vec[1] = lit_map.get(health_literacy.level, 0.5)
        if readability:
            vec[2] = readability.flesch_reading_ease / 100.0
            vec[3] = float(readability.passes_health_literacy)
        return vec
