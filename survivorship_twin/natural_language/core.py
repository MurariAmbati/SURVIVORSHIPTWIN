"""Clinical NLP: note sectioning, NER, negation, temporal extraction, summarisation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class NamedEntity:
    """Named entity extracted from clinical text."""
    text: str
    label: str  # CANCER / TREATMENT / ANATOMY / LAB / SYMPTOM / GENE
    start: int = 0
    end: int = 0
    negated: bool = False
    confidence: float = 1.0


@dataclass
class TemporalRelation:
    """Temporal relation between events in clinical text."""
    event1: str
    event2: str
    relation: str  # BEFORE / AFTER / OVERLAP / CONTAINS
    confidence: float = 1.0


@dataclass
class SectionedNote:
    """Clinically sectioned note."""
    sections: dict[str, str] = field(default_factory=dict)


# ── Clinical Note Sectioniser ────────────────────────────────────

class ClinicalNoteSectioniser:
    """Split clinical notes into standard sections."""

    _SECTION_HEADERS: list[str] = [
        "chief complaint", "history of present illness", "hpi",
        "past medical history", "pmh", "medications", "allergies",
        "social history", "family history", "review of systems", "ros",
        "physical exam", "assessment", "plan", "impression",
        "oncology history", "treatment history", "pathology",
        "imaging", "labs", "follow up", "discharge summary",
    ]

    def sectionise(self, text: str) -> SectionedNote:
        """Split note into sections by header patterns."""
        sections: dict[str, str] = {}
        current_section = "preamble"
        current_text: list[str] = []

        for line in text.split("\n"):
            line_lower = line.strip().lower().rstrip(":")
            matched = False
            for header in self._SECTION_HEADERS:
                if line_lower == header or line_lower.startswith(header + ":"):
                    if current_text:
                        sections[current_section] = "\n".join(current_text).strip()
                    current_section = header.replace(" ", "_")
                    current_text = []
                    matched = True
                    break
            if not matched:
                current_text.append(line)

        if current_text:
            sections[current_section] = "\n".join(current_text).strip()

        return SectionedNote(sections=sections)


# ── Cancer NER Model ─────────────────────────────────────────────

class CancerNERModel:
    """Rule-based named entity recognition for cancer domain."""

    _PATTERNS: dict[str, list[str]] = {
        "CANCER": [
            r"\b(carcinoma|adenocarcinoma|sarcoma|lymphoma|melanoma|leukemia|"
            r"mesothelioma|glioblastoma|neuroblastoma|myeloma)\b",
            r"\b(breast|lung|colon|prostate|ovarian|pancreatic|liver|kidney|"
            r"bladder|thyroid|cervical|gastric)\s+cancer\b",
            r"\b(DCIS|LCIS|NSCLC|SCLC|HCC|RCC|AML|ALL|CLL|CML)\b",
        ],
        "TREATMENT": [
            r"\b(chemotherapy|radiotherapy|radiation|immunotherapy|"
            r"surgery|resection|mastectomy|lumpectomy|colectomy|"
            r"prostatectomy|lobectomy|transplant)\b",
            r"\b(tamoxifen|letrozole|anastrozole|pembrolizumab|nivolumab|"
            r"trastuzumab|bevacizumab|imatinib|rituximab|cisplatin|"
            r"carboplatin|paclitaxel|docetaxel|doxorubicin|5-FU|capecitabine)\b",
        ],
        "ANATOMY": [
            r"\b(lymph node|liver|lung|brain|bone|breast|colon|rectum|"
            r"stomach|esophagus|pancreas|kidney|bladder|ovary|uterus|"
            r"prostate|thyroid|skin)\b",
        ],
        "LAB": [
            r"\b(CEA|CA[-\s]?125|CA[-\s]?19[-.]9|PSA|AFP|HCG|LDH|WBC|"
            r"hemoglobin|platelets|neutrophils|creatinine|bilirubin|ALT|AST)\b",
        ],
        "SYMPTOM": [
            r"\b(pain|fatigue|nausea|vomiting|diarrhea|constipation|"
            r"dyspnea|cough|fever|weight loss|anorexia|insomnia|"
            r"neuropathy|edema|rash)\b",
        ],
        "GENE": [
            r"\b(BRCA[12]|TP53|KRAS|EGFR|ALK|HER2|BRAF|PIK3CA|"
            r"PTEN|RB1|APC|MLH1|MSH2|DPYD|UGT1A1|CYP2D6)\b",
        ],
    }

    def extract(self, text: str) -> list[NamedEntity]:
        """Extract named entities from clinical text."""
        entities = []
        for label, patterns in self._PATTERNS.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    entities.append(NamedEntity(
                        text=match.group(),
                        label=label,
                        start=match.start(),
                        end=match.end(),
                    ))
        return entities


# ── Concept Grounder ─────────────────────────────────────────────

class ConceptGrounder:
    """Ground extracted entities to standard terminologies (SNOMED, RxNorm, LOINC)."""

    _GROUNDING: dict[str, dict[str, str]] = {
        "breast cancer": {"system": "SNOMED-CT", "code": "254837009"},
        "lung cancer": {"system": "SNOMED-CT", "code": "93880001"},
        "tamoxifen": {"system": "RxNorm", "code": "10324"},
        "pembrolizumab": {"system": "RxNorm", "code": "1597876"},
        "CEA": {"system": "LOINC", "code": "10334-1"},
        "PSA": {"system": "LOINC", "code": "2857-1"},
        "BRCA1": {"system": "HGNC", "code": "1100"},
        "BRCA2": {"system": "HGNC", "code": "1101"},
    }

    def ground(self, entity: NamedEntity) -> dict[str, str]:
        """Map entity text to standard terminology."""
        key = entity.text.lower().strip()
        return self._GROUNDING.get(key, {"system": "unknown", "code": ""})


# ── Negation Detector ────────────────────────────────────────────

class NegationDetector:
    """NegEx-inspired negation detection for clinical assertions."""

    _NEGATION_CUES: list[str] = [
        "no", "not", "without", "denies", "denied", "negative for",
        "absent", "no evidence of", "rules out", "ruled out",
        "never", "none", "neither", "free of", "unremarkable",
    ]

    _POST_NEGATION_CUES: list[str] = [
        "unlikely", "was ruled out", "has been excluded",
    ]

    def detect(self, text: str, entity: NamedEntity) -> bool:
        """Check if entity is negated in context."""
        # Check pre-negation window (6 words before entity)
        pre_context = text[max(0, entity.start - 50):entity.start].lower()
        for cue in self._NEGATION_CUES:
            if cue in pre_context:
                return True

        # Check post-negation (4 words after)
        post_context = text[entity.end:entity.end + 40].lower()
        for cue in self._POST_NEGATION_CUES:
            if cue in post_context:
                return True

        return False

    def annotate(self, text: str, entities: list[NamedEntity]) -> list[NamedEntity]:
        """Annotate entities with negation status."""
        for ent in entities:
            ent.negated = self.detect(text, ent)
        return entities


# ── Temporal Relation Extractor ──────────────────────────────────

class TemporalRelationExtractor:
    """Extract temporal relations between clinical events."""

    _BEFORE_CUES = ["before", "prior to", "preceding", "pre-"]
    _AFTER_CUES = ["after", "following", "post-", "subsequent to"]
    _DURING_CUES = ["during", "while", "concurrent with"]

    def extract(self, text: str, events: list[str]) -> list[TemporalRelation]:
        """Extract temporal relations between named events."""
        relations = []
        text_lower = text.lower()

        for i, e1 in enumerate(events):
            for e2 in events[i + 1:]:
                # Find positions
                pos1 = text_lower.find(e1.lower())
                pos2 = text_lower.find(e2.lower())
                if pos1 < 0 or pos2 < 0:
                    continue

                between = text_lower[min(pos1, pos2):max(pos1, pos2)]

                if any(cue in between for cue in self._BEFORE_CUES):
                    rel = "BEFORE" if pos1 < pos2 else "AFTER"
                elif any(cue in between for cue in self._AFTER_CUES):
                    rel = "AFTER" if pos1 < pos2 else "BEFORE"
                elif any(cue in between for cue in self._DURING_CUES):
                    rel = "OVERLAP"
                else:
                    rel = "BEFORE" if pos1 < pos2 else "AFTER"

                relations.append(TemporalRelation(e1, e2, rel))
        return relations


# ── Pathology Structurer ─────────────────────────────────────────

class PathologyStructurer:
    """Extract structured data from pathology reports."""

    def structure(self, text: str) -> dict[str, Any]:
        """Parse key pathology fields from free text."""
        result: dict[str, Any] = {}

        # Grade
        grade_match = re.search(r"grade\s*[:=]?\s*(\d|I{1,3}|high|intermediate|low|well|moderately|poorly)",
                                text, re.IGNORECASE)
        if grade_match:
            result["grade"] = grade_match.group(1)

        # Margins
        if re.search(r"margin[s]?\s*(positive|involved|close)", text, re.IGNORECASE):
            result["margins"] = "positive"
        elif re.search(r"margin[s]?\s*(negative|clear|free|uninvolved)", text, re.IGNORECASE):
            result["margins"] = "negative"

        # LVI
        if re.search(r"lymphovascular invasion\s*(present|positive|identified)", text, re.IGNORECASE):
            result["lvi"] = True
        elif re.search(r"(no|absent|negative)\s*lymphovascular", text, re.IGNORECASE):
            result["lvi"] = False

        # Tumor size
        size_match = re.search(r"(\d+\.?\d*)\s*(?:cm|mm)\s*(tumor|mass|lesion)?", text, re.IGNORECASE)
        if size_match:
            val = float(size_match.group(1))
            unit = text[size_match.start():size_match.end()].lower()
            result["tumor_size_cm"] = val if "cm" in unit else val / 10.0

        # Ki-67
        ki67_match = re.search(r"ki[-\s]?67\s*[:=]?\s*(\d+\.?\d*)\s*%?", text, re.IGNORECASE)
        if ki67_match:
            result["ki67_percent"] = float(ki67_match.group(1))

        return result


# ── Clinical Summariser ──────────────────────────────────────────

class ClinicalSummariser:
    """Generate structured summaries from clinical notes."""

    def summarise(
        self,
        sectioned_note: SectionedNote,
        entities: list[NamedEntity],
    ) -> dict[str, Any]:
        """Create structured summary from sections and entities."""
        entity_by_type: dict[str, list[str]] = {}
        for ent in entities:
            if not ent.negated:
                entity_by_type.setdefault(ent.label, []).append(ent.text)

        return {
            "diagnoses": list(set(entity_by_type.get("CANCER", []))),
            "treatments": list(set(entity_by_type.get("TREATMENT", []))),
            "symptoms": list(set(entity_by_type.get("SYMPTOM", []))),
            "labs": list(set(entity_by_type.get("LAB", []))),
            "genes": list(set(entity_by_type.get("GENE", []))),
            "sections_present": list(sectioned_note.sections.keys()),
            "word_count": sum(len(v.split()) for v in sectioned_note.sections.values()),
        }


# ── Text De-identifier ──────────────────────────────────────────

class TextDeidentifier:
    """Remove PHI from clinical text using pattern + NER approach."""

    _PHI_PATTERNS: dict[str, str] = {
        "DATE": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        "PHONE": r"\b\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "MRN": r"\bMRN[:\s]?\d{6,10}\b",
        "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "AGE_OVER_89": r"\b(9[0-9]|1[0-9]{2})\s*(?:year|yr|y/o|y\.o\.)\b",
    }

    def deidentify(self, text: str) -> str:
        """Replace PHI patterns with placeholders."""
        result = text
        for phi_type, pattern in self._PHI_PATTERNS.items():
            result = re.sub(pattern, f"[{phi_type}]", result)
        return result
