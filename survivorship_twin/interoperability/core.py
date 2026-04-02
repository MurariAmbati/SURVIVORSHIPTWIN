"""Healthcare data-exchange standards: FHIR, HL7, OMOP CDM, and CDA."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class FHIRResource:
    """Simplified FHIR R4 resource representation."""
    resource_type: str
    id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({"resourceType": self.resource_type, "id": self.id, **self.data})


@dataclass
class HL7Segment:
    """Parsed HL7 v2 segment."""
    segment_type: str  # PID, PV1, OBX, etc.
    fields: list[str] = field(default_factory=list)


@dataclass
class OMOPRecord:
    """OMOP CDM record in a target table."""
    domain: str  # Person, Condition, Drug, Measurement, Procedure
    concept_id: int = 0
    source_value: str = ""
    data: dict[str, Any] = field(default_factory=dict)


# ── FHIR Mapper ──────────────────────────────────────────────────

class FHIRMapper:
    """Bidirectional SurvivorRecord ↔ FHIR R4 resource mapping."""

    def to_patient(self, record: dict[str, Any]) -> FHIRResource:
        """Map to FHIR Patient resource."""
        return FHIRResource(
            resource_type="Patient",
            id=record.get("patient_id", ""),
            data={
                "gender": record.get("sex", "unknown"),
                "birthDate": record.get("birth_date", ""),
                "name": [{"family": record.get("last_name", ""),
                          "given": [record.get("first_name", "")]}],
            },
        )

    def to_condition(self, record: dict[str, Any]) -> FHIRResource:
        """Map to FHIR Condition resource (cancer diagnosis)."""
        return FHIRResource(
            resource_type="Condition",
            id=f"condition-{record.get('patient_id', '')}",
            data={
                "subject": {"reference": f"Patient/{record.get('patient_id', '')}"},
                "code": {"coding": [{"system": "http://snomed.info/sct",
                                      "code": record.get("snomed_code", ""),
                                      "display": record.get("diagnosis", "")}]},
                "clinicalStatus": {"coding": [{"code": "active"}]},
                "onsetDateTime": record.get("diagnosis_date", ""),
            },
        )

    def to_observation(self, patient_id: str, code: str, value: float,
                       unit: str = "") -> FHIRResource:
        return FHIRResource(
            resource_type="Observation",
            data={
                "subject": {"reference": f"Patient/{patient_id}"},
                "code": {"coding": [{"system": "http://loinc.org", "code": code}]},
                "valueQuantity": {"value": value, "unit": unit},
                "status": "final",
            },
        )

    def to_bundle(self, resources: list[FHIRResource]) -> dict[str, Any]:
        """Create FHIR Bundle."""
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [{"resource": json.loads(r.to_json())} for r in resources],
        }

    def from_patient(self, resource: dict[str, Any]) -> dict[str, Any]:
        """Extract SurvivorRecord fields from FHIR Patient."""
        record: dict[str, Any] = {}
        record["patient_id"] = resource.get("id", "")
        record["sex"] = resource.get("gender", "")
        record["birth_date"] = resource.get("birthDate", "")
        names = resource.get("name", [{}])
        if names:
            record["last_name"] = names[0].get("family", "")
            given = names[0].get("given", [])
            record["first_name"] = given[0] if given else ""
        return record


# ── HL7 v2 Parser ────────────────────────────────────────────────

class HL7v2Parser:
    """Parse HL7 v2.x messages (ADT, ORU)."""

    def parse_message(self, raw: str) -> list[HL7Segment]:
        """Parse raw HL7 v2 message into segments."""
        lines = raw.strip().split("\r") if "\r" in raw else raw.strip().split("\n")
        segments = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.split("|")
            seg_type = parts[0] if parts else ""
            segments.append(HL7Segment(segment_type=seg_type, fields=parts[1:]))
        return segments

    def extract_pid(self, segments: list[HL7Segment]) -> dict[str, str]:
        """Extract patient identifier from PID segment."""
        for seg in segments:
            if seg.segment_type == "PID":
                return {
                    "patient_id": seg.fields[2] if len(seg.fields) > 2 else "",
                    "patient_name": seg.fields[4] if len(seg.fields) > 4 else "",
                    "dob": seg.fields[6] if len(seg.fields) > 6 else "",
                    "sex": seg.fields[7] if len(seg.fields) > 7 else "",
                }
        return {}

    def extract_obx(self, segments: list[HL7Segment]) -> list[dict[str, str]]:
        """Extract OBX (observation) segments."""
        results = []
        for seg in segments:
            if seg.segment_type == "OBX":
                results.append({
                    "value_type": seg.fields[1] if len(seg.fields) > 1 else "",
                    "observation_id": seg.fields[2] if len(seg.fields) > 2 else "",
                    "value": seg.fields[4] if len(seg.fields) > 4 else "",
                    "units": seg.fields[5] if len(seg.fields) > 5 else "",
                    "reference_range": seg.fields[6] if len(seg.fields) > 6 else "",
                })
        return results


# ── OMOP CDM Transformer ────────────────────────────────────────

class OMOPTransformer:
    """Transform SurvivorRecord to OMOP CDM tables."""

    _VOCAB_SNOMED: dict[str, int] = {
        "breast_cancer": 254837009, "lung_cancer": 93880001,
        "colorectal_cancer": 363406005, "prostate_cancer": 399068003,
    }

    def to_person(self, record: dict[str, Any]) -> OMOPRecord:
        sex_map = {"male": 8507, "female": 8532}
        return OMOPRecord(
            domain="Person",
            concept_id=sex_map.get(record.get("sex", "").lower(), 0),
            source_value=record.get("patient_id", ""),
            data={"year_of_birth": record.get("birth_year", 0),
                  "gender_source_value": record.get("sex", "")},
        )

    def to_condition(self, record: dict[str, Any]) -> OMOPRecord:
        dx = record.get("diagnosis", "").lower().replace(" ", "_")
        return OMOPRecord(
            domain="Condition",
            concept_id=self._VOCAB_SNOMED.get(dx, 0),
            source_value=record.get("icd10", ""),
            data={"condition_start_date": record.get("diagnosis_date", "")},
        )

    def to_measurement(self, patient_id: str, loinc: str, value: float) -> OMOPRecord:
        return OMOPRecord(
            domain="Measurement",
            source_value=loinc,
            data={"person_id": patient_id, "value_as_number": value},
        )


# ── CDA Generator ───────────────────────────────────────────────

class CDAGenerator:
    """Generate HL7 CDA R2 Continuity of Care Document (CCD)."""

    def generate_ccd(self, patient: dict[str, Any],
                     conditions: list[dict[str, Any]],
                     medications: list[dict[str, Any]]) -> str:
        """Return simplified CDA XML string."""
        sections = []
        # Problems section
        probs = "\n".join(f"    <entry><code>{c.get('diagnosis', '')}</code>"
                          f"<onset>{c.get('date', '')}</onset></entry>"
                          for c in conditions)
        sections.append(f"  <section>\n    <title>Problems</title>\n{probs}\n  </section>")
        # Medications section
        meds = "\n".join(f"    <entry><drug>{m.get('name', '')}</drug>"
                         f"<dose>{m.get('dose', '')}</dose></entry>"
                         for m in medications)
        sections.append(f"  <section>\n    <title>Medications</title>\n{meds}\n  </section>")

        body = "\n".join(sections)
        xml = (f'<?xml version="1.0"?>\n'
               f'<ClinicalDocument xmlns="urn:hl7-org:v3">\n'
               f'  <patient id="{patient.get("patient_id", "")}" />\n'
               f'  <structuredBody>\n{body}\n  </structuredBody>\n'
               f'</ClinicalDocument>')
        return xml


# ── Bulk Data Client ─────────────────────────────────────────────

class BulkDataClient:
    """FHIR Bulk Data ($export) client — in-memory simulation."""

    def __init__(self):
        self._data_store: dict[str, list[dict[str, Any]]] = {}

    def register_data(self, resource_type: str, records: list[dict[str, Any]]):
        self._data_store[resource_type] = records

    def export(self, resource_types: Optional[list[str]] = None) -> dict[str, list[str]]:
        """Simulate $export — return NDJSON lines per resource type."""
        types = resource_types or list(self._data_store.keys())
        result = {}
        for rt in types:
            records = self._data_store.get(rt, [])
            result[rt] = [json.dumps(r) for r in records]
        return result


# ── Terminology Service ──────────────────────────────────────────

class TerminologyService:
    """SNOMED-CT / ICD-10 / LOINC concept lookup and hierarchy navigation."""

    _ICD10_TO_SNOMED: dict[str, int] = {
        "C50": 254837009, "C34": 93880001, "C18": 363406005,
        "C61": 399068003, "C43": 372244006,
    }

    _SNOMED_HIERARCHY: dict[int, list[int]] = {
        254837009: [254838004, 254839007],  # breast sub-types
        93880001: [254637007],  # lung sub-types
    }

    def icd10_to_snomed(self, icd10: str) -> Optional[int]:
        prefix = icd10[:3]
        return self._ICD10_TO_SNOMED.get(prefix)

    def snomed_children(self, concept_id: int) -> list[int]:
        return self._SNOMED_HIERARCHY.get(concept_id, [])

    def loinc_lookup(self, loinc_code: str) -> dict[str, str]:
        """Stub LOINC lookup — returns known cancer biomarker codes."""
        _LOINC = {
            "2857-1": {"name": "PSA", "units": "ng/mL"},
            "10334-1": {"name": "CEA", "units": "ng/mL"},
            "1975-2": {"name": "Total Bilirubin", "units": "mg/dL"},
        }
        return _LOINC.get(loinc_code, {"name": "unknown", "units": ""})


# ── SMART Auth Client ────────────────────────────────────────────

class SMARTAuthClient:
    """SMART on FHIR OAuth2 client (token lifecycle, scopes)."""

    def __init__(self, client_id: str = "", scopes: Optional[list[str]] = None):
        self.client_id = client_id
        self.scopes = scopes or ["patient/*.read"]
        self._token: Optional[str] = None
        self._token_expiry: str = ""

    def authorize(self, auth_code: str) -> dict[str, str]:
        """Exchange auth code for token (simulated)."""
        import hashlib
        token = hashlib.sha256(auth_code.encode()).hexdigest()[:32]
        self._token = token
        return {"access_token": token, "scope": " ".join(self.scopes)}

    def is_authenticated(self) -> bool:
        return self._token is not None

    @property
    def token(self) -> Optional[str]:
        return self._token
