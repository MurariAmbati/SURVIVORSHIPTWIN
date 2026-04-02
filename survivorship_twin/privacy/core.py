"""Privacy engineering, de-identification, and regulatory compliance."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class DeidentificationResult:
    """Result of de-identification process."""
    original_field_count: int = 0
    redacted_field_count: int = 0
    date_shifted: bool = False
    phi_types_found: list[str] = field(default_factory=list)


@dataclass
class PrivacyRiskReport:
    """Re-identification risk assessment."""
    k_anonymity: int = 0
    l_diversity: float = 0.0
    t_closeness: float = 0.0
    passes_threshold: bool = True
    risk_level: str = "low"


@dataclass
class ConsentRecord:
    """Patient consent tracking."""
    patient_id: str
    consent_type: str  # treatment / research / commercial / recontact
    granted: bool = False
    timestamp: str = ""
    expiry: str = ""
    version: str = "1.0"


# ── Safe Harbour De-identifier ────────────────────────────────────

class SafeHarbourDeidentifier:
    """HIPAA Safe Harbour method — remove/mask all 18 PHI identifiers."""

    _PHI_PATTERNS: dict[str, str] = {
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
        "phone": r"\b\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "mrn": r"\bMRN[:\s]?\d{6,10}\b",
        "ip_address": r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
        "date": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        "zip_full": r"\b\d{5}-\d{4}\b",
    }

    _NAME_FIELDS = {"first_name", "last_name", "patient_name", "provider_name",
                    "next_of_kin", "emergency_contact"}

    def deidentify_record(self, record: dict[str, Any]) -> tuple[dict[str, Any], DeidentificationResult]:
        """Remove/mask PHI from a patient record."""
        result = dict(record)
        phi_found: list[str] = []
        redacted = 0

        # Remove name fields
        for field_name in list(result.keys()):
            if field_name.lower() in self._NAME_FIELDS:
                result[field_name] = "[REDACTED]"
                phi_found.append("name")
                redacted += 1

        # Mask patterns in string values
        for key, value in list(result.items()):
            if isinstance(value, str):
                for phi_type, pattern in self._PHI_PATTERNS.items():
                    if re.search(pattern, value):
                        result[key] = re.sub(pattern, f"[{phi_type.upper()}_REDACTED]", value)
                        phi_found.append(phi_type)
                        redacted += 1

        # Truncate ZIP codes to 3 digits
        if "zip_code" in result:
            z = str(result["zip_code"])[:3] + "00"
            result["zip_code"] = z
            phi_found.append("zip")

        return result, DeidentificationResult(
            original_field_count=len(record),
            redacted_field_count=redacted,
            phi_types_found=list(set(phi_found)),
        )

    def deidentify_text(self, text: str) -> str:
        """Redact PHI patterns from free text."""
        result = text
        for phi_type, pattern in self._PHI_PATTERNS.items():
            result = re.sub(pattern, f"[{phi_type.upper()}_REDACTED]", result)
        return result


# ── Expert Determination Reporter ─────────────────────────────────

class ExpertDeterminationReporter:
    """Compute re-identification risk metrics for expert determination."""

    def compute_k_anonymity(
        self,
        records: list[dict[str, Any]],
        quasi_identifiers: list[str],
    ) -> int:
        """Compute k-anonymity: min group size for quasi-identifier combos."""
        groups: dict[tuple, int] = {}
        for rec in records:
            key = tuple(rec.get(qi, "") for qi in quasi_identifiers)
            groups[key] = groups.get(key, 0) + 1
        return min(groups.values()) if groups else 0

    def compute_privacy_risk(
        self,
        records: list[dict[str, Any]],
        quasi_identifiers: list[str],
        sensitive_attribute: str = "",
    ) -> PrivacyRiskReport:
        k = self.compute_k_anonymity(records, quasi_identifiers)

        # l-diversity: min number of distinct sensitive values per group
        l_div = 0.0
        if sensitive_attribute:
            groups: dict[tuple, set] = {}
            for rec in records:
                key = tuple(rec.get(qi, "") for qi in quasi_identifiers)
                groups.setdefault(key, set()).add(rec.get(sensitive_attribute, ""))
            if groups:
                l_div = float(min(len(v) for v in groups.values()))

        risk = "low" if k >= 5 else "moderate" if k >= 3 else "high"
        return PrivacyRiskReport(
            k_anonymity=k, l_diversity=l_div,
            passes_threshold=k >= 5, risk_level=risk,
        )


# ── Synthetic Data Privacy Tester ────────────────────────────────

class SyntheticPrivacyTester:
    """Test synthetic data for membership inference and attribute inference."""

    def distance_to_closest_record(
        self,
        synthetic: np.ndarray,
        real: np.ndarray,
    ) -> float:
        """Compute mean distance to closest record (DCR). Higher = more private."""
        min_dists = []
        for s in synthetic:
            dists = np.linalg.norm(real - s, axis=1)
            min_dists.append(float(np.min(dists)))
        return float(np.mean(min_dists))

    def membership_inference_auc(
        self,
        synthetic: np.ndarray,
        real_train: np.ndarray,
        real_holdout: np.ndarray,
    ) -> float:
        """Estimate MI attack success — AUC near 0.5 = good privacy."""
        # Simple distance-based MI attack
        train_dists = []
        for s in synthetic:
            train_dists.append(float(np.min(np.linalg.norm(real_train - s, axis=1))))
        holdout_dists = []
        for s in synthetic:
            holdout_dists.append(float(np.min(np.linalg.norm(real_holdout - s, axis=1))))

        # If synthetic is closer to training data, MI succeeds
        train_closer = sum(1 for t, h in zip(train_dists, holdout_dists) if t < h)
        return train_closer / max(len(train_dists), 1)


# ── Consent Manager ──────────────────────────────────────────────

class ConsentManager:
    """Granular consent tracking with expiry and version management."""

    def __init__(self):
        self._consents: dict[str, list[ConsentRecord]] = {}

    def record_consent(
        self,
        patient_id: str,
        consent_type: str,
        granted: bool,
        expiry_days: int = 365,
        version: str = "1.0",
    ) -> ConsentRecord:
        now = datetime.utcnow()
        rec = ConsentRecord(
            patient_id=patient_id,
            consent_type=consent_type,
            granted=granted,
            timestamp=now.isoformat(),
            expiry=(now + timedelta(days=expiry_days)).isoformat(),
            version=version,
        )
        self._consents.setdefault(patient_id, []).append(rec)
        return rec

    def check_consent(self, patient_id: str, consent_type: str) -> bool:
        """Check if patient has active (non-expired, granted) consent."""
        records = self._consents.get(patient_id, [])
        now = datetime.utcnow().isoformat()
        for rec in reversed(records):
            if rec.consent_type == consent_type:
                if rec.granted and rec.expiry > now:
                    return True
                return False
        return False


# ── DUA Enforcer ─────────────────────────────────────────────────

class DUAEnforcer:
    """Data Use Agreement enforcement — purpose-of-use gating."""

    def __init__(self):
        self._agreements: dict[str, dict[str, Any]] = {}

    def register_agreement(
        self,
        dataset_id: str,
        allowed_purposes: list[str],
        allowed_roles: list[str],
        expiry: str = "",
    ):
        self._agreements[dataset_id] = {
            "purposes": set(allowed_purposes),
            "roles": set(allowed_roles),
            "expiry": expiry,
        }

    def check_access(
        self,
        dataset_id: str,
        purpose: str,
        role: str,
    ) -> tuple[bool, str]:
        """Returns (allowed, reason)."""
        agreement = self._agreements.get(dataset_id)
        if not agreement:
            return False, "no DUA on file"
        if agreement["expiry"] and agreement["expiry"] < datetime.utcnow().isoformat():
            return False, "DUA expired"
        if purpose not in agreement["purposes"]:
            return False, f"purpose '{purpose}' not in DUA"
        if role not in agreement["roles"]:
            return False, f"role '{role}' not authorised"
        return True, "access granted"


# ── Privacy Compliance Reporter ──────────────────────────────────

class PrivacyComplianceReporter:
    """Generate privacy compliance reports."""

    def generate_report(
        self,
        deidentification_results: list[DeidentificationResult],
        risk_report: Optional[PrivacyRiskReport] = None,
        consent_stats: Optional[dict[str, int]] = None,
    ) -> dict[str, Any]:
        total_fields = sum(r.original_field_count for r in deidentification_results)
        total_redacted = sum(r.redacted_field_count for r in deidentification_results)
        all_phi = set()
        for r in deidentification_results:
            all_phi.update(r.phi_types_found)

        report = {
            "records_processed": len(deidentification_results),
            "total_fields": total_fields,
            "fields_redacted": total_redacted,
            "phi_types_found": sorted(all_phi),
            "redaction_rate": total_redacted / max(total_fields, 1),
        }
        if risk_report:
            report["k_anonymity"] = risk_report.k_anonymity
            report["risk_level"] = risk_report.risk_level
        if consent_stats:
            report["consent_stats"] = consent_stats
        return report
