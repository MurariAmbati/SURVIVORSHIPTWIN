"""Immutable audit trail, provenance tracking, and regulatory compliance."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class AuditEntry:
    """Single immutable audit log entry."""
    entry_id: str
    timestamp: str
    actor: str
    action: str  # predict / recommend / access / update / delete
    resource_type: str
    resource_id: str
    context_hash: str = ""
    prev_hash: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProvenanceNode:
    """Node in provenance DAG."""
    node_id: str
    node_type: str  # data / model / prediction / config
    version: str = ""
    parents: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplianceCheckResult:
    """Result of a compliance check."""
    framework: str  # FDA_SaMD / EU_MDR / 21CFR11 / HIPAA
    requirement: str
    status: str = "pass"  # pass / fail / na
    evidence: str = ""
    notes: str = ""


# ── Immutable Audit Logger ───────────────────────────────────────

class AuditLogger:
    """Append-only, hash-chained audit log."""

    def __init__(self):
        self._entries: list[AuditEntry] = []
        self._last_hash: str = "0" * 64

    def log(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        details: Optional[dict[str, Any]] = None,
    ) -> AuditEntry:
        """Append an immutable audit entry."""
        now = datetime.utcnow().isoformat()
        content = f"{now}|{actor}|{action}|{resource_type}|{resource_id}|{self._last_hash}"
        context_hash = hashlib.sha256(content.encode()).hexdigest()

        entry = AuditEntry(
            entry_id=context_hash[:16],
            timestamp=now,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            context_hash=context_hash,
            prev_hash=self._last_hash,
            details=details or {},
        )
        self._entries.append(entry)
        self._last_hash = context_hash
        return entry

    def verify_chain(self) -> bool:
        """Verify hash chain integrity."""
        prev = "0" * 64
        for entry in self._entries:
            if entry.prev_hash != prev:
                return False
            content = (f"{entry.timestamp}|{entry.actor}|{entry.action}|"
                       f"{entry.resource_type}|{entry.resource_id}|{prev}")
            expected = hashlib.sha256(content.encode()).hexdigest()
            if entry.context_hash != expected:
                return False
            prev = entry.context_hash
        return True

    def get_entries(
        self,
        actor: Optional[str] = None,
        action: Optional[str] = None,
        resource_id: Optional[str] = None,
    ) -> list[AuditEntry]:
        results = self._entries
        if actor:
            results = [e for e in results if e.actor == actor]
        if action:
            results = [e for e in results if e.action == action]
        if resource_id:
            results = [e for e in results if e.resource_id == resource_id]
        return results

    @property
    def chain_length(self) -> int:
        return len(self._entries)


# ── Provenance Tracker ───────────────────────────────────────────

class ProvenanceTracker:
    """Directed acyclic graph linking predictions to their inputs."""

    def __init__(self):
        self._nodes: dict[str, ProvenanceNode] = {}

    def add_node(
        self,
        node_id: str,
        node_type: str,
        version: str = "",
        parents: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ProvenanceNode:
        node = ProvenanceNode(
            node_id=node_id,
            node_type=node_type,
            version=version,
            parents=parents or [],
            metadata=metadata or {},
        )
        self._nodes[node_id] = node
        return node

    def get_lineage(self, node_id: str) -> list[ProvenanceNode]:
        """BFS traversal of ancestors."""
        visited = set()
        queue = [node_id]
        lineage = []
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            node = self._nodes.get(current)
            if node:
                lineage.append(node)
                queue.extend(node.parents)
        return lineage

    def get_descendants(self, node_id: str) -> list[ProvenanceNode]:
        """Find all nodes that depend on a given node."""
        descendants = []
        for nid, node in self._nodes.items():
            if node_id in node.parents:
                descendants.append(node)
                descendants.extend(self.get_descendants(nid))
        return descendants


# ── Decision Lineage Explorer ────────────────────────────────────

class DecisionLineageExplorer:
    """Trace any recommendation back to raw inputs."""

    def __init__(self, provenance: ProvenanceTracker, audit: AuditLogger):
        self.provenance = provenance
        self.audit = audit

    def trace(self, prediction_id: str) -> dict[str, Any]:
        """Full lineage: provenance DAG + audit trail for a prediction."""
        lineage = self.provenance.get_lineage(prediction_id)
        audit_trail = self.audit.get_entries(resource_id=prediction_id)

        return {
            "prediction_id": prediction_id,
            "provenance_chain": [
                {"id": n.node_id, "type": n.node_type, "version": n.version,
                 "parents": n.parents}
                for n in lineage
            ],
            "audit_events": [
                {"action": e.action, "actor": e.actor, "timestamp": e.timestamp}
                for e in audit_trail
            ],
        }


# ── Compliance Checker ───────────────────────────────────────────

class ComplianceChecker:
    """Automated compliance checks for FDA SaMD, EU MDR, 21 CFR Part 11, HIPAA."""

    _FRAMEWORKS: dict[str, list[dict[str, str]]] = {
        "FDA_SaMD": [
            {"requirement": "risk_classification", "description": "SaMD risk level determined (I-IV)"},
            {"requirement": "clinical_validation", "description": "Clinical evidence documented"},
            {"requirement": "software_lifecycle", "description": "IEC 62304 lifecycle documented"},
            {"requirement": "cybersecurity", "description": "Cybersecurity risk analysis performed"},
        ],
        "21CFR11": [
            {"requirement": "electronic_signatures", "description": "Tamper-evident signatures"},
            {"requirement": "audit_trail", "description": "Immutable audit trail maintained"},
            {"requirement": "access_controls", "description": "Role-based access implemented"},
            {"requirement": "data_integrity", "description": "Hash-chain verification available"},
        ],
        "HIPAA": [
            {"requirement": "access_controls", "description": "Access logging enabled"},
            {"requirement": "encryption", "description": "Data encrypted at rest and in transit"},
            {"requirement": "deidentification", "description": "PHI de-identification available"},
            {"requirement": "breach_notification", "description": "Breach notification process documented"},
        ],
    }

    def check(
        self,
        framework: str,
        evidence: dict[str, bool],
    ) -> list[ComplianceCheckResult]:
        """Run compliance checks against evidence."""
        reqs = self._FRAMEWORKS.get(framework, [])
        results = []
        for req in reqs:
            name = req["requirement"]
            passed = evidence.get(name, False)
            results.append(ComplianceCheckResult(
                framework=framework,
                requirement=name,
                status="pass" if passed else "fail",
                evidence=req["description"],
            ))
        return results


# ── Access Control Logger ────────────────────────────────────────

class AccessControlLogger:
    """Log data access events with role and purpose."""

    def __init__(self, audit_logger: Optional[AuditLogger] = None):
        self._logger = audit_logger or AuditLogger()

    def log_access(
        self,
        user_id: str,
        role: str,
        resource_type: str,
        resource_id: str,
        purpose: str,
        access_type: str = "read",
    ) -> AuditEntry:
        return self._logger.log(
            actor=user_id,
            action=f"access_{access_type}",
            resource_type=resource_type,
            resource_id=resource_id,
            details={"role": role, "purpose": purpose},
        )

    def get_access_log(self, resource_id: str) -> list[AuditEntry]:
        return self._logger.get_entries(resource_id=resource_id)


# ── Retention Manager ───────────────────────────────────────────

class RetentionManager:
    """Data retention policy enforcement."""

    def __init__(self, default_retention_days: int = 2555):  # ~7 years
        self.default_retention_days = default_retention_days
        self._policies: dict[str, int] = {}

    def set_policy(self, resource_type: str, retention_days: int):
        self._policies[resource_type] = retention_days

    def check_retention(self, resource_type: str, created_date: str) -> dict[str, Any]:
        """Check if a record has exceeded its retention period."""
        retention = self._policies.get(resource_type, self.default_retention_days)
        from datetime import timedelta
        try:
            created = datetime.fromisoformat(created_date)
            expiry = created + timedelta(days=retention)
            expired = datetime.utcnow() > expiry
        except (ValueError, TypeError):
            expired = False
            expiry = None

        return {
            "resource_type": resource_type,
            "retention_days": retention,
            "expired": expired,
            "expiry_date": expiry.isoformat() if expiry else "",
        }


# ── Compliance Reporter ─────────────────────────────────────────

class ComplianceReporter:
    """Generate compliance status reports."""

    def generate(
        self,
        check_results: list[ComplianceCheckResult],
        audit_logger: Optional[AuditLogger] = None,
    ) -> dict[str, Any]:
        total = len(check_results)
        passed = sum(1 for r in check_results if r.status == "pass")
        failed = [r for r in check_results if r.status == "fail"]

        report = {
            "total_checks": total,
            "passed": passed,
            "failed": total - passed,
            "compliance_rate": passed / max(total, 1),
            "failed_requirements": [
                {"framework": r.framework, "requirement": r.requirement}
                for r in failed
            ],
        }
        if audit_logger:
            report["audit_chain_valid"] = audit_logger.verify_chain()
            report["audit_entries"] = audit_logger.chain_length

        return report
