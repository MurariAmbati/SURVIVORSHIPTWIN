"""Helper to update Domain D __init__.py files."""
from pathlib import Path

BASE = Path(r"c:\Users\murar\OneDrive\Desktop\New folder\SURVIVORSHIPTWIN\survivorship_twin")


def write_init(rel: str, doc: str, imports: list[str]):
    p = BASE / rel / "__init__.py"
    imp_str = ", ".join(imports)
    lines = [
        f'"""{doc}"""',
        "",
        f"from .core import {imp_str}",
        "",
        f"__all__ = {imports!r}",
        "",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    print("OK", p)


write_init("federated",
           "Federated learning and privacy-preserving distributed computation.",
           ["FedAvgAggregator", "FedProxAggregator", "SecureAggregator",
            "DPNoiseInjector", "SitePersonaliser", "GradientCompressor",
            "HeterogeneityDiagnostics", "FederatedTrainer"])

write_init("privacy",
           "Privacy engineering, de-identification, and regulatory compliance.",
           ["SafeHarbourDeidentifier", "ExpertDeterminationReporter",
            "SyntheticPrivacyTester", "ConsentManager", "DUAEnforcer",
            "PrivacyComplianceReporter"])

write_init("interoperability",
           "Healthcare data-exchange standards: FHIR, HL7, OMOP CDM, and CDA.",
           ["FHIRMapper", "HL7v2Parser", "OMOPTransformer", "CDAGenerator",
            "BulkDataClient", "TerminologyService", "SMARTAuthClient"])

write_init("notifications",
           "Clinical decision-support triggering, alerting, and escalation management.",
           ["CDSHookService", "RuleTriggerEngine", "MLAlertGenerator",
            "AlertFatigueManager", "EscalationChainRunner", "NotificationDispatcher",
            "AlertAuditLogger"])

write_init("audit",
           "Immutable audit trail, provenance tracking, and regulatory compliance.",
           ["AuditLogger", "ProvenanceTracker", "DecisionLineageExplorer",
            "ComplianceChecker", "AccessControlLogger", "RetentionManager",
            "ComplianceReporter"])
