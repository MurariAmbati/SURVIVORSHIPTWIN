"""Clinical decision-support triggering, alerting, and escalation management."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class CDSCard:
    """SMART CDS Hooks-style suggestion card."""
    summary: str
    detail: str = ""
    indicator: str = "info"  # info / warning / critical
    source: str = "SurvivorshipTwin"
    suggestions: list[dict[str, str]] = field(default_factory=list)
    links: list[dict[str, str]] = field(default_factory=list)


@dataclass
class AlertRecord:
    """Fired alert record."""
    alert_id: str
    rule_name: str
    patient_id: str
    severity: str = "info"  # info / advisory / urgent / critical
    message: str = ""
    timestamp: str = ""
    acknowledged: bool = False
    suppressed: bool = False


@dataclass
class EscalationStep:
    """Single step in an escalation chain."""
    level: int
    role: str  # patient / nurse / PCP / oncologist
    channel: str = "in_app"  # in_app / sms / email / page
    timeout_minutes: int = 60


# ── CDS Hook Service ─────────────────────────────────────────────

class CDSHookService:
    """SMART-on-FHIR CDS Hooks compliant service (simplified)."""

    def __init__(self):
        self._hooks: dict[str, list[Callable]] = {
            "patient-view": [],
            "order-select": [],
            "order-sign": [],
        }

    def register_hook(self, hook_type: str, handler: Callable):
        if hook_type in self._hooks:
            self._hooks[hook_type].append(handler)

    def invoke(self, hook_type: str, context: dict[str, Any]) -> list[CDSCard]:
        """Invoke all handlers for a hook, returning CDS cards."""
        cards: list[CDSCard] = []
        for handler in self._hooks.get(hook_type, []):
            result = handler(context)
            if result:
                cards.extend(result if isinstance(result, list) else [result])
        return cards


# ── Rule-Based Trigger Engine ────────────────────────────────────

class RuleTriggerEngine:
    """Configurable IF-THEN rule engine for clinical triggers."""

    @dataclass
    class Rule:
        name: str
        condition: Callable[[dict[str, Any]], bool]
        severity: str = "advisory"
        message_template: str = ""

    def __init__(self):
        self._rules: list[RuleTriggerEngine.Rule] = []

    def add_rule(self, name: str, condition: Callable, severity: str = "advisory",
                 message: str = ""):
        self._rules.append(self.Rule(name, condition, severity, message))

    def add_threshold_rule(self, name: str, field: str, operator: str,
                           threshold: float, severity: str = "advisory"):
        """Convenience: add a simple threshold comparison rule."""
        ops = {
            ">": lambda v, t: v > t, ">=": lambda v, t: v >= t,
            "<": lambda v, t: v < t, "<=": lambda v, t: v <= t,
            "==": lambda v, t: v == t,
        }
        op_fn = ops.get(operator, ops[">"])

        def cond(ctx: dict[str, Any]) -> bool:
            val = ctx.get(field)
            return val is not None and op_fn(val, threshold)

        self.add_rule(name, cond, severity,
                      f"{field} {operator} {threshold}")

    def evaluate(self, context: dict[str, Any], patient_id: str = "") -> list[AlertRecord]:
        """Evaluate all rules against context, return fired alerts."""
        alerts = []
        now = datetime.utcnow().isoformat()
        for i, rule in enumerate(self._rules):
            if rule.condition(context):
                alerts.append(AlertRecord(
                    alert_id=f"alert-{i}-{now}",
                    rule_name=rule.name,
                    patient_id=patient_id,
                    severity=rule.severity,
                    message=rule.message_template,
                    timestamp=now,
                ))
        return alerts


# ── ML-Based Alert Generator ────────────────────────────────────

class MLAlertGenerator:
    """Model-driven alerts based on prediction confidence thresholds."""

    def __init__(self, confidence_threshold: float = 0.8):
        self.confidence_threshold = confidence_threshold

    def generate(
        self,
        prediction_name: str,
        predicted_value: float,
        confidence: float,
        patient_id: str = "",
        critical_threshold: Optional[float] = None,
    ) -> Optional[AlertRecord]:
        """Generate alert if prediction exceeds threshold with high confidence."""
        if confidence < self.confidence_threshold:
            return None
        if critical_threshold is not None and predicted_value > critical_threshold:
            severity = "critical"
        elif predicted_value > 0.7:
            severity = "urgent"
        elif predicted_value > 0.5:
            severity = "advisory"
        else:
            return None

        return AlertRecord(
            alert_id=f"ml-{prediction_name}-{datetime.utcnow().isoformat()}",
            rule_name=f"ml_{prediction_name}",
            patient_id=patient_id,
            severity=severity,
            message=f"{prediction_name}: {predicted_value:.2f} (conf={confidence:.2f})",
            timestamp=datetime.utcnow().isoformat(),
        )


# ── Alert Fatigue Manager ────────────────────────────────────────

class AlertFatigueManager:
    """Manage alert suppression, snooze, and frequency caps."""

    def __init__(self, max_per_hour: int = 10, snooze_minutes: int = 60):
        self.max_per_hour = max_per_hour
        self.snooze_minutes = snooze_minutes
        self._snoozed: dict[str, str] = {}  # rule_name → snooze_until
        self._recent: list[AlertRecord] = []

    def should_suppress(self, alert: AlertRecord) -> bool:
        """Determine if alert should be suppressed."""
        # Never suppress critical
        if alert.severity == "critical":
            return False
        # Check snooze
        snooze_until = self._snoozed.get(alert.rule_name, "")
        if snooze_until and snooze_until > datetime.utcnow().isoformat():
            return True
        # Check frequency cap
        recent_count = sum(1 for a in self._recent
                          if a.rule_name == alert.rule_name and not a.suppressed)
        return recent_count >= self.max_per_hour

    def snooze(self, rule_name: str, minutes: Optional[int] = None):
        mins = minutes or self.snooze_minutes
        from datetime import timedelta
        until = (datetime.utcnow() + timedelta(minutes=mins)).isoformat()
        self._snoozed[rule_name] = until

    def process(self, alert: AlertRecord) -> AlertRecord:
        """Process alert through fatigue management."""
        alert.suppressed = self.should_suppress(alert)
        self._recent.append(alert)
        return alert


# ── Escalation Chain Runner ──────────────────────────────────────

class EscalationChainRunner:
    """Multi-tier escalation logic."""

    def __init__(self, chain: Optional[list[EscalationStep]] = None):
        self.chain = chain or [
            EscalationStep(1, "patient", "in_app", 60),
            EscalationStep(2, "nurse", "sms", 30),
            EscalationStep(3, "PCP", "email", 60),
            EscalationStep(4, "oncologist", "page", 15),
        ]

    def determine_escalation(self, alert: AlertRecord) -> EscalationStep:
        """Determine escalation level based on severity."""
        severity_map = {"info": 0, "advisory": 1, "urgent": 2, "critical": 3}
        level = severity_map.get(alert.severity, 0)
        idx = min(level, len(self.chain) - 1)
        return self.chain[idx]

    def escalate(self, alert: AlertRecord) -> dict[str, Any]:
        step = self.determine_escalation(alert)
        return {
            "alert_id": alert.alert_id,
            "escalation_level": step.level,
            "target_role": step.role,
            "channel": step.channel,
            "timeout_minutes": step.timeout_minutes,
        }


# ── Notification Dispatcher ──────────────────────────────────────

class NotificationDispatcher:
    """Route notifications to appropriate channels."""

    def __init__(self):
        self._channel_handlers: dict[str, Callable] = {}
        self._dispatch_log: list[dict[str, Any]] = []

    def register_channel(self, channel: str, handler: Callable):
        self._channel_handlers[channel] = handler

    def dispatch(self, alert: AlertRecord, channel: str = "in_app",
                 recipient: str = "") -> dict[str, Any]:
        """Dispatch notification."""
        record = {
            "alert_id": alert.alert_id,
            "channel": channel,
            "recipient": recipient,
            "timestamp": datetime.utcnow().isoformat(),
            "delivered": True,
        }
        handler = self._channel_handlers.get(channel)
        if handler:
            handler(alert, recipient)
        self._dispatch_log.append(record)
        return record

    @property
    def log(self) -> list[dict[str, Any]]:
        return list(self._dispatch_log)


# ── Alert Audit Logger ──────────────────────────────────────────

class AlertAuditLogger:
    """Log all alert lifecycle events for compliance."""

    def __init__(self):
        self._entries: list[dict[str, Any]] = []

    def log_event(self, alert: AlertRecord, event: str, actor: str = "system"):
        self._entries.append({
            "alert_id": alert.alert_id,
            "event": event,
            "actor": actor,
            "timestamp": datetime.utcnow().isoformat(),
            "severity": alert.severity,
            "suppressed": alert.suppressed,
        })

    def get_trail(self, alert_id: str) -> list[dict[str, Any]]:
        return [e for e in self._entries if e["alert_id"] == alert_id]

    @property
    def all_entries(self) -> list[dict[str, Any]]:
        return list(self._entries)
