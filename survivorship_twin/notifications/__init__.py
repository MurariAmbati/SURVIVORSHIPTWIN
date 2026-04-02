"""Clinical decision-support triggering, alerting, and escalation management."""

from .core import CDSHookService, RuleTriggerEngine, MLAlertGenerator, AlertFatigueManager, EscalationChainRunner, NotificationDispatcher, AlertAuditLogger

__all__ = ['CDSHookService', 'RuleTriggerEngine', 'MLAlertGenerator', 'AlertFatigueManager', 'EscalationChainRunner', 'NotificationDispatcher', 'AlertAuditLogger']
