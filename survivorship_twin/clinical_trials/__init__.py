"""Clinical trial matching and enrolment decision-support."""

from .core import (
    EligibilityCriterion,
    TrialRecord,
    MatchResult,
    ConsentRecord,
    FollowUpSchedule,
    EligibilityEvaluator,
    TrialMatcher,
    SlotTracker,
    ConsentManager,
    PostTrialSurveillance,
    TrialFeatureVector,
)

__all__ = [
    "EligibilityCriterion",
    "TrialRecord",
    "MatchResult",
    "ConsentRecord",
    "FollowUpSchedule",
    "EligibilityEvaluator",
    "TrialMatcher",
    "SlotTracker",
    "ConsentManager",
    "PostTrialSurveillance",
    "TrialFeatureVector",
]
