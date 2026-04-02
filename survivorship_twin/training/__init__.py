"""Training package — losses, staged training, and training loop."""

from survivorship_twin.training.trainer import SurvivorshipTrainer, StageConfig  # noqa: F401
from survivorship_twin.training.losses import (  # noqa: F401
    AutoBalancedMultiTaskLoss,
    CoxPartialLikelihoodLoss,
    DiscreteTimeSurvivalLoss,
    OrdinalCrossEntropyLoss,
    MaskedMSELoss,
)

__all__ = [
    "SurvivorshipTrainer", "StageConfig",
    "AutoBalancedMultiTaskLoss", "CoxPartialLikelihoodLoss",
    "DiscreteTimeSurvivalLoss", "OrdinalCrossEntropyLoss", "MaskedMSELoss",
]
