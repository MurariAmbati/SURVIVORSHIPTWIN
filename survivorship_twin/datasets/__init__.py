"""Dataset package — loaders for each cohort mapping to SurvivorRecord."""

from survivorship_twin.datasets.schema import SurvivorRecord  # noqa: F401
from survivorship_twin.datasets.composite import CompositeSurvivorDataset  # noqa: F401
from survivorship_twin.datasets.synthetic import generate_synthetic_cohort  # noqa: F401

__all__ = ["SurvivorRecord", "CompositeSurvivorDataset", "generate_synthetic_cohort"]
