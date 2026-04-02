"""
Base cohort loader with common utilities for mapping raw data to SurvivorRecord.
Every cohort-specific loader inherits from CohortLoader.
"""

from __future__ import annotations

import abc
import hashlib
import logging
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from survivorship_twin.datasets.schema import SurvivorRecord

logger = logging.getLogger(__name__)


class CohortLoader(abc.ABC):
    """Abstract base for all cohort data loaders."""

    cohort_name: str = "base"

    def __init__(self, root_dir: str | Path, *, cache_dir: str | Path | None = None):
        self.root_dir = Path(root_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.root_dir / ".cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── abstract interface ──────────────────────────────────────────

    @abc.abstractmethod
    def _load_raw(self) -> pd.DataFrame:
        """Load the raw cohort data into a pandas DataFrame."""

    @abc.abstractmethod
    def _map_record(self, row: pd.Series) -> SurvivorRecord:
        """Map one raw row into a SurvivorRecord."""

    # ── public API ──────────────────────────────────────────────────

    def load(self) -> list[SurvivorRecord]:
        """Load all records, with caching."""
        cache_path = self.cache_dir / f"{self.cohort_name}_records.parquet"
        df = self._load_raw()
        logger.info("Loaded %d raw rows from %s", len(df), self.cohort_name)
        records = []
        for _, row in df.iterrows():
            try:
                records.append(self._map_record(row))
            except Exception:
                logger.warning("Skipped row in %s", self.cohort_name, exc_info=True)
        logger.info("Mapped %d / %d records for %s", len(records), len(df), self.cohort_name)
        return records

    def iterate(self) -> Iterator[SurvivorRecord]:
        """Iterate records lazily."""
        df = self._load_raw()
        for _, row in df.iterrows():
            try:
                yield self._map_record(row)
            except Exception:
                continue

    # ── helpers ─────────────────────────────────────────────────────

    @staticmethod
    def safe_float(val, default: float | None = None) -> float | None:
        """Safely convert to float, returning default on failure."""
        try:
            v = float(val)
            return v if np.isfinite(v) else default
        except (ValueError, TypeError):
            return default

    @staticmethod
    def safe_int(val, default: int | None = None) -> int | None:
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return default

    @staticmethod
    def safe_bool(val, default: bool | None = None) -> bool | None:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        s = str(val).strip().lower()
        if s in ("1", "yes", "true", "positive", "pos", "+"):
            return True
        if s in ("0", "no", "false", "negative", "neg", "-"):
            return False
        return default

    @staticmethod
    def deterministic_id(cohort: str, *parts: str) -> str:
        """Create a deterministic patient ID from cohort + key fields."""
        raw = f"{cohort}::{'::'.join(str(p) for p in parts)}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
