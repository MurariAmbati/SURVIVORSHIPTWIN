"""
Experiment Tracking Integration for SurvivorshipTwin.

Provides a unified tracker interface with backends for:
  - MLflow (production experiment management)
  - Weights & Biases (wandb — cloud experiment tracking)
  - Local JSON logger (zero-dependency fallback)

The SurvivorshipTrainer instantiates a tracker via the config
and calls log_metrics / log_params / log_artifact throughout training.
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Tracker Interface
# ═══════════════════════════════════════════════════════════════════

class ExperimentTracker(ABC):
    """Abstract experiment tracker."""

    @abstractmethod
    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        ...

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        ...

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        ...

    @abstractmethod
    def log_artifact(self, path: str | Path, artifact_type: str = "model") -> None:
        ...

    @abstractmethod
    def end_run(self) -> None:
        ...

    def log_stage_start(self, stage_name: str, stage_idx: int) -> None:
        """Log training stage transition."""
        self.log_metrics({"stage_idx": float(stage_idx)})
        logger.info(f"[Tracker] Stage {stage_idx}: {stage_name}")

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float | None = None,
        lr: float | None = None,
        **extra_metrics,
    ) -> None:
        """Convenience: log epoch-level metrics."""
        metrics = {"train_loss": train_loss}
        if val_loss is not None:
            metrics["val_loss"] = val_loss
        if lr is not None:
            metrics["learning_rate"] = lr
        metrics.update(extra_metrics)
        self.log_metrics(metrics, step=epoch)


# ═══════════════════════════════════════════════════════════════════
# MLflow Backend
# ═══════════════════════════════════════════════════════════════════

class MLflowTracker(ExperimentTracker):
    """
    MLflow experiment tracking backend.

    Requires `mlflow` to be installed.
    """

    def __init__(
        self,
        experiment_name: str = "survivorship-twin",
        tracking_uri: str | None = None,
    ):
        import mlflow
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self._run = None

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        self._run = self._mlflow.start_run(run_name=run_name, tags=tags)

    def log_params(self, params: dict[str, Any]) -> None:
        # MLflow params must be strings; flatten nested dicts
        flat = _flatten_dict(params)
        # MLflow has a 500-char limit per value
        safe = {k: str(v)[:500] for k, v in flat.items()}
        self._mlflow.log_params(safe)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str | Path, artifact_type: str = "model") -> None:
        self._mlflow.log_artifact(str(path))

    def end_run(self) -> None:
        self._mlflow.end_run()
        self._run = None


# ═══════════════════════════════════════════════════════════════════
# Weights & Biases Backend
# ═══════════════════════════════════════════════════════════════════

class WandbTracker(ExperimentTracker):
    """
    Weights & Biases experiment tracking backend.

    Requires `wandb` to be installed.
    """

    def __init__(
        self,
        project: str = "survivorship-twin",
        entity: str | None = None,
    ):
        import wandb
        self._wandb = wandb
        self._project = project
        self._entity = entity
        self._run = None

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        tag_list = list(tags.values()) if tags else []
        self._run = self._wandb.init(
            project=self._project,
            entity=self._entity,
            name=run_name,
            tags=tag_list,
            reinit=True,
        )

    def log_params(self, params: dict[str, Any]) -> None:
        if self._run:
            self._run.config.update(_flatten_dict(params))

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        log_data = dict(metrics)
        if step is not None:
            log_data["step"] = step
        self._wandb.log(log_data)

    def log_artifact(self, path: str | Path, artifact_type: str = "model") -> None:
        art = self._wandb.Artifact(
            name=Path(path).stem,
            type=artifact_type,
        )
        art.add_file(str(path))
        if self._run:
            self._run.log_artifact(art)

    def end_run(self) -> None:
        if self._run:
            self._run.finish()
            self._run = None


# ═══════════════════════════════════════════════════════════════════
# Local JSON Logger (zero-dependency fallback)
# ═══════════════════════════════════════════════════════════════════

class LocalJsonTracker(ExperimentTracker):
    """
    Lightweight local tracker that writes JSON lines to a log file.
    No external dependencies required.
    """

    def __init__(self, log_dir: str | Path = "./experiment_logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._run_name: str | None = None
        self._log_file: Path | None = None
        self._params: dict[str, Any] = {}
        self._start_time: float = 0.0

    def start_run(self, run_name: str, tags: dict[str, str] | None = None) -> None:
        self._run_name = run_name
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._log_file = self.log_dir / f"{run_name}_{timestamp}.jsonl"
        self._start_time = time.time()
        self._write({"event": "run_start", "run_name": run_name, "tags": tags or {}})

    def log_params(self, params: dict[str, Any]) -> None:
        self._params.update(params)
        self._write({"event": "params", "params": _flatten_dict(params)})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._write({"event": "metrics", "step": step, "metrics": metrics})

    def log_artifact(self, path: str | Path, artifact_type: str = "model") -> None:
        self._write({"event": "artifact", "path": str(path), "type": artifact_type})

    def end_run(self) -> None:
        elapsed = time.time() - self._start_time
        self._write({"event": "run_end", "elapsed_seconds": round(elapsed, 2)})
        logger.info(f"Experiment log: {self._log_file}")

    def _write(self, record: dict) -> None:
        if self._log_file is None:
            return
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


# ═══════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════

def create_tracker(
    backend: str = "local",
    **kwargs,
) -> ExperimentTracker:
    """
    Instantiate an experiment tracker by name.

    Args:
        backend: "mlflow", "wandb", or "local"
        **kwargs: forwarded to the backend constructor
    """
    if backend == "mlflow":
        return MLflowTracker(**kwargs)
    elif backend == "wandb":
        return WandbTracker(**kwargs)
    else:
        return LocalJsonTracker(**kwargs)


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten nested dict with dot-separated keys."""
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)
