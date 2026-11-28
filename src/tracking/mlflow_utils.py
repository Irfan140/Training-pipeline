"""MLflow tracking with a local-file fallback."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Mapping


DEFAULT_TRACKING_URI = "./experiments/mlruns"


def load_environment(env_file: str | Path = ".env") -> None:
    """Load local environment values when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path=env_file, override=False)


def get_tracking_uri(config_uri: str | None = None) -> str:
    """Choose the environment URI before config and local default."""
    uri = os.getenv("MLFLOW_TRACKING_URI") or config_uri or DEFAULT_TRACKING_URI
    if "://" in uri or uri.startswith("file:"):
        return uri
    path = Path(uri).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path.as_uri()


class MLflowTracker:
    """No-op-safe wrapper around one MLflow run."""

    def __init__(
        self,
        enabled: bool = True,
        tracking_uri: str | None = None,
        experiment_name: str = "fashion-mnist-cnn",
        run_name: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.run_name = run_name
        self.tracking_uri = get_tracking_uri(tracking_uri)
        self._mlflow: Any | None = None
        self._active = False
        if enabled:
            self._configure(experiment_name)

    def _configure(self, experiment_name: str) -> None:
        try:
            import mlflow
        except ImportError:
            warnings.warn("MLflow is not installed; tracking is disabled.", stacklevel=2)
            self.enabled = False
            return
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME") or experiment_name)
        self._mlflow = mlflow

    def start_run(self) -> None:
        """Start a run if tracking is enabled."""
        if self.enabled and self._mlflow is not None and not self._active:
            self._mlflow.start_run(run_name=self.run_name)
            self._active = True

    def end_run(self) -> None:
        """Close the active MLflow run."""
        if self.enabled and self._mlflow is not None and self._active:
            self._mlflow.end_run()
            self._active = False

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log primitive hyperparameters."""
        if self.enabled and self._mlflow is not None:
            self._mlflow.log_params(_serializable_mapping(params))

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Log scalar metrics for one epoch."""
        if self.enabled and self._mlflow is not None:
            cleaned = {name: float(value) for name, value in metrics.items()}
            self._mlflow.log_metrics(cleaned, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        """Log a saved checkpoint as an MLflow artifact."""
        if self.enabled and self._mlflow is not None:
            self._mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def __enter__(self) -> "MLflowTracker":
        self.start_run()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.end_run()


def _serializable_mapping(values: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    result: dict[str, str | int | float | bool] = {}
    for key, value in values.items():
        if isinstance(value, (str, int, float, bool)):
            result[str(key)] = value
        elif value is not None:
            result[str(key)] = str(value)
    return result
