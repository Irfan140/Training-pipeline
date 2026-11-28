"""Tune hyperparameters across GPUs, then train the final model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import optuna
import torch
from optuna.samplers import TPESampler
from optuna.storages.journal import JournalFileBackend

from src.data.dataset import ensure_dataset_available
from src.tracking.mlflow_utils import MLflowTracker, load_environment
from src.tuning.objective import objective
from src.utils.config import load_pipeline_config


def _create_storage(journal_path: Path) -> optuna.storages.JournalStorage:
    """Create shared journal storage for parallel trial workers."""
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    return optuna.storages.JournalStorage(JournalFileBackend(str(journal_path)))


def _select_gpu_tokens(tuning_config: dict[str, Any]) -> list[str]:
    """Return physical GPU identifiers visible to this process."""
    if not torch.cuda.is_available():
        return []

    gpu_count = torch.cuda.device_count()
    visible_tokens = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_tokens and visible_tokens != "-1":
        tokens = [token.strip() for token in visible_tokens.split(",") if token.strip()]
    else:
        tokens = [str(index) for index in range(gpu_count)]
    tokens = tokens[:gpu_count]

    configured_ids = tuning_config.get("gpu_ids", "auto")
    if isinstance(configured_ids, str) and configured_ids.lower() == "auto":
        selected = list(range(gpu_count))
    elif isinstance(configured_ids, list):
        selected = [int(value) for value in configured_ids]
        invalid = [value for value in selected if value < 0 or value >= gpu_count]
        if invalid:
            raise ValueError(
                f"Configured tuning GPU IDs {invalid} are not visible; "
                f"this process sees {gpu_count} GPU(s)."
            )
    else:
        raise ValueError("tuning.gpu_ids must be 'auto' or a list of visible GPU IDs.")

    max_workers = tuning_config.get("max_parallel_trials")
    if max_workers is not None:
        max_workers = int(max_workers)
        if max_workers < 1:
            raise ValueError("tuning.max_parallel_trials must be at least 1 or null.")
        selected = selected[:max_workers]

    return [tokens[index] for index in selected]


def _worker_command(
    config_path: Path,
    journal_path: Path,
    study_name: str,
    worker_trials: int,
    sampler_seed: int,
) -> list[str]:
    """Build the internal worker process command."""
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        str(config_path),
        "--worker",
        "--journal-path",
        str(journal_path),
        "--study-name",
        study_name,
        "--worker-trials",
        str(worker_trials),
        "--sampler-seed",
        str(sampler_seed),
    ]


def _run_worker(
    config: dict[str, Any],
    journal_path: Path,
    study_name: str,
    n_trials: int,
    sampler_seed: int,
) -> None:
    """Run a set of trials in one GPU-isolated process."""
    assigned_gpu = os.getenv("TUNING_GPU_ID")
    if assigned_gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"Tuning worker could not isolate GPU {assigned_gpu}.")
        torch.cuda.set_device(0)
    study = optuna.load_study(
        study_name=study_name,
        storage=_create_storage(journal_path),
        sampler=TPESampler(seed=sampler_seed),
    )
    study.optimize(
        lambda trial: objective(trial, config),
        n_trials=n_trials,
        timeout=config.get("tuning", {}).get("timeout_seconds"),
        gc_after_trial=True,
    )


def _launch_gpu_workers(
    config_path: Path,
    journal_path: Path,
    study_name: str,
    gpu_tokens: list[str],
    n_trials: int,
    seed: int,
) -> None:
    """Run independent trial workers with one visible GPU per process."""
    worker_count = min(len(gpu_tokens), n_trials)
    base_trials, extra_trials = divmod(n_trials, worker_count)
    processes: list[tuple[str, subprocess.Popen[bytes]]] = []

    for worker_index, gpu_token in enumerate(gpu_tokens[:worker_count]):
        worker_trials = base_trials + (1 if worker_index < extra_trials else 0)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = gpu_token
        environment["TUNING_GPU_ID"] = gpu_token
        command = _worker_command(
            config_path=config_path,
            journal_path=journal_path,
            study_name=study_name,
            worker_trials=worker_trials,
            sampler_seed=seed + worker_index,
        )
        print(
            f"Starting tuning worker on GPU {gpu_token} "
            f"for {worker_trials} trial(s).",
            flush=True,
        )
        process = subprocess.Popen(command, cwd=config_path.parent.parent, env=environment)
        processes.append((gpu_token, process))

    failed_workers: list[str] = []
    for gpu_token, process in processes:
        if process.wait() != 0:
            failed_workers.append(gpu_token)
    if failed_workers:
        raise RuntimeError(
            "Optuna worker process(es) failed on GPU(s): "
            + ", ".join(failed_workers)
        )


def _run_final_training(
    config_path: Path,
    best_params_path: Path,
) -> None:
    """Run the final training entry point, which enables DDP from config."""
    command = [
        sys.executable,
        str(config_path.parent.parent / "train.py"),
        "--config",
        str(config_path),
        "--params-file",
        str(best_params_path),
    ]
    subprocess.run(command, cwd=config_path.parent.parent, check=True)


def _run_coordinator(args: argparse.Namespace) -> None:
    """Coordinate trial workers and optionally launch final training."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError(
            "Run tune.py directly. It assigns one GPU to each Optuna worker; "
            "do not launch tune.py with torchrun."
        )

    config_path = Path(args.config).resolve()
    config = load_pipeline_config(config_path)
    tuning_config = dict(config.get("tuning", {}))
    dataset_root = ensure_dataset_available(config["data"])
    print(f"Dataset ready at {dataset_root}.", flush=True)
    tracker_config = dict(config.get("mlflow", {}))
    MLflowTracker(
        enabled=bool(tracker_config.get("enabled", True)),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=(
            f"{tracker_config.get('experiment_name', 'kaggle-image-cnn')}-tuning"
        ),
    )
    n_trials = int(tuning_config.get("n_trials", 40))
    if n_trials < 1:
        raise ValueError("tuning.n_trials must be at least 1.")

    project_root = config_path.parent.parent
    journal_path = Path(tuning_config.get("journal_path", "experiments/optuna.log"))
    if not journal_path.is_absolute():
        journal_path = project_root / journal_path
    journal_path.parent.mkdir(parents=True, exist_ok=True)

    study_prefix = str(tuning_config.get("study_name", "image-cnn-tuning"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    study_name = f"{study_prefix}-{run_id}-{uuid.uuid4().hex[:6]}"
    seed = int(config.get("seed", 42))
    sampler = TPESampler(seed=seed)
    optuna.create_study(
        study_name=study_name,
        storage=_create_storage(journal_path),
        sampler=sampler,
        direction="maximize",
    )

    gpu_tokens = _select_gpu_tokens(tuning_config)
    if not bool(tuning_config.get("parallel_trials", True)):
        gpu_tokens = gpu_tokens[:1]

    if gpu_tokens:
        _launch_gpu_workers(
            config_path=config_path,
            journal_path=journal_path,
            study_name=study_name,
            gpu_tokens=gpu_tokens,
            n_trials=n_trials,
            seed=seed,
        )
    else:
        print("No CUDA GPU is available; running Optuna trials sequentially on CPU.")
        study = optuna.load_study(
            study_name=study_name,
            storage=_create_storage(journal_path),
            sampler=sampler,
        )
        study.optimize(
            lambda trial: objective(trial, config),
            n_trials=n_trials,
            timeout=tuning_config.get("timeout_seconds"),
            gc_after_trial=True,
        )

    study = optuna.load_study(
        study_name=study_name,
        storage=_create_storage(journal_path),
    )
    completed_trials = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed_trials:
        raise RuntimeError("Optuna finished without a completed trial.")

    best_params = dict(study.best_params)
    best_params_path = Path(
        tuning_config.get("best_params_path", "experiments/best_params.json")
    )
    if not best_params_path.is_absolute():
        best_params_path = project_root / best_params_path
    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    with best_params_path.open("w", encoding="utf-8") as handle:
        json.dump(best_params, handle, indent=2)

    print(
        json.dumps(
            {
                "study_name": study_name,
                "worker_count": min(len(gpu_tokens), n_trials) if gpu_tokens else 1,
                "completed_trials": len(completed_trials),
                "best_value": study.best_value,
                "best_params": best_params,
                "best_params_path": str(best_params_path),
            },
            indent=2,
        ),
        flush=True,
    )

    if not args.skip_final_training:
        _run_final_training(config_path, best_params_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and train the image classifier.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--skip-final-training", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--journal-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--study-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-trials", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--sampler-seed", type=int, default=42, help=argparse.SUPPRESS)
    args = parser.parse_args()

    load_environment()
    if args.worker:
        if not args.journal_path or not args.study_name or args.worker_trials is None:
            parser.error("Internal tuning worker arguments are incomplete.")
        config_path = Path(args.config).resolve()
        config = load_pipeline_config(config_path)
        _run_worker(
            config=config,
            journal_path=Path(args.journal_path).resolve(),
            study_name=args.study_name,
            n_trials=args.worker_trials,
            sampler_seed=args.sampler_seed,
        )
        return

    _run_coordinator(args)


if __name__ == "__main__":
    main()
