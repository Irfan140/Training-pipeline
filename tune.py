"""Tune training hyperparameters, then train with the best trial."""

import argparse
import json
import os
from pathlib import Path

import optuna

from src.tracking.mlflow_utils import load_environment
from src.tuning.objective import objective
from src.utils.config import load_pipeline_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the configured image classifier.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--skip-final-training", action="store_true")
    args = parser.parse_args()

    load_environment()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Optuna tuning runs on one process and one GPU; do not use torchrun.")
    config = load_pipeline_config(args.config)
    tuning_config = config.get("tuning", {})
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, config),
        n_trials=int(tuning_config.get("n_trials", 20)),
        timeout=tuning_config.get("timeout_seconds"),
    )

    best_params = dict(study.best_params)
    output_path = Path(tuning_config.get("best_params_path", "experiments/best_params.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(best_params, handle, indent=2)
    print(json.dumps({"best_value": study.best_value, "best_params": best_params}, indent=2))

    if not args.skip_final_training:
        from train import run_training

        run_training(
            args.config,
            overrides=best_params,
            run_name="final-best-params",
        )


if __name__ == "__main__":
    main()
