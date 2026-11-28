"""Train a FashionMNIST CNN from the project YAML configuration."""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloaders
from src.data.dataset import get_fashion_mnist_datasets
from src.models.cnn import build_model
from src.training.checkpoint import CheckpointManager
from src.training.loss import build_loss
from src.training.trainer import Trainer
from src.tracking.mlflow_utils import MLflowTracker, load_environment
from src.utils.config import load_pipeline_config
from src.utils.device import get_device
from src.utils.distributed import (
    barrier,
    cleanup_distributed,
    is_main_process,
    setup_distributed,
    wrap_distributed,
)
from src.utils.seed import set_seed


def run_training(
    config_path: str = "configs/train.yaml",
    overrides: Mapping[str, Any] | None = None,
    run_name: str | None = None,
    resume: str | None = None,
) -> dict[str, Any]:
    """Run one single or distributed training session."""
    load_environment()
    config = load_pipeline_config(config_path)
    config.update(dict(overrides or {}))
    state = setup_distributed()
    tracker: MLflowTracker | None = None
    try:
        if state.enabled and torch.cuda.is_available():
            device = torch.device("cuda", state.local_rank)
        else:
            device = get_device(str(config.get("device", "auto")))
        set_seed(int(config.get("seed", 42)))

        data_config = config["data"]
        model_config = dict(config["model"])
        if "dropout" in config:
            model_config["dropout"] = config["dropout"]
        data_dir = str(data_config.get("data_dir", "data"))
        download_dir = data_config.get("download_dir")
        if state.enabled:
            # Rank zero downloads the data before the other workers load it.
            if is_main_process():
                get_fashion_mnist_datasets(data_dir, download_dir=download_dir)
            barrier()

        train_loader, validation_loader, _, _ = create_dataloaders(
            data_dir=data_dir,
            batch_size=int(config.get("batch_size", 128)),
            download_dir=download_dir,
            num_workers=int(data_config.get("num_workers", 4)),
            pin_memory=bool(data_config.get("pin_memory", device.type == "cuda")),
            validation_split=float(data_config.get("validation_split", 0.1)),
            seed=int(config.get("seed", 42)),
        )
        model = build_model(model_config).to(device)
        model = wrap_distributed(model, device, state)
        optimizer_name = str(config.get("optimizer", "adamw")).lower()
        optimizer_classes = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }
        if optimizer_name not in optimizer_classes:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        optimizer = optimizer_classes[optimizer_name](
            model.parameters(),
            lr=float(config.get("learning_rate", 1e-3)),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
        criterion = build_loss(str(config.get("loss", "cross_entropy")))
        output_dir = Path(config.get("output_dir", "outputs"))
        checkpoint_manager = CheckpointManager(
            directory=config.get("checkpoint_dir", output_dir / "checkpoints"),
            monitor=str(config.get("monitor_metric", "val_accuracy")),
            mode=str(config.get("monitor_mode", "max")),
            every_n_epochs=int(config.get("checkpoint_every", 5)),
        )
        tracker = MLflowTracker(
            enabled=bool(config.get("mlflow", {}).get("enabled", True)) and is_main_process(),
            tracking_uri=config.get("mlflow", {}).get("tracking_uri"),
            experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME")
            or str(config.get("mlflow", {}).get("experiment_name", "fashionmnist-cnn")),
            run_name=run_name,
        )
        if is_main_process():
            tracker.start_run()
            tracker.log_params(
                {
                    **{
                        key: value
                        for key, value in config.items()
                        if key not in {"data", "model", "mlflow", "tuning"}
                    },
                    **{f"model.{key}": value for key, value in model_config.items()},
                    **{f"data.{key}": value for key, value in data_config.items()},
                }
            )

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train_loader=train_loader,
            val_loader=validation_loader,
            checkpoint_manager=checkpoint_manager,
            tracker=tracker if is_main_process() else None,
            mixed_precision=bool(config.get("mixed_precision", True)),
            grad_clip_norm=config.get("grad_clip_norm"),
            config=config,
        )
        resume_path = resume or config.get("resume") or config.get("resume_from")
        start_epoch = trainer.resume(str(resume_path)) if resume_path else 0
        result = trainer.fit(epochs=int(config.get("epochs", 20)), start_epoch=start_epoch)
        if is_main_process():
            print(json.dumps(result, indent=2))
        return result
    finally:
        if tracker is not None:
            tracker.end_run()
        cleanup_distributed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the FashionMNIST CNN.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--params-file", default=None)
    args = parser.parse_args()
    overrides: dict[str, Any] = {}
    if args.params_file:
        with Path(args.params_file).open("r", encoding="utf-8") as handle:
            overrides.update(json.load(handle))
    run_training(args.config, overrides=overrides, resume=args.resume)


if __name__ == "__main__":
    main()
