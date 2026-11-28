"""Optuna objective for single-GPU FashionMNIST tuning."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from src.data.dataloader import create_dataloaders
from src.models.cnn import build_model
from src.tracking.mlflow_utils import MLflowTracker
from src.training.loss import build_loss
from src.training.trainer import Trainer
from src.utils.seed import set_seed


def objective(trial: Any, config: Mapping[str, Any]) -> float:
    """Train one trial and return its final test accuracy."""
    tuning_config = dict(config.get("tuning", {}))
    data_config = dict(config["data"])
    model_config = dict(config["model"])
    learning_rate = trial.suggest_float(
        "learning_rate",
        float(tuning_config.get("learning_rate_min", 1e-4)),
        float(tuning_config.get("learning_rate_max", 1e-2)),
        log=True,
    )
    batch_size = trial.suggest_categorical(
        "batch_size", list(tuning_config.get("batch_sizes", [32, 64, 128]))
    )
    dropout = trial.suggest_float(
        "dropout",
        float(tuning_config.get("dropout_min", 0.1)),
        float(tuning_config.get("dropout_max", 0.5)),
    )
    weight_decay = trial.suggest_float(
        "weight_decay",
        float(tuning_config.get("weight_decay_min", 1e-6)),
        float(tuning_config.get("weight_decay_max", 1e-3)),
        log=True,
    )

    set_seed(int(config.get("seed", 42)) + int(trial.number))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, _, _ = create_dataloaders(
        data_dir=str(data_config.get("data_dir", "data")),
        batch_size=int(batch_size),
        download_dir=data_config.get("download_dir"),
        num_workers=int(data_config.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
        distributed=False,
        validation_split=float(data_config.get("validation_split", 0.1)),
        seed=int(config.get("seed", 42)),
    )
    model_config["dropout"] = dropout
    model = build_model(model_config).to(device)
    optimizer_name = str(config.get("optimizer", "adamw")).lower()
    optimizer_classes = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if optimizer_name not in optimizer_classes:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = optimizer_classes[optimizer_name](
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    tracker_config = dict(config.get("mlflow", {}))
    tracker = MLflowTracker(
        enabled=bool(tracker_config.get("enabled", True)),
        tracking_uri=tracker_config.get("tracking_uri"),
        experiment_name=f"{tracker_config.get('experiment_name', 'fashionmnist-cnn')}-tuning",
        run_name=f"trial-{trial.number}",
    )
    with tracker:
        tracker.log_params(
            {
                "trial": trial.number,
                "learning_rate": learning_rate,
                "batch_size": int(batch_size),
                "dropout": dropout,
                "weight_decay": weight_decay,
                "optimizer": optimizer_name,
                "epochs": int(tuning_config.get("epochs", 5)),
                "device": str(device),
            }
        )
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=build_loss(str(config.get("loss", "cross_entropy"))),
            device=device,
            train_loader=train_loader,
            val_loader=validation_loader,
            tracker=tracker,
            mixed_precision=device.type == "cuda"
            and bool(config.get("mixed_precision", True)),
            grad_clip_norm=config.get("grad_clip_norm"),
            config=config,
        )
        result = trainer.fit(epochs=int(tuning_config.get("epochs", 5)))
    return float(result["last_metrics"].get("val_accuracy", 0.0))
