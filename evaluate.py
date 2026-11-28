"""Evaluate a saved FashionMNIST checkpoint on the official test split."""

import argparse
import json

from src.data.dataloader import create_dataloaders
from src.evaluation.evaluate import evaluate_model
from src.models.cnn import build_model
from src.tracking.mlflow_utils import load_environment
from src.training.checkpoint import load_model_checkpoint
from src.training.loss import build_loss
from src.utils.config import load_pipeline_config
from src.utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a FashionMNIST checkpoint.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    load_environment()
    config = load_pipeline_config(args.config)
    device = get_device(str(config.get("device", "auto")))
    data_config = config["data"]
    model_config = config["model"]
    _, _, test_loader, _ = create_dataloaders(
        data_dir=str(data_config.get("data_dir", "data")),
        batch_size=int(config.get("batch_size", 128)),
        download_dir=data_config.get("download_dir"),
        num_workers=int(data_config.get("num_workers", 4)),
        pin_memory=bool(data_config.get("pin_memory", device.type == "cuda")),
        distributed=False,
        validation_split=float(data_config.get("validation_split", 0.1)),
        seed=int(config.get("seed", 42)),
    )
    model = build_model(model_config).to(device)
    checkpoint_path = args.checkpoint or f"{config.get('checkpoint_dir', 'outputs/checkpoints')}/best.pth"
    load_model_checkpoint(checkpoint_path, model, device=device)
    metrics = evaluate_model(
        model,
        test_loader,
        device,
        criterion=build_loss(str(config.get("loss", "cross_entropy"))),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
