"""Export a configured image-classification checkpoint to ONNX."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import get_image_datasets
from src.models.cnn import build_model
from src.tracking.mlflow_utils import load_environment
from src.training.checkpoint import load_model_checkpoint
from src.utils.config import load_pipeline_config
from src.utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a CNN checkpoint to ONNX.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    load_environment()
    config = load_pipeline_config(args.config)
    dataset = get_image_datasets(config["data"], seed=int(config.get("seed", 42)))
    model_config = dict(config["model"])
    model_config["in_channels"] = dataset.in_channels
    model_config["num_classes"] = dataset.num_classes
    device = get_device(str(config.get("device", "auto")))
    model = build_model(model_config).to(device)
    checkpoint_dir = config.get(
        "checkpoint_dir", Path(config.get("output_dir", "outputs")) / "checkpoints"
    )
    checkpoint_path = args.checkpoint or Path(checkpoint_dir) / "best.pth"
    checkpoint = load_model_checkpoint(checkpoint_path, model, device=device)
    saved_classes = checkpoint.get("config", {}).get("class_names")
    if saved_classes and tuple(saved_classes) != dataset.class_names:
        raise ValueError("Checkpoint class folders do not match the current Kaggle dataset.")

    model.eval()
    output_path = (
        Path(args.output)
        if args.output
        else Path(config.get("output_dir", "outputs")) / "image_classifier.onnx"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_size = config["data"].get("image_size", 128)
    if isinstance(image_size, int):
        image_height = image_width = image_size
    else:
        image_height, image_width = (int(value) for value in image_size)
    sample = torch.zeros(
        1, dataset.in_channels, image_height, image_width, device=device
    )
    torch.onnx.export(
        model,
        sample,
        str(output_path),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Exported {output_path}")


if __name__ == "__main__":
    main()
