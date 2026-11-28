"""Export a trained FashionMNIST CNN checkpoint to ONNX."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cnn import build_model
from src.training.checkpoint import load_model_checkpoint
from src.utils.config import load_pipeline_config
from src.utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a CNN checkpoint to ONNX.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    device = get_device(str(config.get("device", "auto")))
    model = build_model(config["model"]).to(device)
    checkpoint_dir = config.get(
        "checkpoint_dir", Path(config.get("output_dir", "outputs")) / "checkpoints"
    )
    checkpoint_path = args.checkpoint or Path(checkpoint_dir) / "best.pth"
    load_model_checkpoint(checkpoint_path, model, device=device)
    model.eval()
    output_path = (
        Path(args.output)
        if args.output
        else Path(config.get("output_dir", "outputs")) / "fashionmnist_cnn.onnx"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, int(config["model"].get("in_channels", 1)), 28, 28, device=device)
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
