#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
from src.data.dataset import get_fashion_mnist_datasets
from src.utils.config import load_pipeline_config

config = load_pipeline_config("configs/train.yaml")
data_config = config["data"]
train_dataset, test_dataset = get_fashion_mnist_datasets(
    data_config["data_dir"],
    download_dir=data_config.get("download_dir"),
)
print(f"FashionMNIST ready: {len(train_dataset)} train, {len(test_dataset)} test")
PY
