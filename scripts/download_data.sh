#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
from src.data.dataset import get_image_datasets
from src.tracking.mlflow_utils import load_environment
from src.utils.config import load_pipeline_config

load_environment()
config = load_pipeline_config("configs/train.yaml")
splits = get_image_datasets(config["data"], seed=int(config.get("seed", 42)))
print(
    f"Dataset ready: {len(splits.train)} train, "
    f"{len(splits.validation)} validation, {len(splits.test)} test"
)
print(f"Classes: {', '.join(splits.class_names)}")
PY
