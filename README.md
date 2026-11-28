# Kaggle image classification pipeline

This project downloads an image dataset from Kaggle and trains a PyTorch CNN. To switch datasets, set `kaggle_dataset` in `configs/data.yaml` to the Kaggle page ID in `owner/dataset-slug` form. The data loader discovers class names, image channels, and split folders; the model output layer is sized from the discovered classes.

The supported format is a labeled class-folder layout, for example:

```text
dataset/
  train/
    class_a/*.jpg
    class_b/*.jpg
  validation/              # optional
    class_a/*.jpg
    class_b/*.jpg
  test/                     # optional
    class_a/*.jpg
    class_b/*.jpg
```

Split names `training`, `train_set`, `training_set`, `valid`, `val`, `validation_set`, `test_set`, and `testing` are also recognized. If there are no split folders, the loader makes deterministic train, validation, and test subsets using the configured fractions. Datasets with CSV labels, unlabeled competition test folders, or non-image files need a small dataset adapter; an arbitrary Kaggle archive cannot be inferred from its name alone.

## Install and configure

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and copy the template with `Copy-Item .env.example .env`.

Set only the Kaggle ID in `configs/data.yaml` to select a dataset. Change `image_size` or `image_channels` only if needed. Adjust `configs/model.yaml` for CNN channel widths and dropout, and `configs/train.yaml` for epochs, batch size, optimizer, learning rate, weight decay, checkpoint paths, and MLflow settings.

Kaggle downloads need API access. Locally, use `~/.kaggle/kaggle.json` (Windows: `%USERPROFILE%\.kaggle\kaggle.json`) or set `KAGGLE_API_TOKEN` in `.env`. In Kaggle notebooks, attach the dataset as a notebook input or add a Kaggle Secret named `KAGGLE_API_TOKEN`.

## Run

```bash
python train.py
python evaluate.py --checkpoint outputs/checkpoints/best.pth
python tune.py
```

Training saves `last.pth` each epoch, `best.pth` when validation accuracy improves, and `checkpoint_epoch_N.pth` every five epochs. Checkpoints are under `outputs/checkpoints/`. Set `resume` in `configs/train.yaml` or pass `--resume path/to/checkpoint.pth` to resume.

`tune.py` runs 20 Optuna trials on one process and one GPU when available, writes the winning values to `experiments/best_params.json`, and starts final training with those values. Pass `--skip-final-training` to stop after tuning.

For two GPU DDP training:

```bash
torchrun --nproc_per_node=2 train.py --config configs/train.yaml
```

## Kaggle notebook

Update the repository URL in `kaggle/kaggle_train.ipynb` and your username in `kaggle/kernel-metadata.json`. The notebook metadata enables GPU and internet access. When the Kaggle dataset is attached as an input, the configured path template resolves to `/kaggle/input/<dataset-slug>`; downloads and checkpoints use writable paths under `/kaggle/working/`.

Install and configure the Kaggle CLI, then push from the project root:

```bash
kaggle kernels push -p kaggle
```

## Docker

```bash
docker login
docker build -f Dockerfile.train -t kaggle-image-training .
docker run --rm --gpus all --env-file .env \
  -v "${PWD}/data:/app/data" \
  -v "${PWD}/outputs:/app/outputs" \
  -v "${PWD}/experiments:/app/experiments" \
  kaggle-image-training
```

Docker Hub login is optional for this public base image. Omit `--gpus all` on a machine without a supported GPU. Local MLflow uses SQLite metadata in `experiments/mlflow.db` and stores artifacts in `experiments/mlruns`; a remote MLflow server can be selected with an HTTP(S) `MLFLOW_TRACKING_URI` and optional server credentials.

## Utilities

`scripts/download_data.sh` downloads the configured Kaggle dataset. `scripts/run_distributed.sh` starts a two process DDP run. `scripts/export_onnx.py` exports a trained checkpoint. Data, model outputs, and MLflow runs stay in the configured project directories.
