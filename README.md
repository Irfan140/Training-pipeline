# FashionMNIST CNN training pipeline

This project trains a PyTorch CNN on the official FashionMNIST splits: 60,000 training images and 10,000 test images. `torchvision.datasets.FashionMNIST` downloads the files, and `transforms.ToTensor()` converts each image to a tensor. By default, 10% of the official training split is held out for validation; the official test split remains reserved for `evaluate.py`.

## Install and configure

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and copy the template with `Copy-Item .env.example .env`.

Set the paths and model values in `configs/data.yaml`, `configs/model.yaml`, and `configs/train.yaml`. The defaults use `data/`, `outputs/`, and `experiments/mlruns/` inside this repository. MLflow reads `MLFLOW_TRACKING_URI` from `.env`, defaulting to the local experiment store.

## Run

```bash
python train.py
python evaluate.py --checkpoint outputs/checkpoints/best.pth
python tune.py
```

Training saves `last.pth` each epoch, `best.pth` when `val_accuracy` improves, and a `checkpoint_epoch_N.pth` file every five epochs under `outputs/checkpoints/`. Set `resume` in `configs/train.yaml` or pass `--resume path/to/checkpoint.pth` to resume.

`tune.py` runs 20 Optuna trials on one process and one GPU when available, writes the best values to `experiments/best_params.json`, and starts final training with those values. Pass `--skip-final-training` to run tuning without starting that final run.

For two GPU DDP training, run from the repository root:

```bash
torchrun --nproc_per_node=2 train.py --config configs/train.yaml
```

## Kaggle

Set your GitHub repository URL in `kaggle/kaggle_train.ipynb` and your Kaggle username in `kaggle/kernel-metadata.json`. The notebook enables GPU and internet access. Kaggle data uses `/kaggle/input`; if FashionMNIST is not already mounted there, the official download is cached in the writable `/kaggle/working/data` directory. Checkpoints are written to `/kaggle/working/outputs/checkpoints`.

Install the Kaggle CLI and configure the API token file at `~/.kaggle/kaggle.json` (Windows: `%USERPROFILE%\.kaggle\kaggle.json`), then push with:

```bash
kaggle kernels push -p kaggle
```

## Docker

Build and run the training image from the repository root:

```bash
docker login
docker build -f Dockerfile.train -t fashionmnist-training .
docker run --rm --gpus all --env-file .env \
  -v "${PWD}/data:/app/data" \
  -v "${PWD}/outputs:/app/outputs" \
  -v "${PWD}/experiments:/app/experiments" \
  fashionmnist-training
```

Docker Hub login is optional for this public base image. Omit `--gpus all` when running without a supported GPU. A remote MLflow server can be selected with `MLFLOW_TRACKING_URI=http://HOST:5000` and optional tracking username/password variables.

## Utilities

`scripts/download_data.sh` downloads both official splits. `scripts/run_distributed.sh` starts a two process DDP run. `scripts/export_onnx.py` exports a saved CNN checkpoint. Local data, checkpoint files, and MLflow runs are excluded from Git.
