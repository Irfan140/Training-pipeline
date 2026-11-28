# Kaggle Image Classification Pipeline

A modular PyTorch CNN pipeline for image classification. It downloads or reads a Kaggle image dataset, tunes hyperparameters with Optuna, trains a model, saves checkpoints, and logs runs to local MLflow or DagsHub.

The current configuration uses [`imsparsh/flowers-dataset`](https://www.kaggle.com/datasets/imsparsh/flowers-dataset). Change the Kaggle ID in `configs/data.yaml` to use another compatible dataset.

## GPU and training modes

`device: auto` uses one available GPU for regular training. It does not start multiple GPU processes automatically.

| Command | GPU use | What it does |
| --- | --- | --- |
| `python train.py` | One GPU if available | Runs once with the configured hyperparameters |
| `python tune.py` | One GPU if available | Runs 20 Optuna trials, then final training with the best parameters |
| `torchrun --nproc_per_node=2 train.py` | Two GPUs | Runs DDP when two CUDA GPUs are available |

**Recommended workflow:** run `tune.py` on one Kaggle GPU. It performs the configured 20 trials, five epochs per trial, then trains the final model for 20 epochs with the best parameters. This is the command in the current Kaggle notebook.

The code supports DDP, but a normal `python train.py` command uses one GPU. `tune.py` is intentionally single-process and must not be launched with `torchrun`. Use DDP only for final training when two GPUs are available and you want to distribute that run.

## Dataset format

The loader expects labeled images arranged in class folders:

```text
dataset/
  train/
    class_a/*.jpg
    class_b/*.jpg
  validation/       # optional, labeled class folders
    class_a/*.jpg
    class_b/*.jpg
  test/              # optional, labeled class folders
    class_a/*.jpg
    class_b/*.jpg
```

Recognized split names include `training`, `train_set`, `training_set`, `valid`, `val`, `validation_set`, `test_set`, and `testing`. Missing labeled validation or test splits are made deterministically from labeled images. The current flowers dataset has an unlabeled `test/` folder, so reported test metrics come from a holdout of its labeled training images.

## Configuration and credentials

- `configs/data.yaml`: Kaggle dataset ID, data paths, image size, split fractions, and loader settings.
- `configs/model.yaml`: CNN channel widths and dropout.
- `configs/train.yaml`: epochs, optimizer, batch size, learning rate, checkpoint paths, MLflow, and Optuna ranges.

For local use, copy `.env.example` to `.env`. Keep real credentials in `.env` only; never commit them.

```powershell
Copy-Item .env.example .env
```

`KAGGLE_API_TOKEN` is needed when downloading data through the Kaggle API. An attached Kaggle dataset input does not require that token at notebook runtime.

For DagsHub, use the MLflow URL shown in the DagsHub repository's **Remote** settings:

```dotenv
MLFLOW_TRACKING_URI=https://dagshub.com/<DAGSHUB_USERNAME>/<DAGSHUB_REPO>.mlflow
MLFLOW_TRACKING_USERNAME=<DAGSHUB_USERNAME>
MLFLOW_TRACKING_PASSWORD=<DAGSHUB_ACCESS_TOKEN>
MLFLOW_EXPERIMENT_NAME=kaggle-image-cnn
```

The DagsHub token needs write access to the repository. In Kaggle, store it as a Kaggle Secret named `DAGSHUB_TOKEN`; the notebook retrieves it before training.

## Run on Kaggle

The notebook clones this GitHub repository, installs dependencies, configures DagsHub, then runs Optuna and final training. Kaggle must be able to clone the GitHub repo; make it public or set up GitHub authentication separately.

### Option A: Kaggle CLI upload

1. Install and authenticate the Kaggle CLI on your computer with `kaggle auth login` or `KAGGLE_API_TOKEN`.
2. Check `kaggle/kernel-metadata.json`. It currently enables GPU and internet and attaches `imsparsh/flowers-dataset`. Update the Kaggle kernel `id` for your account and `dataset_sources` if you change the dataset.
3. From the project root, upload without starting the run:

   ```powershell
   kaggle kernels push -p .\kaggle --no-run
   ```

4. Open the uploaded notebook on Kaggle, attach `DAGSHUB_TOKEN` under **Add-ons → Secrets**, then run it.

The CLI uses `kernel-metadata.json` for GPU, internet, and dataset settings. Kaggle Secrets are configured in the website, not in the metadata file. If Windows Application Control blocks `kaggle.exe`, use Option B or ask your administrator to allow the CLI.

### Option B: Kaggle website import

1. Open the Kaggle Notebook editor and select **File → Import Notebook**.
2. Import `kaggle/kaggle_train.ipynb` from your computer.
3. In notebook settings, enable **GPU** and **Internet**, and attach `imsparsh/flowers-dataset` as an input. Importing the `.ipynb` does not apply the separate `kernel-metadata.json` settings.
4. Under **Add-ons → Secrets**, add and attach `DAGSHUB_TOKEN` with your DagsHub access token.
5. Confirm the GitHub clone URL and DagsHub username/repository in the notebook match your accounts, then choose **Run All**.

The notebook's training cell runs:

```python
!python training-pipeline/tune.py --config training-pipeline/configs/train.yaml
```

The next cell evaluates the best checkpoint on the labeled holdout split:

```python
!python training-pipeline/evaluate.py --config training-pipeline/configs/train.yaml --checkpoint /kaggle/working/outputs/checkpoints/best.pth
```

For a single fixed-parameter run, use this command instead:

```python
!python training-pipeline/train.py --config training-pipeline/configs/train.yaml
```

Kaggle writes checkpoints to `/kaggle/working/outputs/checkpoints`. The best checkpoint is also logged as an MLflow artifact. View remote runs in the DagsHub repository's **Experiments** tab or MLflow UI.

## Local commands

Run from the project root.

### Train once

```bash
python train.py --config configs/train.yaml
```

### Tune and train with the best parameters

```bash
python tune.py --config configs/train.yaml
```

The defaults are 20 trials, five epochs per trial, and then a 20-epoch final run. Best parameters are saved to `experiments/best_params.json`. Add `--skip-final-training` to stop after tuning.

### DDP on two GPUs

```bash
torchrun --nproc_per_node=2 train.py --config configs/train.yaml
```

The equivalent helper is `bash scripts/run_distributed.sh --config configs/train.yaml`. DDP uses `DistributedSampler`; only rank 0 logs to MLflow and saves checkpoints.

To tune on one GPU, then run final training with DDP on two GPUs:

```bash
python tune.py --config configs/train.yaml --skip-final-training && torchrun --nproc_per_node=2 train.py --config configs/train.yaml --params-file experiments/best_params.json
```

### Evaluate a checkpoint

```bash
python evaluate.py --config configs/train.yaml --checkpoint outputs/checkpoints/best.pth
```

Evaluation reports accuracy, precision, recall, F1, and loss.

## Checkpoints and MLflow

Checkpoints are saved under `outputs/checkpoints/`:

- `last.pth` after each epoch
- `best.pth` when the monitored validation metric improves
- `checkpoint_epoch_N.pth` every five epochs

Local MLflow metadata is in `experiments/mlflow.db`; artifacts are in `experiments/mlruns`. Set `MLFLOW_TRACKING_URI` to the DagsHub URL for future remote runs. The tracker logs parameters, per-epoch metrics, and the best checkpoint. Existing local runs stay local unless migrated or rerun against DagsHub.

## Optional local Docker run

```powershell
docker build -f Dockerfile.train -t training-pipeline .
$projectPath = (Get-Location).Path.Replace('\', '/')
docker run --rm --shm-size=1g --env-file .env `
  --mount "type=bind,source=$projectPath/data,target=/app/data" `
  --mount "type=bind,source=$projectPath/outputs,target=/app/outputs" `
  --mount "type=bind,source=$projectPath/experiments,target=/app/experiments" `
  training-pipeline
```

Omit `--gpus all` on a machine without Docker GPU support; `device: auto` falls back to CPU. The shared-memory setting supports the configured data-loader workers.
