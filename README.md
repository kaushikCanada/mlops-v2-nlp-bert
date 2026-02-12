# MLOps v2 BERT Text Classification Pipeline

This repository contains an MLOps pipeline for training and deploying BERT text classification models with LoRA fine-tuning using Azure Machine Learning. The pipeline performs data prep, model training, and prediction without model registration - models are used on-the-fly from storage paths.

## Project Structure

```
mlops-v2-nlp-bert/
├── .github/
│   └── workflows/
│       ├── deploy-pipeline-dev.yml
│       ├── deploy-pipeline-uat.yml
│       └── deploy-pipeline-prod.yml
├── config/
│   ├── config-dev.yml.example
│   ├── config-uat.yml.example
│   └── config-prod.yml.example
├── data-science/
│   └── src/
│       ├── prep/          # Data prep component (clean, split, label mapping)
│       ├── train/         # BERT + LoRA training component
│       └── predict/       # Prediction component
├── mlops/
│   └── azureml/
│       └── train/
│           ├── prep.yaml
│           ├── train.yaml
│           ├── predict.yaml
│           ├── pipeline.yaml
│           ├── submit_pipeline.py
│           ├── deploy_endpoint.py
│           ├── invoke_endpoint.py
│           └── cleanup_endpoint.py
├── docs/
│   └── DEPLOY_README.md
└── README.md
```

## Getting Started

### Prerequisites

1. **Azure ML Workspace**: An existing Azure Machine Learning workspace
2. **Compute Clusters**:
   - CPU compute cluster (for data prep)
   - GPU compute cluster (for training and prediction)
3. **Environment**: A registered Azure ML NLP environment (e.g., `aml-nlp-deep-env:1` or `acft-hf-nlp-gpu/105`)
4. **Data**: CSV file with `Text` and `Label` columns
5. **Config YAML**: Model and training config (see Data Format section)

### Configuration

Copy the example config and edit for your environment:

```bash
cp config/config-dev.yml.example config/config-dev.yml
# Edit config/config-dev.yml with your subscription, workspace, compute, etc.
```

```yaml
subscription_id: "YOUR_SUBSCRIPTION_ID"
resource_group: "YOUR_RESOURCE_GROUP"
workspace_name: "YOUR_WORKSPACE_NAME"
cpu_compute_name: "cpu-cluster"
gpu_compute_name: "gpu-cluster"
default_datastore: "workspaceblobstore"
environment_name: "aml-nlp-deep-env:1"  # Format: name:version
```

## Usage

### Submit Pipeline (Direct)

```bash
python mlops/azureml/train/submit_pipeline.py \
  --env dev \
  --input_data azureml://subscriptions/<sub_id>/resourcegroups/<rg>/workspaces/<ws>/datastores/workspaceblobstore/paths/<path>/cancer_data.csv \
  --config_path azureml://subscriptions/<sub_id>/resourcegroups/<rg>/workspaces/<ws>/datastores/workspaceblobstore/paths/<path>/config_bert.yaml \
  --experiment_name bert_train
```

### Deploy Batch Endpoint

```bash
python mlops/azureml/train/deploy_endpoint.py --env dev
```

### Invoke Endpoint (Run Training)

```bash
python mlops/azureml/train/invoke_endpoint.py \
  --env dev \
  --input_data "azureml://subscriptions/.../paths/.../cancer_data.csv" \
  --config_path "azureml://subscriptions/.../paths/.../config_bert.yaml"
```

### Cleanup

```bash
python mlops/azureml/train/cleanup_endpoint.py --env dev
# Optionally delete the pipeline component:
python mlops/azureml/train/cleanup_endpoint.py --env dev --delete-component
```

## Pipeline Components

### 1. Prep Component (`prep.yaml`)
- Cleans text, stratified split, label mapping
- **Inputs**: `input_data` (uri_file - single CSV), `config_path` (uri_file)
- **Outputs**: `prep_output` (train/val/test CSVs, label_mapping.json)
- **Compute**: CPU cluster

### 2. Train Component (`train.yaml`)
- BERT + LoRA fine-tuning with class-weighted loss
- **Inputs**: `prep_input`, `config_path`
- **Outputs**: `model_output` (LoRA adapter, plots, confusion matrix)
- **Compute**: GPU cluster

### 3. Predict Component (`predict.yaml`)
- Inference on test set
- **Inputs**: `input_data`, `prep_input`, `train_input`, `config_path`
- **Outputs**: `predict_output` (test_predictions_with_labels.csv)
- **Compute**: GPU cluster

## Data Format

### Input CSV
- Columns: `Text`, `Label`
- Prep expects and cleans the `Text` column, builds label mapping from `Label`

### Config YAML
```yaml
paths:
  train_csv: "train.csv"
  val_csv: "val.csv"
  output_dir: "./outputs"
  logging_dir: "./logs"

model:
  checkpoint: "distilbert-base-uncased"
  max_seq_length: 512

lora:
  task_type: "SEQ_CLS"
  r: 8
  alpha: 16
  dropout: 0.1
  target_modules: ["q_lin", "v_lin"]

training:
  learning_rate: 2e-5
  per_device_train_batch_size: 16
  per_device_eval_batch_size: 16
  num_train_epochs: 3
  weight_decay: 0.01
  evaluation_strategy: "epoch"
  logging_steps: 50
  save_strategy: "epoch"
```

## GitHub Actions

Workflows are available for dev, UAT, and prod. Configure GitHub Secrets (see docs/DEPLOY_README.md) and run manually with optional `input_data` and `config_path` to deploy and optionally run the pipeline.

## Authentication

- **Local**: `az login` + `DefaultAzureCredential`
- **GitHub Actions**: `AZURE_CREDENTIALS` secret (service principal JSON) + environment-specific secrets (`DEV_*`, `UAT_*`, `PROD_*`)

See [docs/DEPLOY_README.md](docs/DEPLOY_README.md) for detailed deploy, invoke, and cleanup instructions.
