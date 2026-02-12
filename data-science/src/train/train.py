import argparse

# =========================
# Core imports
# =========================
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import yaml
from utils import (
    tokenize_function,
    get_class_weights,
    compute_metrics,
    WeightedTrainer,
    MetricsCallback,
    plot_training_curves,
    plot_confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments
from peft import get_peft_model, LoraConfig
from datasets import Dataset

import mlflow
# from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

# ml_client = MLClient.from_config(credential=DefaultAzureCredential())
# mlflow.autolog(log_models=True,
#                log_input_examples=False,
#                log_model_signatures=False,
#                log_datasets=False,
#                 )


def parse_args():
    '''Parse input arguments'''

    parser = argparse.ArgumentParser("BertTrainingModule")
    parser.add_argument("--prep_input", type=str, help="Path to output of prep step")
    parser.add_argument("--config_path", type=str, help="Output of prep step")
    parser.add_argument("--model_output", type=str, help="Path of output model")

    args = parser.parse_args()

    return args

def main(args):

    # =========================
    # Load config and label mapping
    # =========================
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)
    
    with open(args.prep_input+"/"+"label_mapping.json") as f:
        label_mapping = json.load(f)
    
    label2id = {k: int(v) for k, v in label_mapping["label2id"].items()}
    id2label = {int(k): v for k, v in label_mapping["id2label"].items()}
    num_labels = len(label2id)

    print("Label2ID:", label2id)
    print("ID2Label:", id2label)

    # =========================
    # Load datasets
    # =========================
    train_df = pd.read_csv(args.prep_input+"/"+config["paths"]["train_csv"])
    val_df = pd.read_csv(args.prep_input+"/"+config["paths"]["val_csv"])

    # Ensure labels are consistent with label_mapping
    if train_df["label"].dtype == object:  # String labels → convert to numeric IDs
        print("Detected string labels. Converting to numeric IDs using label_mapping...")
        train_df["label"] = train_df["label"].map(label2id)
        val_df["label"] = val_df["label"].map(label2id)
    else:  # Already numeric labels
        print("Detected numeric labels. Ensuring mapping consistency...")
        train_df["label"] = train_df["label"].astype(int)
        val_df["label"] = val_df["label"].astype(int)

        # Validate labels
        invalid_labels = set(train_df["label"].unique()) - set(id2label.keys())
        if invalid_labels:
            raise ValueError(f"Unexpected labels found in train set: {invalid_labels}")
        invalid_labels_val = set(val_df["label"].unique()) - set(id2label.keys())
        if invalid_labels_val:
            raise ValueError(f"Unexpected labels found in val set: {invalid_labels_val}")

    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    # =========================
    # Compute class weights
    # =========================
    class_weights, classes = get_class_weights(train_df)
    print("Class Weights:", class_weights)

    # =========================
    # Load base model
    # =========================
    model_checkpoint = config["model"]["checkpoint"]
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    )

    # =========================
    # Apply LoRA
    # =========================
    peft_config = LoraConfig(
        task_type=config["lora"]["task_type"],
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        target_modules=config["lora"]["target_modules"]
    )
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()

    # =========================
    # Tokenization
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    tokenized_train = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer, config["model"]["max_seq_length"]),
        batched=True
    )
    tokenized_val = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer, config["model"]["max_seq_length"]),
        batched=True
    )


    # =========================
    # Training args
    # =========================
    training_args = TrainingArguments(
        output_dir=config["paths"]["output_dir"],
        learning_rate=config["training"]["learning_rate"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],
        num_train_epochs=config["training"]["num_train_epochs"],
        weight_decay=config["training"]["weight_decay"],
        do_train=True,
        do_eval=True,
        eval_strategy=config["training"]["evaluation_strategy"],
        logging_dir=config["paths"]["logging_dir"],
        logging_steps=config["training"]["logging_steps"],
        save_strategy=config["training"]["save_strategy"]
    )

    # =========================
    # Callback to store metrics
    # =========================
    metrics_callback = MetricsCallback()

    # =========================
    # Trainer
    # =========================
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=None,
        callbacks=[metrics_callback]
    )

    # =========================
    # Train
    # =========================
    trainer.train()

    # =========================
    # Save LoRA adapter
    # =========================
    adapter_output_dir = "classification_lora-adapter"
    model.save_pretrained(args.model_output+"/"+ adapter_output_dir)
    print(f"LoRA adapter saved to: {args.model_output}/{adapter_output_dir}")

    # =========================
    # Plot training curves
    # =========================
    save_path = args.model_output + "/"
    fig_loss, fig_acc = plot_training_curves(metrics_callback, save_path)

    # =========================
    # Evaluate and plot confusion matrix
    # =========================
    predictions = trainer.predict(tokenized_val)
    y_true = predictions.label_ids
    y_pred = predictions.predictions.argmax(-1)

    # Convert numeric IDs → original string labels
    y_true_labels = [id2label[i] for i in y_true]
    y_pred_labels = [id2label[i] for i in y_pred]

    # Dynamically choose averaging
    if num_labels == 2:
        avg_type = "binary"
    else:
        avg_type = "weighted"

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=avg_type
    )
    val_accuracy = accuracy_score(y_true, y_pred)

    fig_cm = plot_confusion_matrix(
        y_true_labels,
        y_pred_labels,
        class_names=list(id2label.values()),
        precision=precision,
        recall=recall,
        f1=f1,
        save_path=save_path
    )

    # =========================
    # Log to MLflow
    # =========================
    mlflow.log_metrics({
        "val_precision": float(precision),
        "val_recall": float(recall),
        "val_f1": float(f1),
        "val_accuracy": float(val_accuracy),
    })
    mlflow.log_figure(fig_loss, "loss_plot.html")
    mlflow.log_figure(fig_acc, "acc_plot.html")
    mlflow.log_figure(fig_cm, "confusion_matrix.html")


if __name__ == "__main__":
    

    with mlflow.start_run() as run:
        # mlflow.start_run()

        # ---------- Parse Arguments ----------- #
        # -------------------------------------- #

        args = parse_args()

        lines = [
            # f"Train dataset input path: {args.train_data}",
            f"Model output path: {args.model_output}",
            f"Config Path: {args.config_path}",
            f"prep_input: {args.prep_input}",
            # f"max_depth: {args.regressor__max_depth}",
            # f"max_features: {args.regressor__max_features}",
            # f"min_samples_leaf: {args.regressor__min_samples_leaf}",
            # f"min_samples_split: {args.regressor__min_samples_split}"
        ]

        for line in lines:
            print(line)

        
        main(args)
        

        # mlflow.end_run()
