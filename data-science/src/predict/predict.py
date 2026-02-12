import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from utils import clean_text, predict_text
import time
import yaml
import mlflow
from azure.identity import DefaultAzureCredential
import argparse
import json

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    '''Parse input arguments'''

    parser = argparse.ArgumentParser("BertPredictModule")
    parser.add_argument("--input_data", type=str, help="Path to input data")
    parser.add_argument("--prep_input", type=str, help="Path to output of prep step")
    parser.add_argument("--train_input", type=str, help="Path to output of train step")
    parser.add_argument("--config_path", type=str, help="Output of prep step")
    parser.add_argument("--predict_output", type=str, help="Path of output model")

    args = parser.parse_args()

    return args

def main(args):
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    BASE_MODEL = "distilbert-base-uncased"
    ADAPTER_DIR = "classification_lora-adapter"

    # =========================
    # Load label mapping
    # =========================
    with open(args.prep_input+"/"+"label_mapping.json") as f:
        label_mapping = json.load(f)

    label2id = {k: int(v) for k, v in label_mapping["label2id"].items()}
    id2label = {int(k): v for k, v in label_mapping["id2label"].items()}

    # Detect label type (int or str)
    sample_label = list(id2label.values())[0]
    label_is_int = isinstance(sample_label, int)

    print(f"Detected label type: {'int' if label_is_int else 'str'}")

    # =========================
    # Load test data
    # =========================
    test_df = pd.read_csv(args.prep_input+"/"+"test.csv")
    test_df['Cleaned_Text'] = test_df['text'].apply(clean_text)
    
    # =========================
    # Load tokenizer and base model
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(id2label)
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, args.train_input+"/"+ADAPTER_DIR)
    model.to(DEVICE)
    model.eval()

    # =========================
    # Predict all rows
    # =========================
    pred_labels = []
    confidences = []
    start_time = time.time()

    for text in test_df['Cleaned_Text']:
        label, conf = predict_text(text, model, tokenizer, id2label, label_is_int)
        pred_labels.append(label)
        confidences.append(conf)

    end_time = time.time()
    print(f"Inference done for {len(test_df)} rows in {end_time - start_time:.2f} sec")

    # =========================
    # Save results
    # =========================
    test_df['predicted_label'] = pred_labels
    test_df['confidence'] = confidences
    test_df.to_csv(args.predict_output+"/"+"test_predictions_with_labels.csv", index=False)
    print("Predictions saved to 'test_predictions_with_labels.csv'")


if __name__ == "__main__":
    

    with mlflow.start_run() as run:
        # mlflow.start_run()

        # ---------- Parse Arguments ----------- #
        # -------------------------------------- #

        args = parse_args()

        lines = [
            # f"Predict dataset input path: {args.input_data}",
            f"train_input: {args.train_input}",
            f"Config Path: {args.config_path}",
            f"prep_input: {args.prep_input}",
            f"predict_output: {args.predict_output}",
            # f"min_samples_leaf: {args.min_samples_leaf}",
            # f"min_samples_split: {args.min_samples_split}"
        ]

        for line in lines:
            print(line)

        
        main(args)

        # mlflow.end_run()
