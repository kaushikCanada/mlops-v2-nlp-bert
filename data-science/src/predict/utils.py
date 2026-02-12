import re
import pandas as pd
import torch
import torch.nn.functional as F
import time

# =========================
# Functions
# =========================
def predict_text(text, model, tokenizer, id2label, label_is_int, MAX_SEQ_LENGTH=512, DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LENGTH,
        return_tensors="pt"
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=1)
        pred_class_id = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class_id].item()
    
    # Convert prediction to string or int depending on mapping
    pred_label = id2label[pred_class_id]
    if label_is_int:  # ensure numeric output if mapping is int
        pred_label = int(pred_label)

    return pred_label, confidence

def clean_text(text: str) -> str:
    """
    Cleans text by removing HTML tags, non-alphanumeric characters,
    extra spaces/newlines, and trims whitespace.
    """
    if pd.isnull(text):
        return ""
    # Remove HTML/XML-like tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove non-alphanumeric characters (except punctuation and space)
    text = re.sub(r"[^a-zA-Z0-9.,;:()'\"!?% \n]", " ", text)
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)
    # Strip leading/trailing whitespace
    return text.strip()
