"""
Fine-tune DistilBERT for phishing email classification.

Usage:
    python train.py --data datasets/emails.csv --output distilbert_model/

Dataset CSV format:
    text,label
    "Your account has been suspended...",1
    "Meeting notes from today...",0
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 512


def tokenize(examples: dict, tokenizer) -> dict:
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="binary"),
    }


def train(data_path: str, output_dir: str) -> None:
    df = pd.read_csv(data_path)
    assert "text" in df.columns and "label" in df.columns

    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].str[:2000]  # Truncate very long emails

    logger.info("Dataset: %d samples, %.1f%% phishing", len(df), df["label"].mean() * 100)

    # Train/val split
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)

    train_dataset = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)

    train_dataset = train_dataset.map(lambda x: tokenize(x, tokenizer), batched=True)
    val_dataset = val_dataset.map(lambda x: tokenize(x, tokenizer), batched=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=2e-5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Save final model and tokenizer
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    logger.info("Model saved to %s", output)

    # Final evaluation
    results = trainer.evaluate()
    logger.info("Final eval: accuracy=%.4f, f1=%.4f", results["eval_accuracy"], results["eval_f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for phishing email detection")
    parser.add_argument("--data", default="datasets/emails.csv", help="Path to training CSV")
    parser.add_argument("--output", default="distilbert_model/", help="Output directory")
    args = parser.parse_args()
    train(args.data, args.output)
