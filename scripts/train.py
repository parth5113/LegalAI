"""Training script for the multi-label legal classifier."""

import argparse
import logging
import yaml
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import f1_score, classification_report
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class FIRDataset(Dataset):
    """Dataset for FIR text classification."""

    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.FloatTensor(self.labels[idx]),
        }


class FocalLoss(torch.nn.Module):
    """Focal loss for handling class imbalance."""

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        pt = torch.exp(-bce)
        focal_loss = ((1 - pt) ** self.gamma) * bce

        if self.alpha is not None:
            focal_loss = self.alpha * focal_loss

        return focal_loss.mean()


def load_data(config):
    """Load and preprocess training data."""
    data_cfg = config["data"]

    train_df = pd.read_csv(data_cfg["train_path"])
    val_df = pd.read_csv(data_cfg["val_path"])

    num_labels = config["model"]["num_labels"]
    label_col = data_cfg["label_column"]
    sep = data_cfg["label_separator"]

    def encode_labels(series):
        labels = []
        for item in series:
            vec = np.zeros(num_labels)
            if pd.notna(item):
                for idx in str(item).split(sep):
                    idx = idx.strip()
                    if idx.isdigit() and int(idx) < num_labels:
                        vec[int(idx)] = 1.0
            labels.append(vec)
        return labels

    train_texts = train_df[data_cfg["text_column"]].tolist()
    train_labels = encode_labels(train_df[label_col])
    val_texts = val_df[data_cfg["text_column"]].tolist()
    val_labels = encode_labels(val_df[label_col])

    return train_texts, train_labels, val_texts, val_labels


def evaluate(model, dataloader, device, threshold=0.5):
    """Evaluate model on a dataset."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()
            preds = (probs >= threshold).astype(int)

            all_preds.append(preds)
            all_labels.append(labels.numpy())

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average="micro", zero_division=0)

    return {"macro_f1": macro_f1, "micro_f1": micro_f1}


def train(config_path: str):
    """Main training loop."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]
    train_cfg = config["training"]
    output_cfg = config["output"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        model_cfg["name"],
        num_labels=model_cfg["num_labels"],
        problem_type="multi_label_classification",
    ).to(device)

    # Load data
    train_texts, train_labels, val_texts, val_labels = load_data(config)
    logger.info(f"Train: {len(train_texts)}, Val: {len(val_texts)}")

    train_dataset = FIRDataset(train_texts, train_labels, tokenizer, model_cfg["max_seq_length"])
    val_dataset = FIRDataset(val_texts, val_labels, tokenizer, model_cfg["max_seq_length"])

    train_loader = DataLoader(train_dataset, batch_size=train_cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg["batch_size"])

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    total_steps = len(train_loader) * train_cfg["epochs"]
    warmup_steps = int(total_steps * train_cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Loss function
    criterion = FocalLoss(gamma=train_cfg.get("focal_loss_gamma", 2.0))

    # Training
    best_f1 = 0.0
    os.makedirs(output_cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(output_cfg["best_model_dir"], exist_ok=True)

    for epoch in range(train_cfg["epochs"]):
        model.train()
        total_loss = 0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

            loss.backward()

            if (step + 1) % train_cfg.get("gradient_accumulation_steps", 1) == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Evaluate
        metrics = evaluate(model, val_loader, device)
        logger.info(
            f"Epoch {epoch+1}/{train_cfg['epochs']} | "
            f"Loss: {avg_loss:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f} | "
            f"Micro-F1: {metrics['micro_f1']:.4f}"
        )

        # Save best model
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), os.path.join(output_cfg["best_model_dir"], "best_model.pt"))
            logger.info(f"  ✓ New best model saved (F1={best_f1:.4f})")

        # Save checkpoint
        torch.save(
            {"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()},
            os.path.join(output_cfg["checkpoint_dir"], f"checkpoint_epoch_{epoch+1}.pt"),
        )

    logger.info(f"Training complete. Best Macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_config.yaml")
    args = parser.parse_args()
    train(args.config)
