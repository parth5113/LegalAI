"""Evaluation script for the legal classifier."""

import argparse
import logging
import yaml
import numpy as np
import torch
import pandas as pd
from sklearn.metrics import f1_score, classification_report, hamming_loss
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(config_path: str, checkpoint_path: str):
    """Run full evaluation on test set."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    from app.models.classifier import LegalClassifier

    device = "cuda" if torch.cuda.is_available() else "cpu"

    classifier = LegalClassifier(
        model_name=config["model"]["name"],
        num_labels=config["model"]["num_labels"],
        checkpoint_path=checkpoint_path,
        device=device,
    )

    # Load test data
    test_df = pd.read_csv(config["data"]["test_path"])
    texts = test_df[config["data"]["text_column"]].tolist()

    # Get predictions
    logger.info(f"Evaluating on {len(texts)} test samples...")
    predictions = classifier.predict_batch(texts, threshold=0.3)

    # Compute metrics
    num_labels = config["model"]["num_labels"]
    pred_matrix = np.zeros((len(texts), num_labels))
    for i, preds in enumerate(predictions):
        for p in preds:
            pred_matrix[i, p["class_index"]] = 1

    # Load true labels
    true_matrix = np.zeros((len(texts), num_labels))
    label_col = config["data"]["label_column"]
    sep = config["data"]["label_separator"]
    for i, item in enumerate(test_df[label_col]):
        if pd.notna(item):
            for idx in str(item).split(sep):
                idx = idx.strip()
                if idx.isdigit() and int(idx) < num_labels:
                    true_matrix[i, int(idx)] = 1

    macro_f1 = f1_score(true_matrix, pred_matrix, average="macro", zero_division=0)
    micro_f1 = f1_score(true_matrix, pred_matrix, average="micro", zero_division=0)
    h_loss = hamming_loss(true_matrix, pred_matrix)

    logger.info(f"Macro-F1:     {macro_f1:.4f}")
    logger.info(f"Micro-F1:     {micro_f1:.4f}")
    logger.info(f"Hamming Loss: {h_loss:.4f}")

    # Threshold search
    if config.get("evaluation", {}).get("threshold_search", False):
        t_range = config["evaluation"]["threshold_range"]
        best_t, best_f1 = 0.5, 0.0
        logger.info("Searching optimal threshold...")
        for t in np.arange(t_range[0], t_range[1], t_range[2]):
            predictions_t = classifier.predict_batch(texts, threshold=t)
            pm = np.zeros((len(texts), num_labels))
            for i, preds in enumerate(predictions_t):
                for p in preds:
                    pm[i, p["class_index"]] = 1
            f1 = f1_score(true_matrix, pm, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        logger.info(f"Best threshold: {best_t:.2f} (Macro-F1: {best_f1:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/train_config.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    evaluate_model(args.config, args.checkpoint)
