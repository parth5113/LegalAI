"""Multi-label legal section classifier using fine-tuned Legal-BERT."""

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)

# IPC section mapping (subset — full mapping in config)
IPC_SECTIONS = {
    0: {"section": "IPC 302", "label": "Murder"},
    1: {"section": "IPC 304", "label": "Culpable homicide not amounting to murder"},
    2: {"section": "IPC 307", "label": "Attempt to murder"},
    3: {"section": "IPC 323", "label": "Voluntarily causing hurt"},
    4: {"section": "IPC 324", "label": "Voluntarily causing hurt by dangerous weapons"},
    5: {"section": "IPC 354", "label": "Assault on woman with intent to outrage modesty"},
    6: {"section": "IPC 363", "label": "Kidnapping"},
    7: {"section": "IPC 376", "label": "Rape"},
    8: {"section": "IPC 379", "label": "Theft"},
    9: {"section": "IPC 380", "label": "Theft in dwelling house"},
    10: {"section": "IPC 384", "label": "Extortion"},
    11: {"section": "IPC 392", "label": "Robbery"},
    12: {"section": "IPC 395", "label": "Dacoity"},
    13: {"section": "IPC 406", "label": "Criminal breach of trust"},
    14: {"section": "IPC 420", "label": "Cheating and dishonestly inducing delivery of property"},
    15: {"section": "IPC 427", "label": "Mischief causing damage"},
    16: {"section": "IPC 447", "label": "Criminal trespass"},
    17: {"section": "IPC 452", "label": "House-trespass after preparation for hurt"},
    18: {"section": "IPC 454", "label": "Lurking house-trespass or house-breaking"},
    19: {"section": "IPC 457", "label": "Lurking house-trespass by night"},
    20: {"section": "IPC 468", "label": "Forgery for purpose of cheating"},
    21: {"section": "IPC 471", "label": "Using as genuine a forged document"},
    22: {"section": "IPC 489A", "label": "Counterfeiting currency"},
    23: {"section": "IPC 498A", "label": "Husband or relative subjecting woman to cruelty"},
    24: {"section": "IPC 506", "label": "Criminal intimidation"},
    # ... additional sections loaded from config
}


class LegalClassifier:
    """Multi-label classifier for IPC section prediction."""

    def __init__(
        self,
        model_name: str = "nlpaueb/legal-bert-base-uncased",
        num_labels: int = 50,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.num_labels = num_labels

        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        logger.info(f"Loading model: {model_name} (labels={num_labels})")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            problem_type="multi_label_classification",
        )

        if checkpoint_path:
            logger.info(f"Loading checkpoint: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)

        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Classifier ready on {self.device}")

    def predict(
        self,
        text: str,
        top_k: int = 5,
        threshold: float = 0.3,
    ) -> List[Dict]:
        """
        Predict IPC sections for input text.

        Args:
            text: FIR/complaint text
            top_k: Max number of predictions
            threshold: Minimum confidence threshold

        Returns:
            List of predictions with section, label, and confidence
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]
            probabilities = torch.sigmoid(logits).cpu().numpy()

        # Filter by threshold and sort by confidence
        predictions = []
        indices = np.argsort(probabilities)[::-1]

        for idx in indices[:top_k]:
            prob = float(probabilities[idx])
            if prob < threshold:
                break

            section_info = IPC_SECTIONS.get(int(idx), {
                "section": f"IPC_UNK_{idx}",
                "label": "Unknown section",
            })
            predictions.append({
                "section": section_info["section"],
                "label": section_info["label"],
                "confidence": round(prob, 4),
                "class_index": int(idx),
            })

        return predictions

    def predict_batch(
        self,
        texts: List[str],
        threshold: float = 0.3,
    ) -> List[List[Dict]]:
        """Batch prediction for multiple texts."""
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.sigmoid(outputs.logits).cpu().numpy()

        results = []
        for probs in probabilities:
            preds = []
            for idx in np.argsort(probs)[::-1][:5]:
                if probs[idx] < threshold:
                    break
                info = IPC_SECTIONS.get(int(idx), {
                    "section": f"IPC_UNK_{idx}",
                    "label": "Unknown",
                })
                preds.append({
                    "section": info["section"],
                    "label": info["label"],
                    "confidence": round(float(probs[idx]), 4),
                })
            results.append(preds)

        return results

    def get_prediction_function(self):
        """Returns a prediction function for SHAP/LIME."""
        def predict_fn(texts):
            if isinstance(texts, str):
                texts = [texts]
            inputs = self.tokenizer(
                list(texts),
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding=True,
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                return torch.sigmoid(outputs.logits).cpu().numpy()
        return predict_fn
