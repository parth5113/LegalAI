"""SHAP-based model explainability for legal predictions."""

import logging
from typing import Dict, List

import numpy as np
import shap

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP explainer for the multi-label legal classifier."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.predict_fn = classifier.get_prediction_function()
        self.tokenizer = classifier.tokenizer

    def explain(
        self,
        text: str,
        num_features: int = 10,
        target_class: int = None,
    ) -> Dict:
        """
        Generate SHAP explanation for a prediction.

        Args:
            text: Input text to explain
            num_features: Number of top contributing features
            target_class: Specific class to explain (None = top predicted)

        Returns:
            Dict with feature attributions, prediction, and visualization data
        """
        # Get base prediction
        predictions = self.classifier.predict(text, top_k=1)
        if not predictions:
            return {"error": "No prediction above threshold"}

        if target_class is None:
            target_class = predictions[0]["class_index"]

        # Create SHAP explainer
        masker = shap.maskers.Text(self.tokenizer)
        explainer = shap.Explainer(
            lambda x: self.predict_fn(x)[:, target_class],
            masker,
            output_names=[predictions[0]["section"]],
        )

        # Compute SHAP values
        shap_values = explainer([text])

        # Extract top features
        tokens = shap_values.data[0]
        values = shap_values.values[0]

        # Sort by absolute SHAP value
        indices = np.argsort(np.abs(values))[::-1][:num_features]

        features = []
        for idx in indices:
            features.append({
                "token": str(tokens[idx]),
                "shap_value": round(float(values[idx]), 6),
                "direction": "positive" if values[idx] > 0 else "negative",
            })

        return {
            "prediction": predictions[0],
            "target_class": target_class,
            "features": features,
            "base_value": round(float(shap_values.base_values[0]), 6),
            "method": "shap",
        }
