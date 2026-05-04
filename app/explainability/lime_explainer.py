"""LIME-based model explainability for legal predictions."""

import logging
from typing import Dict

import numpy as np
from lime.lime_text import LimeTextExplainer

logger = logging.getLogger(__name__)


class LIMEExplainer:
    """LIME explainer for the multi-label legal classifier."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.predict_fn = classifier.get_prediction_function()
        self.explainer = LimeTextExplainer(
            class_names=[f"class_{i}" for i in range(classifier.num_labels)],
            split_expression=r"\W+",
            bow=False,
        )

    def explain(
        self,
        text: str,
        num_features: int = 10,
        num_samples: int = 500,
        target_class: int = None,
    ) -> Dict:
        """
        Generate LIME explanation for a prediction.

        Args:
            text: Input text to explain
            num_features: Number of top features to return
            num_samples: Number of perturbation samples
            target_class: Class to explain (None = top predicted)

        Returns:
            Dict with feature importances and prediction info
        """
        predictions = self.classifier.predict(text, top_k=1)
        if not predictions:
            return {"error": "No prediction above threshold"}

        if target_class is None:
            target_class = predictions[0]["class_index"]

        # Generate LIME explanation
        exp = self.explainer.explain_instance(
            text,
            self.predict_fn,
            labels=[target_class],
            num_features=num_features,
            num_samples=num_samples,
        )

        # Extract feature weights
        feature_weights = exp.as_list(label=target_class)

        features = []
        for word, weight in feature_weights:
            features.append({
                "token": word,
                "weight": round(float(weight), 6),
                "direction": "positive" if weight > 0 else "negative",
            })

        # Get intercept (base prediction)
        intercept = exp.intercept.get(target_class, 0.0)

        return {
            "prediction": predictions[0],
            "target_class": target_class,
            "features": features,
            "intercept": round(float(intercept), 6),
            "score": round(float(exp.score), 4),
            "method": "lime",
        }
