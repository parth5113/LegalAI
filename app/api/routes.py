"""Flask API routes for prediction, retrieval, and explainability."""

import time
import logging
from flask import Blueprint, request, jsonify, current_app

logger = logging.getLogger(__name__)

api_blueprint = Blueprint("api", __name__)


@api_blueprint.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "version": "1.0.0"})


@api_blueprint.route("/predict", methods=["POST"])
def predict():
    """
    Multi-label legal section prediction.
    
    Request Body:
        text (str): FIR/complaint text to classify
        top_k (int, optional): Number of top predictions (default: 5)
        threshold (float, optional): Confidence threshold (default: 0.3)
    
    Returns:
        predictions: List of predicted sections with confidence scores
    """
    start = time.time()
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    top_k = data.get("top_k", 5)
    threshold = data.get("threshold", 0.3)

    classifier = current_app.config["_classifier"]

    try:
        predictions = classifier.predict(
            text, top_k=top_k, threshold=threshold
        )
        elapsed_ms = (time.time() - start) * 1000

        return jsonify({
            "predictions": predictions,
            "processing_time_ms": round(elapsed_ms, 1),
            "input_length": len(text),
        })
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@api_blueprint.route("/retrieve", methods=["POST"])
def retrieve():
    """
    RAG-based legal document retrieval and answer generation.
    
    Request Body:
        query (str): Legal question
        top_k (int, optional): Number of documents to retrieve (default: 5)
        generate_answer (bool, optional): Whether to generate answer (default: True)
    """
    start = time.time()
    data = request.get_json()

    if not data or "query" not in data:
        return jsonify({"error": "Missing 'query' field"}), 400

    query = data["query"]
    top_k = data.get("top_k", 5)
    generate = data.get("generate_answer", True)

    retriever = current_app.config["_retriever"]

    try:
        results = retriever.retrieve(query, top_k=top_k)

        response = {
            "query": query,
            "documents": [
                {
                    "content": doc["content"],
                    "metadata": doc["metadata"],
                    "relevance_score": round(doc["score"], 4),
                }
                for doc in results
            ],
            "processing_time_ms": round((time.time() - start) * 1000, 1),
        }

        if generate and results:
            answer = retriever.generate_answer(query, results)
            response["generated_answer"] = answer

        return jsonify(response)
    except Exception as e:
        logger.error(f"Retrieval error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@api_blueprint.route("/explain", methods=["POST"])
def explain():
    """
    Generate SHAP or LIME explanation for a prediction.
    
    Request Body:
        text (str): Input text
        method (str): "shap" or "lime" (default: "shap")
        num_features (int, optional): Number of top features (default: 10)
    """
    start = time.time()
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    method = data.get("method", "shap")
    num_features = data.get("num_features", 10)

    classifier = current_app.config["_classifier"]

    try:
        if method == "shap":
            from app.explainability.shap_explainer import SHAPExplainer
            explainer = SHAPExplainer(classifier)
        elif method == "lime":
            from app.explainability.lime_explainer import LIMEExplainer
            explainer = LIMEExplainer(classifier)
        else:
            return jsonify({"error": f"Unknown method: {method}"}), 400

        explanation = explainer.explain(text, num_features=num_features)

        return jsonify({
            "method": method,
            "explanation": explanation,
            "processing_time_ms": round((time.time() - start) * 1000, 1),
        })
    except Exception as e:
        logger.error(f"Explanation error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@api_blueprint.route("/batch_predict", methods=["POST"])
def batch_predict():
    """Batch prediction for multiple texts."""
    start = time.time()
    data = request.get_json()

    if not data or "texts" not in data:
        return jsonify({"error": "Missing 'texts' field"}), 400

    texts = data["texts"]
    if not isinstance(texts, list) or len(texts) > 100:
        return jsonify({"error": "texts must be a list of max 100 items"}), 400

    classifier = current_app.config["_classifier"]
    threshold = data.get("threshold", 0.3)

    try:
        results = classifier.predict_batch(texts, threshold=threshold)
        elapsed_ms = (time.time() - start) * 1000

        return jsonify({
            "results": results,
            "count": len(results),
            "processing_time_ms": round(elapsed_ms, 1),
        })
    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500
