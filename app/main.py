"""Flask application entry point."""

import argparse
import logging
from flask import Flask
from flask_cors import CORS

from app.api.routes import api_blueprint
from app.api.middleware import setup_middleware
from app.utils.config import load_config


def create_app(config_path: str = "config/app_config.yaml") -> Flask:
    """Application factory."""
    app = Flask(__name__)
    config = load_config(config_path)
    app.config.update(config)

    # CORS
    CORS(app, origins=config.get("cors_origins", ["*"]))

    # Logging
    logging.basicConfig(
        level=getattr(logging, config.get("log_level", "INFO")),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Middleware
    setup_middleware(app)

    # Routes
    app.register_blueprint(api_blueprint, url_prefix="/")

    # Warm up models on first request
    with app.app_context():
        _warmup(app)

    return app


def _warmup(app: Flask):
    """Pre-load models into memory."""
    logger = logging.getLogger("warmup")
    logger.info("Loading classifier model...")

    from app.models.classifier import LegalClassifier
    from app.models.embeddings import EmbeddingModel
    from app.rag.retriever import LegalRetriever

    classifier = LegalClassifier(
        model_name=app.config.get("classifier_model", "nlpaueb/legal-bert-base-uncased"),
        num_labels=app.config.get("num_labels", 50),
        checkpoint_path=app.config.get("classifier_checkpoint"),
    )
    embedder = EmbeddingModel(
        model_name=app.config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    retriever = LegalRetriever(
        embedding_model=embedder,
        collection_name=app.config.get("collection_name", "legal_docs"),
        persist_directory=app.config.get("chroma_dir", "./chroma_db"),
    )

    app.config["_classifier"] = classifier
    app.config["_embedder"] = embedder
    app.config["_retriever"] = retriever
    logger.info("Models loaded successfully")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Legal AI API Server")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--config", default="config/app_config.yaml")
    args = parser.parse_args()

    app = create_app(args.config)
    app.run(host=args.host, port=args.port, debug=args.debug)
