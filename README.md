# Legal AI — Agentic RAG-based Legal Assistant

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)](https://flask.palletsprojects.com/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An agentic RAG-based legal assistant that combines **multi-label legal prediction** with **retrieval-augmented generation** over 10K+ legal documents. Achieves ~85% macro-F1 on imbalanced FIR datasets with interpretable explanations via SHAP/LIME.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Flask API                            │
│  POST /predict    POST /retrieve    POST /explain           │
└────────┬──────────────┬──────────────────┬──────────────────┘
         │              │                  │
    ┌────▼────┐   ┌─────▼──────┐    ┌──────▼──────┐
    │ Multi-  │   │    RAG     │    │ Explainer   │
    │ Label   │   │  Pipeline  │    │ (SHAP/LIME) │
    │Classifier│   │            │    │             │
    └────┬────┘   └─────┬──────┘    └──────┬──────┘
         │              │                  │
    ┌────▼────┐   ┌─────▼──────┐    ┌──────▼──────┐
    │Legal-   │   │  Document  │    │ Feature     │
    │BERT     │   │  Chunker   │    │ Attribution │
    │Fine-tune│   │  + Embedder│    │ Plots       │
    └─────────┘   └─────┬──────┘    └─────────────┘
                        │
                  ┌─────▼──────┐
                  │ ChromaDB   │
                  │ Vector     │
                  │ Store      │
                  └────────────┘
```

## Features

- **Multi-label Classification**: Predicts IPC sections from FIR text using fine-tuned Legal-BERT
- **RAG Retrieval**: Semantic search over 10K+ legal documents with reranking
- **Explainability**: SHAP and LIME explanations for model predictions
- **Document Processing**: Recursive chunking with overlap for legal documents
- **API Server**: Production-ready Flask API with request validation
- **Evaluation**: Comprehensive metrics (macro-F1, per-class precision/recall)

## Performance

| Metric | Value |
|--------|-------|
| Macro-F1 | ~85% |
| Micro-F1 | ~91% |
| Retrieval MRR@10 | 0.78 |
| Answer Relevance | +30% (vs. baseline) |
| API Latency (p95) | 340ms |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download models (first time)
python scripts/download_models.py

# Index legal documents
python scripts/index_documents.py --data-dir data/legal_docs/

# Train classifier
python scripts/train.py --config config/train_config.yaml

# Start API server
python -m app.main --port 5000
```

## API Endpoints

### POST /predict
Predict IPC sections for FIR text.

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The accused broke into the house at night and stole jewelry worth Rs. 50,000"}'
```

```json
{
  "predictions": [
    {"section": "IPC 380", "label": "Theft in dwelling house", "confidence": 0.94},
    {"section": "IPC 454", "label": "Lurking house-trespass", "confidence": 0.87}
  ],
  "processing_time_ms": 124
}
```

### POST /retrieve
Retrieve relevant legal documents and generate answer.

```bash
curl -X POST http://localhost:5000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the punishment for theft under IPC 379?"}'
```

### POST /explain
Get SHAP/LIME explanations for a prediction.

```bash
curl -X POST http://localhost:5000/explain \
  -H "Content-Type: application/json" \
  -d '{"text": "...", "method": "shap"}'
```

## Project Structure

```
LegalAI/
├── app/
│   ├── api/            # Flask routes and middleware
│   ├── models/         # Classification and embedding models
│   ├── rag/            # RAG pipeline (retriever, vector store, chunker)
│   ├── explainability/ # SHAP and LIME explainers
│   └── utils/          # Preprocessing and config utilities
├── config/             # Training and model configs
├── scripts/            # Training, evaluation, indexing scripts
├── tests/              # Unit tests
├── Dockerfile
└── docker-compose.yml
```

## License

MIT License — see [LICENSE](LICENSE) for details.
