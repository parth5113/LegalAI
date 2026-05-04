"""Script to index legal documents into the vector store."""

import argparse
import logging
import os
import json
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_documents(data_dir: str) -> List[Dict]:
    """Load legal documents from a directory."""
    documents = []
    data_path = Path(data_dir)

    for filepath in sorted(data_path.rglob("*")):
        if filepath.suffix in (".txt", ".md"):
            content = filepath.read_text(encoding="utf-8", errors="ignore")
            documents.append({
                "id": f"doc_{filepath.stem}",
                "content": content,
                "metadata": {
                    "source": str(filepath),
                    "filename": filepath.name,
                    "type": "legal_document",
                },
            })
        elif filepath.suffix == ".json":
            with open(filepath) as f:
                data = json.load(f)
            if isinstance(data, list):
                for i, item in enumerate(data):
                    documents.append({
                        "id": f"doc_{filepath.stem}_{i}",
                        "content": item.get("text", item.get("content", "")),
                        "metadata": {
                            "source": str(filepath),
                            "title": item.get("title", ""),
                            "type": item.get("type", "legal_document"),
                        },
                    })

    return documents


def main():
    parser = argparse.ArgumentParser(description="Index legal documents")
    parser.add_argument("--data-dir", required=True, help="Directory with legal documents")
    parser.add_argument("--collection", default="legal_docs", help="ChromaDB collection name")
    parser.add_argument("--chroma-dir", default="./chroma_db", help="ChromaDB persist directory")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    from app.models.embeddings import EmbeddingModel
    from app.rag.retriever import LegalRetriever
    from app.rag.chunker import RecursiveChunker

    # Load documents
    logger.info(f"Loading documents from {args.data_dir}")
    raw_docs = load_documents(args.data_dir)
    logger.info(f"Loaded {len(raw_docs)} raw documents")

    # Chunk documents
    chunker = RecursiveChunker(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    chunked_docs = []

    for doc in raw_docs:
        chunks = chunker.chunk_document(doc["content"], metadata=doc["metadata"])
        for chunk in chunks:
            chunked_docs.append({
                "id": chunk.chunk_id,
                "content": chunk.content,
                "metadata": chunk.metadata,
            })

    logger.info(f"Created {len(chunked_docs)} chunks from {len(raw_docs)} documents")

    # Index into vector store
    embedder = EmbeddingModel(model_name=args.embedding_model)
    retriever = LegalRetriever(
        embedding_model=embedder,
        collection_name=args.collection,
        persist_directory=args.chroma_dir,
    )
    retriever.index_documents(chunked_docs)

    logger.info(f"Indexing complete! Total documents in store: {retriever.vector_store.count()}")


if __name__ == "__main__":
    main()
