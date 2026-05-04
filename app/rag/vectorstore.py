"""ChromaDB-backed vector store for legal documents."""

import logging
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB vector store for legal document embeddings."""

    def __init__(
        self,
        collection_name: str = "legal_docs",
        persist_directory: str = "./chroma_db",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        logger.info(f"Initializing ChromaDB at {persist_directory}")
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{collection_name}' has {self.collection.count()} documents")

    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        batch_size: int = 500,
    ):
        """Add documents to the vector store in batches."""
        total = len(ids)
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            batch_meta = metadatas[i:end] if metadatas else None
            self.collection.add(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                documents=documents[i:end],
                metadatas=batch_meta,
            )
            logger.info(f"Indexed {end}/{total} documents")

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Query the vector store for similar documents.

        Returns:
            List of dicts with content, metadata, and distance score
        """
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        documents = []
        for i in range(len(results["ids"][0])):
            doc = {
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i],
                "score": 1.0 - results["distances"][0][i],  # cosine distance → similarity
            }
            documents.append(doc)

        return documents

    def delete_collection(self):
        """Delete the entire collection."""
        self.client.delete_collection(self.collection_name)
        logger.info(f"Deleted collection '{self.collection_name}'")

    def count(self) -> int:
        """Get document count."""
        return self.collection.count()
