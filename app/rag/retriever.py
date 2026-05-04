"""RAG retriever pipeline for legal document QA."""

import logging
from typing import Dict, List, Optional

from app.models.embeddings import EmbeddingModel
from app.rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class LegalRetriever:
    """
    Retrieval-Augmented Generation pipeline for legal QA.
    
    Combines dense retrieval (ChromaDB) with optional reranking
    and answer generation via a language model.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        collection_name: str = "legal_docs",
        persist_directory: str = "./chroma_db",
        rerank: bool = True,
        rerank_top_k: int = 20,
    ):
        self.embedder = embedding_model
        self.rerank_enabled = rerank
        self.rerank_top_k = rerank_top_k

        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
        logger.info(f"Retriever initialized ({self.vector_store.count()} docs indexed)")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Retrieve relevant legal documents for a query.

        Args:
            query: Legal question/query text
            top_k: Number of documents to return
            filter_metadata: Optional metadata filter for ChromaDB

        Returns:
            List of documents with content, metadata, and relevance scores
        """
        # Encode query
        query_emb = self.embedder.encode_query(query).tolist()

        # Retrieve candidates
        fetch_k = self.rerank_top_k if self.rerank_enabled else top_k
        candidates = self.vector_store.query(
            query_embedding=query_emb,
            top_k=fetch_k,
            where=filter_metadata,
        )

        # Rerank if enabled
        if self.rerank_enabled and len(candidates) > top_k:
            candidates = self._rerank(query, candidates, top_k)

        return candidates[:top_k]

    def _rerank(self, query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
        """
        Rerank candidates using cross-encoder similarity.
        Falls back to embedding similarity if cross-encoder unavailable.
        """
        try:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            pairs = [(query, doc["content"]) for doc in candidates]
            scores = reranker.predict(pairs)

            for doc, score in zip(candidates, scores):
                doc["rerank_score"] = float(score)

            candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        except ImportError:
            logger.warning("Cross-encoder not available, using embedding scores")
            # Fall back to original similarity scores
            candidates.sort(key=lambda x: x.get("score", 0), reverse=True)

        return candidates[:top_k]

    def generate_answer(self, query: str, context_docs: List[Dict]) -> str:
        """
        Generate an answer using retrieved context.
        
        Uses a template-based approach. In production, this would
        call an LLM (GPT-4, Claude, etc.) with the context.
        """
        context = "\n\n---\n\n".join([
            f"[Source: {doc['metadata'].get('source', 'Unknown')}]\n{doc['content']}"
            for doc in context_docs[:3]
        ])

        # Template-based answer (replace with LLM call in production)
        answer = (
            f"Based on the relevant legal provisions:\n\n"
            f"{context}\n\n"
            f"The above sections are most relevant to your query: '{query}'. "
            f"Please consult a legal professional for specific advice."
        )

        return answer

    def index_documents(
        self,
        documents: List[Dict],
        batch_size: int = 100,
    ):
        """
        Index new documents into the vector store.

        Args:
            documents: List of dicts with 'id', 'content', and 'metadata'
            batch_size: Batch size for embedding computation
        """
        ids = [doc["id"] for doc in documents]
        contents = [doc["content"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]

        logger.info(f"Encoding {len(contents)} documents...")
        embeddings = self.embedder.encode_documents(contents, show_progress=True)

        logger.info(f"Indexing {len(contents)} documents into vector store...")
        self.vector_store.add_documents(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=contents,
            metadatas=metadatas,
            batch_size=batch_size,
        )

        logger.info(f"Indexing complete. Total docs: {self.vector_store.count()}")
