"""Embedding model wrapper for document and query encoding."""

import logging
from typing import List, Union

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper for sentence-transformers embedding model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = None,
        batch_size: int = 64,
        normalize: bool = True,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize

        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model ready (dim={self.dimension})")

    def encode(
        self,
        texts: Union[str, List[str]],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode text(s) into dense vectors.

        Args:
            texts: Single text or list of texts
            show_progress: Show progress bar for batch encoding

        Returns:
            Numpy array of shape (n, dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )

        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query with query-specific prefix if needed."""
        return self.encode(query)[0]

    def encode_documents(self, documents: List[str], show_progress: bool = True) -> np.ndarray:
        """Encode a batch of documents."""
        return self.encode(documents, show_progress=show_progress)

    def similarity(self, query: str, documents: List[str]) -> np.ndarray:
        """Compute cosine similarity between query and documents."""
        query_emb = self.encode_query(query)
        doc_embs = self.encode_documents(documents, show_progress=False)

        # Cosine similarity (embeddings are already normalized)
        scores = np.dot(doc_embs, query_emb)
        return scores
