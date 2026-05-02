"""
Embedding backends for Corpus2Skill.

Supports two backends:
1. "tfidf" - TF-IDF + TruncatedSVD (local, no GPU needed, fast)
2. "sentence" - sentence-transformers (needs torch + GPU for best performance)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .loader import Document

logger = logging.getLogger(__name__)


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends."""

    @abstractmethod
    async def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts into dense vectors.

        Args:
            texts: List of text strings.

        Returns:
            numpy array of shape (len(texts), dim) with L2-normalized rows.
        """
        ...

    @abstractmethod
    def dim(self) -> int:
        """Return the embedding dimension."""
        ...


class TfidfEmbeddingBackend(EmbeddingBackend):
    """TF-IDF + TruncatedSVD embedding backend.

    Uses scikit-learn's TfidfVectorizer to build a sparse TF-IDF matrix,
    then TruncatedSVD to project into a dense, low-dimensional space.
    Fully local, no GPU required.
    """

    def __init__(self, dim: int = 256, max_features: int = 50000):
        self._dim = dim
        self._max_features = max_features
        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            sublinear_tf=True,
            max_df=0.95,
            min_df=2,
        )
        self._svd = TruncatedSVD(n_components=dim, random_state=42)
        self._fitted = False

    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts using TF-IDF + SVD.

        On first call, fits the vectorizer and SVD.
        Subsequent calls transform only.
        """
        if not texts:
            return np.array([]).reshape(0, self._dim)

        logger.info(f"TF-IDF embedding {len(texts)} texts (dim={self._dim})")

        # Fit or transform
        tfidf_matrix = self._vectorizer.fit_transform(texts)

        if not self._fitted:
            # Adjust SVD dimensions if fewer features than requested
            actual_dim = min(self._dim, tfidf_matrix.shape[1] - 1)
            if actual_dim < self._dim:
                logger.info(f"Reducing SVD dim from {self._dim} to {actual_dim}")
                self._svd = TruncatedSVD(n_components=actual_dim, random_state=42)
                self._dim = actual_dim

            dense = self._svd.fit_transform(tfidf_matrix)
            self._fitted = True
        else:
            dense = self._svd.transform(tfidf_matrix)

        # L2 normalize
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        dense = dense / norms

        logger.info(f"Embedded into shape {dense.shape}")
        return dense


class SentenceEmbeddingBackend(EmbeddingBackend):
    """Sentence-transformers embedding backend.

    Requires torch and sentence-transformers to be installed.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None

    def dim(self) -> int:
        if self._model is None:
            self._load_model()
        return self._model.get_sentence_embedding_dimension()

    def _load_model(self):
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading sentence-transformer model: {self._model_name}")
        self._model = SentenceTransformer(self._model_name)

    async def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([]).reshape(0, self.dim())

        if self._model is None:
            self._load_model()

        logger.info(f"Sentence-embedding {len(texts)} texts with {self._model_name}")
        embeddings = self._model.encode(texts, show_progress_bar=False, batch_size=64)
        result = np.array(embeddings)

        # L2 normalize
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        result = result / norms

        return result


def create_embed_backend(backend: str = "tfidf", **kwargs) -> EmbeddingBackend:
    """Factory function to create an embedding backend.

    Args:
        backend: "tfidf" or "sentence".
        **kwargs: Backend-specific arguments.

    Returns:
        An EmbeddingBackend instance.
    """
    if backend == "tfidf":
        return TfidfEmbeddingBackend(dim=kwargs.get("embed_dim", 256))
    elif backend == "sentence":
        return SentenceEmbeddingBackend(model_name=kwargs.get("embed_model", "all-MiniLM-L6-v2"))
    else:
        raise ValueError(f"Unknown embedding backend: {backend}. Use 'tfidf' or 'sentence'.")
