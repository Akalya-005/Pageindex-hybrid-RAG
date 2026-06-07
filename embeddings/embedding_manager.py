"""
Embedding Manager – handles embedding generation, caching, and lazy loading.

Production optimisations:
  - Model is loaded lazily on first call to `encode()`
  - Embeddings are cached to disk (numpy .npz files) keyed by content hash
  - Supports batch encoding with configurable batch size
  - Memory-efficient: uses float32 numpy arrays, not Python lists
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages embedding generation via sentence-transformers with disk caching.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (default: BAAI/bge-small-en).
    cache_dir : str | Path
        Directory for persisting embedding caches.
    batch_size : int
        Batch size for encoding.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en",
        cache_dir: str = "./cache/embeddings",
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self._model = None  # Lazy loaded
        self._dimension: Optional[int] = None
        self._cache: dict[str, np.ndarray] = {}
        self._load_cache()

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def dimension(self) -> int:
        """Return embedding dimension, loading model if needed."""
        if self._dimension is None:
            self._ensure_model()
        return self._dimension

    # ── Public API ───────────────────────────────────────────────────────

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts into embeddings.

        Returns np.ndarray of shape (len(texts), dimension).
        Uses cache for previously seen texts.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        results = [None] * len(texts)
        texts_to_encode = []
        encode_indices = []

        # Check cache first
        for i, text in enumerate(texts):
            key = self._hash(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                texts_to_encode.append(text)
                encode_indices.append(i)

        # Encode uncached texts
        if texts_to_encode:
            self._ensure_model()
            logger.info(
                f"Encoding {len(texts_to_encode)} texts "
                f"({len(texts) - len(texts_to_encode)} cache hits)"
            )
            new_embeddings = self._model.encode(
                texts_to_encode,
                batch_size=self.batch_size,
                show_progress_bar=len(texts_to_encode) > 100,
                normalize_embeddings=True,
            )

            for idx, emb in zip(encode_indices, new_embeddings):
                emb = emb.astype(np.float32)
                results[idx] = emb
                self._cache[self._hash(texts[idx])] = emb

            self._save_cache()

        return np.vstack(results).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string. Returns shape (1, dimension)."""
        return self.encode([query])

    def clear_cache(self):
        """Clear in-memory and disk caches."""
        self._cache.clear()
        cache_file = self.cache_dir / "embedding_cache.npz"
        if cache_file.exists():
            cache_file.unlink()
        logger.info("Embedding cache cleared")

    # ── Internal ─────────────────────────────────────────────────────────

    def _ensure_model(self):
        """Lazy-load the sentence-transformer model."""
        if self._model is not None:
            return

        logger.info(f"Loading embedding model: {self.model_name}")
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded: dim={self._dimension}")

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _cache_path(self) -> Path:
        return self.cache_dir / "embedding_cache.npz"

    def _load_cache(self):
        """Load cached embeddings from disk."""
        path = self._cache_path()
        if not path.exists():
            return
        try:
            data = np.load(str(path), allow_pickle=True)
            keys = data["keys"]
            values = data["values"]
            self._cache = {k: v for k, v in zip(keys, values)}
            logger.info(f"Loaded {len(self._cache)} cached embeddings from disk")
        except Exception as e:
            logger.warning(f"Failed to load embedding cache: {e}")
            self._cache = {}

    def _save_cache(self):
        """Persist embedding cache to disk."""
        if not self._cache:
            return
        try:
            keys = np.array(list(self._cache.keys()))
            values = np.array(list(self._cache.values()), dtype=np.float32)
            np.savez_compressed(str(self._cache_path()), keys=keys, values=values)
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {e}")
