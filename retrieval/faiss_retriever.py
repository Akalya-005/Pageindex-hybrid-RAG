"""
FAISS Retriever – dense vector similarity search.

Uses FAISS IndexFlatIP (inner product) for normalised embeddings,
which is equivalent to cosine similarity.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class FAISSRetriever:
    """
    Dense retrieval over pre-computed embeddings using FAISS.

    Parameters
    ----------
    dimension : int
        Embedding vector dimension.
    """

    def __init__(self, dimension: int):
        import faiss

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner product ≈ cosine for normalised vectors
        self.chunks: list[dict] = []

    @property
    def size(self) -> int:
        return self.index.ntotal

    def add(self, chunks: list[dict], embeddings: np.ndarray):
        """
        Add chunks and their embeddings to the index.

        Parameters
        ----------
        chunks : list[dict]
            Chunk dicts (must have 'text' and 'metadata').
        embeddings : np.ndarray
            Shape (n_chunks, dimension), float32, L2-normalised.
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Chunk count ({len(chunks)}) != embedding count ({embeddings.shape[0]})"
            )

        self.index.add(embeddings.astype(np.float32))
        self.chunks.extend(chunks)
        logger.info(f"FAISS index size: {self.size}")

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> list[dict]:
        """
        Search for the top-k most similar chunks.

        Returns list of dicts with keys: chunk, score, rank.
        """
        if self.size == 0:
            return []

        query_embedding = query_embedding.astype(np.float32)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        k = min(top_k, self.size)
        scores, indices = self.index.search(query_embedding, k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(score),
                "rank": rank + 1,
            })

        return results

    def reset(self):
        """Clear the index."""
        import faiss

        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks.clear()
