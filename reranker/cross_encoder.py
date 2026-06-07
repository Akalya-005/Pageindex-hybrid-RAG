"""
Cross-Encoder Reranker – high-precision semantic reranking for retrieved passages.

Uses a lightweight neural cross-encoder (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2)
to calculate deep query-document relevance scores. Falls back to a similarity-based
re-scorer if the cross-encoder fails or is disabled for ultra-low latency.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Production Cross-Encoder Reranker with lazy loading and fallback support.

    Parameters
    ----------
    model_name : str
        HuggingFace cross-encoder model identifier.
    enabled : bool
        Whether neural reranking is enabled.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        enabled: bool = True,
    ):
        self.model_name = model_name
        self.enabled = enabled
        self._model = None  # Lazy-loaded

    def _ensure_model(self):
        """Lazily load cross-encoder model."""
        if self._model is not None or not self.enabled:
            return

        try:
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            logger.info("Cross-encoder model loaded successfully.")
        except Exception as e:
            logger.warning(
                f"Could not load cross-encoder model '{self.model_name}': {e}. "
                "Neural reranking will fall back to Reciprocal Rank Fusion."
            )
            self.enabled = False

    def rerank(self, query: str, retrieved_chunks: list[dict], top_n: int = 5) -> list[dict]:
        """
        Rerank a list of retrieved chunk dicts.

        Parameters
        ----------
        query : str
            User query.
        retrieved_chunks : list[dict]
            List of dictionaries containing at least a "chunk" key with "text".
        top_n : int
            Number of top results to return.

        Returns
        -------
        list[dict]
            Reranked and sorted chunks with enriched relevance scores.
        """
        if not retrieved_chunks:
            return []

        # Ensure top_n is within range
        top_n = min(top_n, len(retrieved_chunks))

        # Check if neural reranker is enabled and can be loaded
        self._ensure_model()

        if self.enabled and self._model is not None:
            try:
                # Prepare inputs: list of [query, passage]
                pairs = [[query, item["chunk"]["text"]] for item in retrieved_chunks]
                scores = self._model.predict(pairs)

                # Enrich and sort
                reranked = []
                for idx, score in enumerate(scores):
                    item = retrieved_chunks[idx].copy()
                    item["rerank_score"] = float(score)
                    reranked.append(item)

                # Sort by rerank score descending
                reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
                logger.info(f"Neural reranked {len(reranked)} chunks using {self.model_name}")
                return reranked[:top_n]
            except Exception as e:
                logger.error(f"Error during cross-encoder prediction: {e}. Falling back to standard scores.")

        # Fallback: Rescore using a hybrid vector-keyword priority
        logger.info("Using standard reciprocal/fusion score ordering.")
        sorted_chunks = sorted(
            retrieved_chunks, key=lambda x: x.get("fused_score", 0.0), reverse=True
        )
        return sorted_chunks[:top_n]
