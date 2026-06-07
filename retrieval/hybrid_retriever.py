"""
Hybrid Retriever – fuses FAISS vector and BM25 keyword retrieval results.

Implements Reciprocal Rank Fusion (RRF) for combining ranked lists from
different retrieval methods, followed by optional score-based reranking.
"""

import logging
from typing import Optional

import numpy as np

from .faiss_retriever import FAISSRetriever
from .bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines dense (FAISS) and sparse (BM25) retrieval via Reciprocal Rank Fusion.

    Parameters
    ----------
    embedding_manager : EmbeddingManager
        Handles embedding generation.
    vector_weight : float
        Weight for FAISS scores in fusion (0-1).
    keyword_weight : float
        Weight for BM25 scores in fusion (0-1).
    rrf_k : int
        RRF constant (higher = more uniform weighting of ranks).
    """

    def __init__(
        self,
        embedding_manager,
        vector_weight: float = 0.6,
        keyword_weight: float = 0.4,
        rrf_k: int = 60,
    ):
        self.embedding_manager = embedding_manager
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self.rrf_k = rrf_k

        self.faiss_retriever = FAISSRetriever(dimension=embedding_manager.dimension)
        self.bm25_retriever = BM25Retriever()

    @property
    def size(self) -> int:
        return self.faiss_retriever.size

    def index_chunks(self, chunks: list[dict], embeddings: Optional[np.ndarray] = None):
        """
        Index chunks into both FAISS and BM25.

        Parameters
        ----------
        chunks : list[dict]
            List of chunk dicts with 'text' and 'metadata' keys.
        """
        if not chunks:
            logger.warning("No chunks to index")
            return

        # Encode and add to FAISS
        if embeddings is None:
            texts = [c["text"] for c in chunks]
            embeddings = self.embedding_manager.encode(texts)
        self.faiss_retriever.add(chunks, embeddings)

        # Add to BM25
        self.bm25_retriever.add(chunks)

        logger.info(f"Indexed {len(chunks)} chunks into hybrid retriever")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        vector_top_k: int = 15,
        keyword_top_k: int = 15,
    ) -> list[dict]:
        """
        Retrieve the top-k chunks using hybrid fusion.

        Steps:
          1. FAISS vector search (top vector_top_k)
          2. BM25 keyword search (top keyword_top_k)
          3. Reciprocal Rank Fusion
          4. Reranking by fused score
          5. Return top_k results

        Returns list of dicts with keys: chunk, fused_score, vector_score,
        keyword_score, vector_rank, keyword_rank.
        """
        # ── Step 1: Vector retrieval ──
        query_embedding = self.embedding_manager.encode_query(query)
        vector_results = self.faiss_retriever.search(query_embedding[0], top_k=vector_top_k)

        # ── Step 2: Keyword retrieval ──
        keyword_results = self.bm25_retriever.search(query, top_k=keyword_top_k)

        # ── Step 3: Reciprocal Rank Fusion ──
        fused = self._reciprocal_rank_fusion(vector_results, keyword_results)

        # ── Step 4: Sort by fused score, return top-k ──
        fused.sort(key=lambda x: x["fused_score"], reverse=True)
        return fused[:top_k]

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[dict],
        keyword_results: list[dict],
    ) -> list[dict]:
        """
        Combine results from two retrieval methods using RRF.

        RRF score = w_v / (k + rank_v) + w_k / (k + rank_k)
        """
        chunk_scores: dict[str, dict] = {}

        # Process vector results
        for result in vector_results:
            chunk_id = result["chunk"]["chunk_id"]
            chunk_scores[chunk_id] = {
                "chunk": result["chunk"],
                "vector_score": result["score"],
                "vector_rank": result["rank"],
                "keyword_score": 0.0,
                "keyword_rank": None,
                "rrf_vector": self.vector_weight / (self.rrf_k + result["rank"]),
                "rrf_keyword": 0.0,
            }

        # Process keyword results
        for result in keyword_results:
            chunk_id = result["chunk"]["chunk_id"]
            if chunk_id in chunk_scores:
                chunk_scores[chunk_id]["keyword_score"] = result["score"]
                chunk_scores[chunk_id]["keyword_rank"] = result["rank"]
                chunk_scores[chunk_id]["rrf_keyword"] = (
                    self.keyword_weight / (self.rrf_k + result["rank"])
                )
            else:
                chunk_scores[chunk_id] = {
                    "chunk": result["chunk"],
                    "vector_score": 0.0,
                    "vector_rank": None,
                    "keyword_score": result["score"],
                    "keyword_rank": result["rank"],
                    "rrf_vector": 0.0,
                    "rrf_keyword": self.keyword_weight / (self.rrf_k + result["rank"]),
                }

        # Compute fused score
        results = []
        for chunk_id, info in chunk_scores.items():
            info["fused_score"] = info["rrf_vector"] + info["rrf_keyword"]
            results.append(info)

        return results

    def reset(self):
        """Clear both indexes."""
        self.faiss_retriever.reset()
        self.bm25_retriever.reset()
