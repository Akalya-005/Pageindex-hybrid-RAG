"""
BM25 Retriever – sparse keyword-based retrieval.

Uses the rank-bm25 library (Okapi BM25) for term-frequency-based
document retrieval. Good at exact keyword matching.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    Keyword-based retrieval using BM25 scoring.

    Tokenises documents and queries with simple whitespace + punctuation splitting.
    """

    def __init__(self):
        self.bm25 = None
        self.chunks: list[dict] = []
        self._tokenised_corpus: list[list[str]] = []

    @property
    def size(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[dict]):
        """
        Index chunks for BM25 retrieval.

        Parameters
        ----------
        chunks : list[dict]
            Chunk dicts (must have 'text').
        """
        from rank_bm25 import BM25Okapi

        self.chunks.extend(chunks)
        self._tokenised_corpus = [self._tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self._tokenised_corpus)
        logger.info(f"BM25 index built with {self.size} documents")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Search for the top-k chunks matching the query.

        Returns list of dicts with keys: chunk, score, rank.
        """
        if self.bm25 is None or self.size == 0:
            return []

        tokenised_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenised_query)

        # Get top-k indices
        k = min(top_k, self.size)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(scores[idx]),
                "rank": rank + 1,
            })

        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple tokenisation: lowercase, split on non-alphanumeric, filter short tokens."""
        text = text.lower()
        tokens = re.split(r"[^a-z0-9]+", text)
        return [t for t in tokens if len(t) > 1]

    def reset(self):
        """Clear the index."""
        self.bm25 = None
        self.chunks.clear()
        self._tokenised_corpus.clear()
