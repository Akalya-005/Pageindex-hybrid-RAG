"""
Evaluation Module – metrics for monitoring RAG pipeline quality.

Tracks:
  - Retrieval precision and relevance
  - Hallucination rate
  - Response latency
  - Memory usage
"""

from .metrics import RAGEvaluator

__all__ = ["RAGEvaluator"]
