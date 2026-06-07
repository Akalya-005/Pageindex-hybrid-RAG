"""
Embeddings Module – lightweight embedding generation and caching.

Uses BAAI/bge-small-en via sentence-transformers with:
  - Lazy model loading (loaded on first use)
  - Disk-based embedding cache
  - Efficient numpy storage
"""

from .embedding_manager import EmbeddingManager

__all__ = ["EmbeddingManager"]
