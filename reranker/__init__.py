"""
Reranker Module – provides modern document reranking solutions.

Includes:
  - CrossEncoderReranker: Neural cross-encoder reranker for dense-sparse query-passage scoring.
  - FusionReranker: Standard Reciprocal Rank Fusion / scoring.
"""

from .cross_encoder import CrossEncoderReranker

__all__ = ["CrossEncoderReranker"]
