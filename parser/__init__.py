"""
PageIndex Document Parser Module.

Handles document ingestion (PDF/Markdown), structured parsing,
and intelligent chunking for the Hybrid RAG pipeline.
"""

from .document_parser import DocumentParser
from .chunker import StructuredChunker

__all__ = ["DocumentParser", "StructuredChunker"]
