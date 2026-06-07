"""
Structured Chunker – breaks PageIndex document trees into retrieval-ready chunks.

Features:
  - Hierarchical chunking that respects document structure
  - Configurable chunk size with intelligent overlap
  - Metadata enrichment (section path, page refs, node IDs)
  - Deduplication via content hashing
"""

import hashlib
import re
from typing import Optional


class StructuredChunker:
    """
    Chunk a PageIndex document tree into retrieval-optimised text segments.

    Parameters
    ----------
    max_chunk_tokens : int
        Target maximum tokens per chunk (estimated at ~4 chars/token).
    overlap_chars : int
        Character overlap between adjacent chunks from the same node.
    min_chunk_chars : int
        Discard chunks shorter than this threshold.
    """

    CHARS_PER_TOKEN = 4  # conservative estimate

    def __init__(
        self,
        max_chunk_tokens: int = 256,
        overlap_chars: int = 64,
        min_chunk_chars: int = 40,
    ):
        self.max_chunk_chars = max_chunk_tokens * self.CHARS_PER_TOKEN
        self.overlap_chars = overlap_chars
        self.min_chunk_chars = min_chunk_chars
        self._seen_hashes: set = set()

    # ── Public API ───────────────────────────────────────────────────────

    def chunk_document(self, doc: dict) -> list[dict]:
        """
        Chunk a parsed document dict into a list of chunk dicts.

        Each chunk dict contains:
            chunk_id, text, metadata (title_path, node_id, page_start,
            page_end, doc_name, doc_type)
        """
        self._seen_hashes.clear()
        chunks: list[dict] = []

        doc_meta = {
            "doc_name": doc.get("doc_name", ""),
            "doc_type": doc.get("doc_type", ""),
        }

        # Also chunk page-level content for PDFs
        if doc.get("pages"):
            for page in doc["pages"]:
                text = (page.get("content") or "").strip()
                if len(text) < self.min_chunk_chars:
                    continue
                for sub_chunk in self._split_text(text):
                    chunk = self._make_chunk(
                        sub_chunk,
                        title_path="[Page Content]",
                        node_id=None,
                        page_start=page["page"],
                        page_end=page["page"],
                        extra_meta=doc_meta,
                    )
                    if chunk:
                        chunks.append(chunk)

        # Chunk tree structure (richer, with summaries)
        structure = doc.get("structure", [])
        if isinstance(structure, list):
            for node in structure:
                chunks.extend(self._chunk_node(node, title_path="", doc_meta=doc_meta))
        elif isinstance(structure, dict):
            chunks.extend(self._chunk_node(structure, title_path="", doc_meta=doc_meta))

        return chunks

    # ── Internal ─────────────────────────────────────────────────────────

    def _chunk_node(
        self, node: dict, title_path: str, doc_meta: dict
    ) -> list[dict]:
        chunks = []
        title = node.get("title", "")
        current_path = f"{title_path} > {title}" if title_path else title

        # Build text from node content
        text_parts = []
        if node.get("summary"):
            text_parts.append(f"[Summary] {node['summary']}")
        if node.get("prefix_summary"):
            text_parts.append(f"[Overview] {node['prefix_summary']}")
        if node.get("text"):
            text_parts.append(node["text"])

        full_text = "\n".join(text_parts).strip()

        if len(full_text) >= self.min_chunk_chars:
            for sub_chunk in self._split_text(full_text):
                chunk = self._make_chunk(
                    sub_chunk,
                    title_path=current_path,
                    node_id=node.get("node_id"),
                    page_start=node.get("start_index"),
                    page_end=node.get("end_index"),
                    extra_meta=doc_meta,
                )
                if chunk:
                    chunks.append(chunk)

        # Recurse into children
        for child in node.get("nodes", []):
            chunks.extend(self._chunk_node(child, current_path, doc_meta))

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split text into segments ≤ max_chunk_chars with overlap."""
        if len(text) <= self.max_chunk_chars:
            return [text]

        segments = []
        start = 0
        while start < len(text):
            end = start + self.max_chunk_chars

            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence-ending punctuation near the boundary
                search_start = max(start, end - 120)
                boundary = text.rfind(". ", search_start, end)
                if boundary == -1:
                    boundary = text.rfind("\n", search_start, end)
                if boundary != -1:
                    end = boundary + 1

            segments.append(text[start:end].strip())
            start = end - self.overlap_chars

        return [s for s in segments if len(s) >= self.min_chunk_chars]

    def _make_chunk(
        self,
        text: str,
        title_path: str,
        node_id: Optional[str],
        page_start: Optional[int],
        page_end: Optional[int],
        extra_meta: dict,
    ) -> Optional[dict]:
        """Create a chunk dict with deduplication."""
        content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
        if content_hash in self._seen_hashes:
            return None
        self._seen_hashes.add(content_hash)

        chunk_id = f"chunk_{content_hash[:12]}"
        return {
            "chunk_id": chunk_id,
            "text": text,
            "metadata": {
                "title_path": title_path,
                "node_id": node_id,
                "page_start": page_start,
                "page_end": page_end,
                **extra_meta,
            },
        }
