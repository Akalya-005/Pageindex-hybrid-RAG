"""
Document Parser – unified ingestion for PDF and Markdown files.

Leverages the original PageIndex parsing pipeline (page_index, md_to_tree)
and exposes a single `parse()` method that returns a normalized document dict.
"""

import os
import asyncio
import concurrent.futures
import logging
from typing import Optional

import PyPDF2

from pageindex.page_index import page_index as _page_index_fn
from pageindex.page_index_md import md_to_tree
from pageindex.utils import ConfigLoader

logger = logging.getLogger(__name__)


class DocumentParser:
    """Parse PDF or Markdown documents into structured tree representations."""

    def __init__(self, model: str = "gemini-2.5-flash"):
        self.model = model
        self._config_loader = ConfigLoader()

    # ── Public API ───────────────────────────────────────────────────────

    def parse(self, file_path: str) -> dict:
        """
        Parse a document and return a normalised dict with keys:
            doc_name, doc_description, doc_type, structure, pages (PDF only)
        """
        file_path = os.path.abspath(os.path.expanduser(file_path))
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self._parse_pdf(file_path)
        elif ext in (".md", ".markdown"):
            return self._parse_markdown(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    # ── Internal ─────────────────────────────────────────────────────────

    def _parse_pdf(self, path: str) -> dict:
        pages = []
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for i, page in enumerate(reader.pages, 1):
                pages.append({"page": i, "content": page.extract_text() or ""})

        try:
            result = _page_index_fn(
                doc=path,
                model=self.model,
                if_add_node_summary="yes",
                if_add_node_text="yes",
                if_add_node_id="yes",
                if_add_doc_description="yes",
            )
        except Exception as exc:
            logger.warning(
                "PageIndex parser failed for %s; using local text extraction fallback: %s",
                os.path.basename(path),
                exc,
            )
            return self._fallback_pdf_document(path, pages)

        return {
            "doc_name": result.get("doc_name", ""),
            "doc_description": result.get("doc_description", ""),
            "doc_type": "pdf",
            "page_count": len(pages),
            "structure": result["structure"],
            "pages": pages,
            "source_path": path,
        }

    def _parse_markdown(self, path: str) -> dict:
        coro = md_to_tree(
            md_path=path,
            if_thinning=False,
            if_add_node_summary="yes",
            summary_token_threshold=200,
            model=self.model,
            if_add_doc_description="yes",
            if_add_node_text="yes",
            if_add_node_id="yes",
        )
        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(asyncio.run, coro).result()
        except RuntimeError:
            result = asyncio.run(coro)
        except Exception as exc:
            logger.warning(
                "Markdown parser failed for %s; using local text extraction fallback: %s",
                os.path.basename(path),
                exc,
            )
            return self._fallback_markdown_document(path)

        return {
            "doc_name": result.get("doc_name", ""),
            "doc_description": result.get("doc_description", ""),
            "doc_type": "md",
            "line_count": result.get("line_count", 0),
            "structure": result["structure"],
            "source_path": path,
        }

    def _fallback_pdf_document(self, path: str, pages: list[dict]) -> dict:
        structure = []
        for page in pages:
            content = (page.get("content") or "").strip()
            if not content:
                continue
            page_number = page["page"]
            structure.append(
                {
                    "title": f"Page {page_number}",
                    "node_id": str(page_number - 1).zfill(4),
                    "start_index": page_number,
                    "end_index": page_number,
                    "summary": content[:500],
                    "text": content,
                    "nodes": [],
                }
            )

        return {
            "doc_name": os.path.basename(path),
            "doc_description": "Local text extraction fallback. Gemini structured parsing was unavailable.",
            "doc_type": "pdf",
            "page_count": len(pages),
            "structure": structure,
            "pages": pages,
            "source_path": path,
            "parser_fallback": True,
        }

    def _fallback_markdown_document(self, path: str) -> dict:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

        return {
            "doc_name": os.path.basename(path),
            "doc_description": "Local markdown extraction fallback. Gemini structured parsing was unavailable.",
            "doc_type": "md",
            "line_count": text.count("\n") + 1 if text else 0,
            "structure": [
                {
                    "title": os.path.basename(path),
                    "node_id": "0000",
                    "start_index": 1,
                    "end_index": None,
                    "summary": text[:500],
                    "text": text,
                    "nodes": [],
                }
            ],
            "source_path": path,
            "parser_fallback": True,
        }
