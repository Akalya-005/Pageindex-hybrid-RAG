"""
PageIndex Hybrid RAG Application – Pipeline Orchestrator.

Combines all pipeline modules: parser, chunker, embeddings, retrieval, reranker, llm, evaluation, cache.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Pipeline Imports ──────────────────────────────────────────────────────
from parser.document_parser import DocumentParser
from parser.chunker import StructuredChunker
from embeddings.embedding_manager import EmbeddingManager
from retrieval.hybrid_retriever import HybridRetriever
from reranker.cross_encoder import CrossEncoderReranker
from llm.gemini_client import GeminiClient
from prompts.templates import SYSTEM_PROMPT, GROUNDED_QA_PROMPT, FALLBACK_RESPONSE
from evaluation.metrics import RAGEvaluator
from cache.cache_manager import CacheManager
from utils.helpers import setup_logging, format_time_delta

logger = logging.getLogger(__name__)


class HybridRAGPipeline:
    """
    Production-grade Hybrid RAG pipeline built on PageIndex.
    """

    def __init__(
        self,
        parsing_model: str = "gemini-2.5-flash",
        gemini_model: str = "gemini-2.5-flash",
        embedding_model: str = "BAAI/bge-small-en",
        max_chunk_tokens: int = 256,
        top_k: int = 5,
        vector_weight: float = 0.6,
        keyword_weight: float = 0.4,
        cache_dir: str = "./cache",
        rerank_enabled: bool = True,
    ):
        logger.info("=" * 60)
        logger.info("  Initialising PageIndex Hybrid RAG Pipeline")
        logger.info("=" * 60)

        # ── Document Parser ──
        self.parser = DocumentParser(model=parsing_model)
        logger.info(f"  Parser model      : {parsing_model}")

        # ── Chunker ──
        self.chunker = StructuredChunker(max_chunk_tokens=max_chunk_tokens)
        logger.info(f"  Max chunk tokens  : {max_chunk_tokens}")

        # ── Embeddings ──
        self.embedding_manager = EmbeddingManager(
            model_name=embedding_model,
            cache_dir=f"{cache_dir}/embeddings",
        )
        logger.info(f"  Embedding model   : {embedding_model}")

        # ── Hybrid Retriever ──
        self.retriever = HybridRetriever(
            embedding_manager=self.embedding_manager,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
        )
        logger.info(f"  Retrieval weights  : vector={vector_weight}, keyword={keyword_weight}")

        # ── Neural Reranker ──
        self.reranker = CrossEncoderReranker(enabled=rerank_enabled)
        logger.info(f"  Reranker enabled   : {rerank_enabled}")

        # ── LLM (Gemini) ──
        self.llm = GeminiClient(model_name=gemini_model)
        logger.info(f"  LLM model         : {gemini_model}")

        # ── Evaluation ──
        self.evaluator = RAGEvaluator()

        # ── Cache ──
        self.cache = CacheManager(cache_dir=cache_dir)

        # ── State ──
        self.top_k = top_k
        self._documents: list[dict] = []
        self._chunks: list[dict] = []
        self._is_indexed = False

        logger.info("  Pipeline ready [OK]")
        logger.info("=" * 60)

    # ── Ingestion ─────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> dict:
        """Ingest a document: parse -> chunk -> embed -> index."""
        logger.info(f"\nIngesting: {file_path}")
        start = time.time()

        # Step 1: Parse
        logger.info("  [1/4] Parsing document...")
        doc = self.parser.parse(file_path)
        self._documents.append(doc)
        logger.info(f"        -> {doc['doc_name']} ({doc['doc_type']})")

        # Step 2: Chunk
        logger.info("  [2/4] Chunking document...")
        chunks = self.chunker.chunk_document(doc)
        self._chunks.extend(chunks)
        logger.info(f"        -> {len(chunks)} chunks generated")

        # Step 3+4: Embed & Index
        logger.info("  [3/4] Embedding & indexing chunks...")
        self.retriever.index_chunks(chunks)
        self._is_indexed = True
        logger.info(f"        -> Index size: {self.retriever.size}")

        elapsed = (time.time() - start) * 1000
        logger.info(f"  [4/4] Done in {format_time_delta(elapsed)}")

        return {
            "doc_name": doc["doc_name"],
            "doc_type": doc["doc_type"],
            "doc_description": doc.get("doc_description", ""),
            "chunks_generated": len(chunks),
            "total_index_size": self.retriever.size,
            "ingestion_time_ms": round(elapsed, 2),
        }

    # ── Query ─────────────────────────────────────────────────────────────

    def query(self, question: str, use_cache: bool = True) -> dict:
        """Answer a question using the Hybrid RAG pipeline."""
        if not self._is_indexed:
            return {
                "answer": "No documents have been ingested yet. Please ingest a document first.",
                "confidence": 0.0,
                "sources_used": [],
                "grounded": False,
            }

        # Check cache
        if use_cache:
            cached = self.cache.get_cached_response(question)
            if cached:
                logger.info("  Cache hit")
                return cached

        start = time.time()

        # Step 1: Retrieve (Fetch 3x top-k for high precision reranking)
        logger.info(f"\nQuery: {question[:80]}...")
        retrieval_start = time.time()
        retrieved = self.retriever.retrieve(question, top_k=self.top_k * 3)
        retrieval_latency_ms = (time.time() - retrieval_start) * 1000
        logger.info(f"   Retrieved {len(retrieved)} initial candidates")

        # Step 2: Neural Reranking
        rerank_start = time.time()
        reranked = self.reranker.rerank(question, retrieved, top_n=self.top_k)
        rerank_latency_ms = (time.time() - rerank_start) * 1000
        logger.info(f"   Reranked to top {len(reranked)} segments")

        # Step 3: Extract chunks for LLM
        context_chunks = [r["chunk"] for r in reranked]

        # Step 4: Generate grounded response
        llm_start = time.time()
        response = self.llm.generate_grounded(
            query=question,
            context_chunks=context_chunks,
            system_prompt=SYSTEM_PROMPT,
        )
        llm_latency_ms = (time.time() - llm_start) * 1000

        elapsed_ms = (time.time() - start) * 1000

        # Step 5: Evaluate
        metrics = self.evaluator.evaluate_query(
            query=question,
            retrieved_chunks=reranked,
            response=response,
            latency_ms=elapsed_ms,
        )

        # Add retrieval details to response
        response["latency_ms"] = round(elapsed_ms, 2)
        response["retrieval_latency_ms"] = round(retrieval_latency_ms, 2)
        response["rerank_latency_ms"] = round(rerank_latency_ms, 2)
        response["llm_latency_ms"] = round(llm_latency_ms, 2)
        response["chunks_retrieved"] = len(reranked)
        response["retrieved_sources"] = self._format_retrieved_sources(reranked)
        response["metrics"] = metrics

        # Cache the response
        if use_cache:
            self.cache.cache_response(question, response)

        return response

    def _format_retrieved_sources(self, reranked: list[dict]) -> list[dict]:
        """Return source payloads for frontend citation inspection."""
        sources = []
        for index, item in enumerate(reranked, 1):
            chunk = item.get("chunk", {})
            metadata = chunk.get("metadata", {})
            text = chunk.get("text", "")
            sources.append(
                {
                    "source_index": index,
                    "chunk_id": chunk.get("chunk_id"),
                    "text": text,
                    "metadata": metadata,
                    "title_path": metadata.get("title_path", "Document"),
                    "page_start": metadata.get("page_start"),
                    "page_end": metadata.get("page_end"),
                    "doc_name": metadata.get("doc_name"),
                    "fused_score": round(item.get("fused_score", 0.0), 6),
                    "rerank_score": round(item.get("rerank_score", 0.0), 6),
                }
            )
        return sources

    # ── Evaluation ────────────────────────────────────────────────────────

    def show_evaluation_summary(self):
        """Print aggregate evaluation metrics."""
        self.evaluator.print_summary()

    # ── Utilities ─────────────────────────────────────────────────────────

    def get_pipeline_status(self) -> dict:
        """Return current pipeline status."""
        return {
            "documents_ingested": len(self._documents),
            "total_chunks": len(self._chunks),
            "index_size": self.retriever.size,
            "is_indexed": self._is_indexed,
            "embedding_model": self.embedding_manager.model_name,
            "embedding_dimension": self.embedding_manager.dimension if self._is_indexed else None,
        }


def main():
    parser = argparse.ArgumentParser(
        description="PageIndex Hybrid RAG Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Pipeline commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a document")
    ingest_parser.add_argument("--file", required=True, help="Path to PDF or Markdown file")

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the pipeline")
    query_parser.add_argument("--question", required=True, help="Question to ask")
    query_parser.add_argument("--file", help="Optional: ingest file before querying")

    # Evaluate command
    subparsers.add_parser("evaluate", help="Show evaluation summary")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    setup_logging("INFO")
    pipeline = HybridRAGPipeline()

    if args.command == "ingest":
        result = pipeline.ingest(args.file)
        print(json.dumps(result, indent=2))
    elif args.command == "query":
        if args.file:
            pipeline.ingest(args.file)
        response = pipeline.query(args.question)
        print(json.dumps(response, indent=2))
    elif args.command == "evaluate":
        pipeline.show_evaluation_summary()


if __name__ == "__main__":
    main()
