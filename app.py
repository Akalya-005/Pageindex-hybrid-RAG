"""
PageIndex Hybrid RAG Application – Production Entry Point.

Orchestrates the full pipeline:
  1. Document parsing (PDF/Markdown via PageIndex)
  2. Structured chunking with deduplication
  3. Embedding generation (BAAI/bge-small-en) with caching
  4. Hybrid retrieval (FAISS + BM25 with RRF fusion)
  5. Neural Reranking (CrossEncoder MiniLM)
  6. Gemini-grounded response generation
  7. Evaluation metrics logging

Usage:
  python app.py ingest --file <path>        # Ingest a document
  python app.py query --question "..."      # Ask a question
  python app.py interactive                 # Interactive Q&A mode
  python app.py evaluate                    # Show evaluation summary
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


from pipeline import HybridRAGPipeline


# ── CLI ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PageIndex Hybrid RAG Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py ingest --file document.pdf
  python app.py query --question "What is the main topic?"
  python app.py interactive
  python app.py evaluate
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Pipeline commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest a document")
    ingest_parser.add_argument("--file", required=True, help="Path to PDF or Markdown file")

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the pipeline")
    query_parser.add_argument("--question", required=True, help="Question to ask")
    query_parser.add_argument("--file", help="Optional: ingest file before querying")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")

    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Interactive Q&A mode")
    interactive_parser.add_argument("--file", required=True, help="Document to ingest")

    # Evaluate command
    subparsers.add_parser("evaluate", help="Show evaluation summary")

    # Global options
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument("--gemini-model", default="gemini-2.5-flash", help="Gemini model")
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en", help="Embedding model")
    parser.add_argument("--chunk-tokens", type=int, default=256, help="Max tokens per chunk")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    setup_logging(args.log_level)

    # Initialise pipeline
    pipeline = HybridRAGPipeline(
        gemini_model=args.gemini_model,
        embedding_model=args.embedding_model,
        max_chunk_tokens=args.chunk_tokens,
    )

    if args.command == "ingest":
        result = pipeline.ingest(args.file)
        print("\n✅ Ingestion Complete:")
        print(json.dumps(result, indent=2))

    elif args.command == "query":
        if args.file:
            pipeline.ingest(args.file)
        response = pipeline.query(args.question)
        print("\n" + "=" * 60)
        print("  📝 ANSWER")
        print("=" * 60)
        print(f"\n{response['answer']}\n")
        print(f"  Confidence : {response.get('confidence', 'N/A')}")
        print(f"  Grounded   : {response.get('grounded', 'N/A')}")
        print(f"  Sources    : {response.get('sources_used', [])}")
        print(f"  Latency    : {format_time_delta(response.get('latency_ms', 0))}")
        print("=" * 60)

    elif args.command == "interactive":
        pipeline.ingest(args.file)
        print("\n🤖 PageIndex Hybrid RAG – Interactive Mode")
        print("   Type your questions below. Type 'quit' to exit.\n")

        while True:
            try:
                question = input("❓ You: ").strip()
                if not question or question.lower() in ("quit", "exit", "q"):
                    pipeline.show_evaluation_summary()
                    print("👋 Goodbye!")
                    break

                response = pipeline.query(question)
                print(f"\n🤖 Assistant: {response['answer']}")
                print(
                    f"   [confidence: {response.get('confidence', 'N/A')} | "
                    f"latency: {format_time_delta(response.get('latency_ms', 0))} | "
                    f"sources: {response.get('sources_used', [])}]\n"
                )
            except KeyboardInterrupt:
                pipeline.show_evaluation_summary()
                print("\n👋 Goodbye!")
                break

    elif args.command == "evaluate":
        pipeline.show_evaluation_summary()


if __name__ == "__main__":
    main()
