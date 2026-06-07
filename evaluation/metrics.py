"""
RAG Evaluator – production metrics for the Hybrid RAG pipeline.

Metrics tracked:
  - Retrieval Precision: relevance of retrieved chunks to the query
  - Hallucination Rate: percentage of answers not grounded in context
  - Response Latency: end-to-end query response time
  - Memory Usage: process memory consumption
  - Retrieval Relevance: average fusion scores of retrieved chunks
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluates and logs RAG pipeline metrics.

    All metrics are appended to a JSON log file for analysis.
    """

    def __init__(self, log_dir: str = "./evaluation_logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_dir / "rag_metrics.jsonl"
        self._metrics_history: list[dict] = []

    # ── Public API ───────────────────────────────────────────────────────

    def evaluate_query(
        self,
        query: str,
        retrieved_chunks: list[dict],
        response: dict,
        latency_ms: float,
    ) -> dict:
        """
        Evaluate a single query-response cycle.

        Parameters
        ----------
        query : str
            The user query.
        retrieved_chunks : list[dict]
            Retrieved chunks from hybrid retriever.
        response : dict
            LLM response dict (answer, confidence, sources_used, grounded).
        latency_ms : float
            End-to-end latency in milliseconds.

        Returns
        -------
        dict
            Comprehensive metrics for this query.
        """
        metrics = {
            "timestamp": datetime.utcnow().isoformat(),
            "query": query,
            "retrieval_precision": self._compute_retrieval_precision(retrieved_chunks),
            "retrieval_relevance": self._compute_retrieval_relevance(retrieved_chunks),
            "num_chunks_retrieved": len(retrieved_chunks),
            "hallucination_detected": not response.get("grounded", True),
            "confidence_score": response.get("confidence", 0.0),
            "sources_used_count": len(response.get("sources_used", [])),
            "response_latency_ms": round(latency_ms, 2),
            "memory_usage_mb": self._get_memory_usage(),
            "answer_length_chars": len(response.get("answer", "")),
            "is_fallback": response.get("answer", "") == "Information not found in the document.",
        }

        self._metrics_history.append(metrics)
        self._persist_metric(metrics)

        return metrics

    def get_aggregate_metrics(self) -> dict:
        """
        Compute aggregate metrics across all evaluated queries.

        Returns
        -------
        dict
            Aggregate statistics.
        """
        if not self._metrics_history:
            return {"error": "No metrics recorded yet"}

        n = len(self._metrics_history)
        return {
            "total_queries": n,
            "avg_retrieval_precision": self._avg("retrieval_precision"),
            "avg_retrieval_relevance": self._avg("retrieval_relevance"),
            "avg_confidence_score": self._avg("confidence_score"),
            "hallucination_rate": sum(
                1 for m in self._metrics_history if m["hallucination_detected"]
            ) / n,
            "fallback_rate": sum(
                1 for m in self._metrics_history if m["is_fallback"]
            ) / n,
            "avg_latency_ms": self._avg("response_latency_ms"),
            "p95_latency_ms": self._percentile("response_latency_ms", 95),
            "avg_memory_mb": self._avg("memory_usage_mb"),
            "avg_chunks_per_query": self._avg("num_chunks_retrieved"),
        }

    def print_summary(self):
        """Print a formatted summary of aggregate metrics."""
        agg = self.get_aggregate_metrics()
        if "error" in agg:
            print(agg["error"])
            return

        print("\n" + "=" * 70)
        print("  📊 RAG PIPELINE EVALUATION SUMMARY")
        print("=" * 70)
        print(f"  Total Queries Evaluated   : {agg['total_queries']}")
        print(f"  Avg Retrieval Precision   : {agg['avg_retrieval_precision']:.3f}")
        print(f"  Avg Retrieval Relevance   : {agg['avg_retrieval_relevance']:.3f}")
        print(f"  Avg Confidence Score      : {agg['avg_confidence_score']:.3f}")
        print(f"  Hallucination Rate        : {agg['hallucination_rate']:.1%}")
        print(f"  Fallback Rate             : {agg['fallback_rate']:.1%}")
        print(f"  Avg Response Latency      : {agg['avg_latency_ms']:.0f} ms")
        print(f"  P95 Response Latency      : {agg['p95_latency_ms']:.0f} ms")
        print(f"  Avg Memory Usage          : {agg['avg_memory_mb']:.1f} MB")
        print(f"  Avg Chunks per Query      : {agg['avg_chunks_per_query']:.1f}")
        print("=" * 70 + "\n")

    # ── Internal ─────────────────────────────────────────────────────────

    def _compute_retrieval_precision(self, chunks: list[dict]) -> float:
        """
        Estimate retrieval precision based on fusion scores.
        Chunks with fused_score > 0 are considered 'relevant'.
        """
        if not chunks:
            return 0.0
        relevant = sum(1 for c in chunks if c.get("fused_score", 0) > 0.005)
        return relevant / len(chunks)

    def _compute_retrieval_relevance(self, chunks: list[dict]) -> float:
        """Average fused score of retrieved chunks."""
        if not chunks:
            return 0.0
        scores = [c.get("fused_score", 0) for c in chunks]
        return sum(scores) / len(scores)

    @staticmethod
    def _get_memory_usage() -> float:
        """Get current process memory in MB."""
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / (1024 * 1024)
        except ImportError:
            return 0.0

    def _persist_metric(self, metric: dict):
        """Append metric to JSONL log file."""
        try:
            with open(self._log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(metric, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to persist metric: {e}")

    def _avg(self, key: str) -> float:
        vals = [m[key] for m in self._metrics_history if key in m]
        return sum(vals) / len(vals) if vals else 0.0

    def _percentile(self, key: str, pct: int) -> float:
        vals = sorted(m[key] for m in self._metrics_history if key in m)
        if not vals:
            return 0.0
        idx = int(len(vals) * pct / 100)
        return vals[min(idx, len(vals) - 1)]
