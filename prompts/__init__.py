"""
Prompts Module – centralised prompt templates for the Hybrid RAG pipeline.

All prompts are defined here for easy maintenance, versioning, and testing.
"""

from .templates import SYSTEM_PROMPT, GROUNDED_QA_PROMPT, FALLBACK_RESPONSE, EVALUATION_PROMPT

__all__ = [
    "SYSTEM_PROMPT",
    "GROUNDED_QA_PROMPT",
    "FALLBACK_RESPONSE",
    "EVALUATION_PROMPT",
]
