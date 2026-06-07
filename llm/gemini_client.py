"""
Gemini Client – production-grade integration with Google Gemini API.

Uses the modern `google.genai` SDK (not the deprecated google.generativeai).

Features:
  - Secure API key management via environment variables
  - Configurable model selection (default: gemini-2.5-flash)
  - Startup model validation with fast-fail on invalid model names
  - Exponential backoff with jitter for rate limiting
  - Immediate abort on 404 model-not-found errors (no wasted retries)
  - Structured JSON response extraction
  - Context-grounded generation with strict guardrails
"""

import json
import logging
import os
import time
from typing import Optional

from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class GeminiClient:
    """
    Production Gemini API client for context-grounded response generation.

    Parameters
    ----------
    model_name : str
        Gemini model identifier.
    api_key : str, optional
        Override GEMINI_API_KEY env var.
    temperature : float
        Generation temperature (lower = more deterministic).
    max_output_tokens : int
        Maximum response length.
    max_retries : int
        Number of retry attempts on failure.
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
        max_retries: int = 5,
        validate_model: bool = True,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries

        # Configure API key
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Set it in .env or pass api_key parameter."
            )

        # Initialise the modern genai client
        self._client = genai.Client(api_key=resolved_key)
        logger.info(f"Gemini client initialised: model={self.model_name}")

        # ── Startup model validation ──────────────────────────────────────
        if validate_model:
            self._validate_model()

    # ── Model Validation ─────────────────────────────────────────────────

    def _validate_model(self):
        """
        Probe the Gemini API with a minimal request to confirm the model
        exists. Raises a clear RuntimeError on 404 / model-not-found so the
        application fails fast at startup rather than during the first query.
        """
        try:
            self._client.models.generate_content(
                model=self.model_name,
                contents="ping",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=1,
                ),
            )
            logger.info(f"  Model validation passed: {self.model_name} [OK]")
        except Exception as e:
            err_str = str(e).lower()
            if "404" in err_str or ("not found" in err_str and "model" in err_str):
                raise RuntimeError(
                    f"\n[FATAL] Gemini model '{self.model_name}' was not found.\n"
                    f"  -> Check the model name in your .env (GEMINI_PARSE_MODEL) and\n"
                    f"    in pipeline.py / app/main.py (gemini_model parameter).\n"
                    f"  Valid example: gemini-2.5-flash\n"
                    f"  Original error: {e}"
                ) from e
            # Non-404 errors (auth, quota) are warnings – don't block startup
            logger.warning(f"Model validation warning (non-fatal): {e}")

    # ── Public API ───────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> str:
        """
        Generate a response from Gemini with retry logic.

        Parameters
        ----------
        prompt : str
            The user prompt.
        system_instruction : str, optional
            System-level instruction prepended to the prompt.

        Returns
        -------
        str
            The generated text response.
        """
        full_prompt = prompt
        if system_instruction:
            full_prompt = f"{system_instruction}\n\n{prompt}"

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        for attempt in range(self.max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=full_prompt,
                    config=config,
                )

                if response.text:
                    return response.text.strip()
                else:
                    logger.warning(f"Empty response from Gemini (attempt {attempt + 1})")
                    return ""

            except Exception as e:
                err_str = str(e).lower()
                # Fast-fail on model-not-found – retrying won't help
                if "404" in err_str or ("not found" in err_str and "model" in err_str):
                    logger.error(
                        f"[FATAL] Model '{self.model_name}' not found (404). "
                        f"Update gemini_model in your config. Error: {e}"
                    )
                    return ""
                if "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str:
                    logger.error(f"Gemini quota/rate limit reached: {e}")
                    return ""
                logger.error(f"Gemini API error (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    import random
                    backoff = min(2 ** attempt, 30) + random.uniform(0.5, 2.0)
                    logger.info(f"Retrying in {backoff:.1f}s...")
                    time.sleep(backoff)
                else:
                    logger.error("Max retries reached for Gemini API call")
                    return ""

    def generate_grounded(
        self,
        query: str,
        context_chunks: list[dict],
        system_prompt: str = "",
    ) -> dict:
        """
        Generate a context-grounded response with strict hallucination controls.

        Parameters
        ----------
        query : str
            User question.
        context_chunks : list[dict]
            Retrieved chunks with 'text' and 'metadata'.
        system_prompt : str
            Additional system instructions.

        Returns
        -------
        dict
            Keys: answer, confidence, sources_used, grounded
        """
        if not context_chunks:
            return {
                "answer": "Information not found in the document.",
                "confidence": 0.0,
                "sources_used": [],
                "grounded": False,
            }

        # Build context block
        context_parts = []
        for i, chunk in enumerate(context_chunks):
            meta = chunk.get("metadata", {})
            section = meta.get("title_path", "Unknown Section")
            page = meta.get("page_start", "?")
            context_parts.append(
                f"[Source {i + 1}] Section: {section} | Page: {page}\n{chunk['text']}"
            )
        context_block = "\n\n---\n\n".join(context_parts)

        # Build grounded prompt
        grounded_prompt = self._build_grounded_prompt(query, context_block, system_prompt)

        # Generate
        raw_response = self.generate(grounded_prompt)
        if not raw_response:
            return self._build_extractive_fallback(query, context_chunks)

        # Parse structured response
        return self._parse_grounded_response(raw_response, context_chunks)

    # ── Internal ─────────────────────────────────────────────────────────

    def _build_grounded_prompt(
        self, query: str, context: str, system_prompt: str
    ) -> str:
        return f"""You are a precise document analysis assistant. Your responses must be STRICTLY grounded in the provided context.

{system_prompt}

## CRITICAL RULES:
1. ONLY use information explicitly present in the context below.
2. If the answer is not in the context, respond EXACTLY with: "Information not found in the document."
3. Do NOT infer, speculate, or use external knowledge.
4. Cite the source numbers [Source N] when referencing information.
5. If only partial information is available, state what IS available and note what is missing.

## CONTEXT (Retrieved from document):
{context}

## USER QUESTION:
{query}

## RESPONSE FORMAT:
Provide your answer in the following JSON format:
{{
    "answer": "<your grounded response>",
    "confidence": <0.0 to 1.0 confidence score>,
    "sources_used": [<list of source numbers used, e.g. 1, 2, 3>],
    "grounded": <true if answer is fully grounded in context, false otherwise>
}}

Respond with ONLY the JSON object."""

    def _parse_grounded_response(
        self, raw_response: str, context_chunks: list[dict]
    ) -> dict:
        """Parse the structured JSON response from Gemini."""
        fallback = {
            "answer": "Information not found in the document.",
            "confidence": 0.0,
            "sources_used": [],
            "grounded": False,
        }

        if not raw_response:
            return fallback

        try:
            # Extract JSON from response
            text = raw_response.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            parsed = json.loads(text)

            # Validate grounding
            answer = parsed.get("answer", "").strip()
            if not answer or "not found" in answer.lower():
                return fallback

            return {
                "answer": answer,
                "confidence": float(parsed.get("confidence", 0.5)),
                "sources_used": parsed.get("sources_used", []),
                "grounded": bool(parsed.get("grounded", True)),
            }
        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            logger.warning(f"Failed to parse Gemini JSON response: {e}")
            if raw_response.strip():
                return {
                    "answer": raw_response.strip(),
                    "confidence": 0.3,
                    "sources_used": [],
                    "grounded": True,
                }
            return fallback

    def _build_extractive_fallback(self, query: str, context_chunks: list[dict]) -> dict:
        """Return a grounded extractive answer when Gemini generation is unavailable."""
        if not context_chunks:
            return {
                "answer": "Information not found in the document.",
                "confidence": 0.0,
                "sources_used": [],
                "grounded": False,
                "generation_mode": "no_context",
            }

        snippets = []
        sources_used = []
        for index, chunk in enumerate(context_chunks[:3], 1):
            text = self._clean_fallback_snippet(chunk.get("text") or "")
            if not text:
                continue
            if len(text) > 360:
                text = text[:357].rstrip() + "..."
            snippets.append(f"[Source {index}] {text}")
            sources_used.append(index)

        if not snippets:
            return {
                "answer": "Information not found in the document.",
                "confidence": 0.0,
                "sources_used": [],
                "grounded": False,
                "generation_mode": "empty_context",
            }

        return {
            "answer": (
                "Gemini generation is currently unavailable, so I am showing the most relevant "
                "grounded passages retrieved from the indexed document:\n\n"
                + "\n\n".join(snippets)
            ),
            "confidence": 0.42,
            "sources_used": sources_used,
            "grounded": True,
            "generation_mode": "extractive_fallback",
        }

    @staticmethod
    def _clean_fallback_snippet(text: str) -> str:
        """Normalize extracted PDF text for readable fallback answers."""
        text = (
            text.replace("â", "-")
            .replace("â", "-")
            .replace("â¢", "-")
            .replace("â€™", "'")
            .replace("â€œ", '"')
            .replace("â€", '"')
        )
        text = " ".join(text.split())
        if text and text[0].islower():
            import re
            heading = re.search(r"\b[A-Z][A-Z0-9 &]{2,}\b", text[:180])
            if heading:
                text = text[heading.start():]
        return text
