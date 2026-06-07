# 🚀 PageIndex Enterprise Hybrid RAG Platform

PageIndex is a **production-ready, enterprise-grade Hybrid RAG (Retrieval-Augmented Generation)** platform that converts complex unstructured PDFs and Markdown structures into structured indexations for grounded, zero-hallucination question-answering.

Built as an extension to the advanced **PageIndex** table-of-contents structural parser, this platform introduces multi-layered query routing, reciprocal rank fusion (RRF), cross-encoder semantic reranking, and deep citation checks using Google Gemini 1.5 Flash.

---

## 💎 Platform Architecture & Data Pipeline

```
                              [ User Uploads Document ]
                                          │
                                          ▼
                         [ parser/DocumentParser Engine ]
                                          │
                                          ▼
                         [ parser/StructuredChunker ]
                     (256-token overlapping segments + MD5 dedup)
                                          │
                     ┌────────────────────┴────────────────────┐
                     ▼                                         ▼
            [ FAISS Vector Store ]                    [ Okapi BM25 Index ]
        (BAAI/bge-small-en embeddings)              (Sparse exact keyword match)
                     │                                         │
                     └────────────────────┬────────────────────┘
                                          ▼
                          [ retrieval/HybridRetriever ]
                             (Reciprocal Rank Fusion)
                                          │
                                          ▼
                           [ reranker/CrossEncoderReranker ]
                             (ms-marco-MiniLM-L-6-v2)
                                          │
                                          ▼
                           [ llm/GeminiGroundedGenerator ]
                      (Strict context-only reasoning rules)
                                          │
                                          ▼
                        [ Fully Citation-Attributed Answer ]
```

---

## 🛠️ Technical Stack Specs

* **LLM Engine**: Google Gemini 1.5 Flash (via modern `google-genai` SDK)
* **Embedding Model**: `BAAI/bge-small-en` (384-dimensional dense vectors via `sentence-transformers`)
* **Vector Index**: FAISS (IndexFlatIP for fast cosine similarity search)
* **Keyword Index**: Okapi BM25 (via `rank-bm25`)
* **Semantic Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
* **Backend API**: FastAPI (high-performance asynchronous gateway)
* **Frontend Portal**: Premium glassmorphic SPA (HTML5 / Vanilla CSS3 / Reactive ES6 JS)
* **Quality Assurance**: `RAGEvaluator` with JSONL metrics persistence

---

## 📁 Repository Directory Structure

```
PageIndex-main/
├── pageindex/              # ← PRESERVED: Original PageIndex engine files
├── parser/                 # ← Unified document parsing & segmenting logic
├── embeddings/             # ← Embedding managers & persistent numpy caches
├── retrieval/              # ← Vector similarity and keyword indices
├── reranker/               # ← Cross-encoder neural rerankers
├── llm/                    # ← Modern future-proof Gemini SDK connections
├── prompts/                # ← Centralised grounding prompts & system rules
├── evaluation/             # ← Diagnostic systems & metrics logging
├── cache/                  # ← Multi-stage cache systems (embeddings + query)
├── app/                    # ← Web portal static files and FastAPI entry
│   ├── main.py             #    API server
│   └── static/             #    Beautiful UI files (index.html, style.css, app.js)
├── app.py                  # ← CLI pipeline orchestrator
├── requirements.txt        # ← Updated dependencies
├── .env                    # ← API Keys and secure configs
└── README.md               # ← This documentation
```

---

## ⚡ Quickstart Deployment

### 1. Prerequisite Installations

Ensure you have Python 3.10+ installed on your system.

```bash
# Clone the repository
cd PageIndex-main

# Install production-ready modules
pip install -r requirements.txt
```

### 2. Configure Credentials

Create or open the `.env` file in the root directory:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Launching the Web Portal

Spin up the FastAPI server on local port `8000`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser and navigate to **`http://localhost:8000`** to access the stunning enterprise control panel!

---

## 🤖 Visual Feature Guide

### 📂 Drag & Drop Upload
Upload PDF or Markdown structures directly through the upload zone. An active step-by-step pipeline visualizes the indexation progress:
1. **Upload**: Streaming document binary.
2. **PageIndex Parsing**: Extracting structural tree representations.
3. **FAISS & BM25**: Vectorizing, indexing, and persistent numpy caching.
4. **Ready**: System enabled to respond.

### 💬 Grounded Q&A Chat
Interact with your documents with absolute protection against hallucinations. Responses cite precise document sources in bracketed tags (e.g. `[Source 1]`). If a query is outside the context, the system responds exactly with `"Information not found in the document."`

### 🔍 Grounded Source Inspector
Clicking on any citation tag (e.g. `[Source 1]`) in the chat response instantly updates the inspector panel, visualizing the original segment text block, exact page citations, and metadata paths.

### 📊 Quality Analytics Gauges
Monitor pipeline performance dynamically in real time:
* **Retrieval Precision**: Evaluates retrieval accuracy.
* **Retrieval Relevance**: Average similarity coefficients.
* **Hallucination Rate**: Identifies ungrounded content.
* **Answer Confidence**: Self-reported LLM confidence scores.

---

## ⚙️ Configuration Customization

All primary configurations are fully modular and can be tweaked in the shared `HybridRAGPipeline` class:

| Config Parameter | Default | Purpose |
|-----------------|---------|---------|
| `parsing_model` | `gemini-2.5-flash` | Model for parsing structure nodes |
| `gemini_model` | `gemini-2.5-flash` | LLM for generating grounded answers |
| `embedding_model`| `BAAI/bge-small-en` | High-efficiency dense vector generator |
| `max_chunk_tokens`| `256` | Token count limits per segment |
| `vector_weight` | `0.6` | Retrieval importance multiplier for FAISS |
| `keyword_weight` | `0.4` | Retrieval importance multiplier for BM25 |

---

## 🛡️ Hallucination Defense Matrix

The system implements the **industry standard 5-point grounding check**:
1. **Strict Context Constraints**: System prompts explicitly strip external knowledge access.
2. **Source Attribution Mandatory**: Generates a zero score if cites cannot be verified.
3. **Strict Fallback Rules**: Enforces fallback string return on uncertainty.
4. **Programmatic Validation**: Automatically inspects model JSON parses.
5. **Self-Reported Dials**: Diagnostic evaluation scores flagged per request.

---

## 📜 Developer Notes & Backward Compatibility

> [!IMPORTANT]
> The entire system is built to maintain **100% backward compatibility** with the original PageIndex CLI parser workflow. The central structural nodes and parsing parameters inside `pageindex/` remain completely unchanged.
