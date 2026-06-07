"""
FastAPI Backend – High-performance production gateway for PageIndex Hybrid RAG.

Provides:
  - REST endpoints for document ingestion, grounded queries, status monitoring, and metrics.
  - Async background ingestion with real-time SSE progress streaming.
  - Per-stage diagnostic timing for parsing, embedding, indexing, retrieval, and LLM.
  - Automatic error handling with clean HTTP responses.
  - Static file routing for the gorgeous responsive Web UI.
"""

import asyncio
import json
import logging
import os
import platform
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import psutil

from pipeline import HybridRAGPipeline
from utils.helpers import setup_logging

# Configure logging
setup_logging(os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)
START_TIME = time.time()
REQUEST_COUNT = 0
ERROR_COUNT = 0


def _env_list(name: str, default: str) -> list[str]:
    value = os.getenv(name, default)
    return [item.strip() for item in value.split(",") if item.strip()]


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
CORS_ORIGINS = _env_list("CORS_ORIGINS", "*")
CORS_ALLOW_CREDENTIALS = _env_bool("CORS_ALLOW_CREDENTIALS", False) and CORS_ORIGINS != ["*"]
PERSIST_UPLOADS = _env_bool("PERSIST_UPLOADS", False)
GEMINI_PARSE_MODEL = os.getenv("GEMINI_PARSE_MODEL", "gemini-2.5-flash")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en")
MAX_CHUNK_TOKENS = int(os.getenv("MAX_CHUNK_TOKENS", "256"))

# Initialize FastAPI app
app = FastAPI(
    title="PageIndex Enterprise RAG Portal",
    description="Scalable grounded QA platform for deep document indexation.",
    version="3.0.0",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_logging(request: Request, call_next):
    global REQUEST_COUNT, ERROR_COUNT
    REQUEST_COUNT += 1
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.time()
    try:
        response = await call_next(request)
    except Exception:
        ERROR_COUNT += 1
        elapsed_ms = round((time.time() - start) * 1000, 2)
        logger.exception(
            "request_id=%s %s %s -> 500 %.2fms",
            request_id,
            request.method,
            request.url.path,
            elapsed_ms,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": request_id},
            headers={"X-Request-ID": request_id, "X-Process-Time-Ms": str(elapsed_ms)},
        )
    elapsed_ms = round((time.time() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    response.headers["X-Request-ID"] = request_id
    if response.status_code >= 500:
        ERROR_COUNT += 1
    logger.info(
        "request_id=%s %s %s -> %s %.2fms",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response

# Directories
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./workspace_documents"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(os.getenv("STATIC_DIR", "./app/static"))
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Shared in-memory pipeline singleton
pipeline = HybridRAGPipeline(
    parsing_model=GEMINI_PARSE_MODEL,
    gemini_model=GEMINI_CHAT_MODEL,
    embedding_model=EMBEDDING_MODEL,
    max_chunk_tokens=MAX_CHUNK_TOKENS,
)
ingestion_lock = asyncio.Lock()


@app.on_event("startup")
async def validate_startup():
    if not os.getenv("GEMINI_API_KEY"):
        logger.error("Missing required environment variable: GEMINI_API_KEY")
    logger.info(
        "Startup validation complete: upload_dir=%s static_dir=%s max_upload_mb=%s parse_model=%s chat_model=%s embedding_model=%s",
        UPLOAD_DIR.resolve(),
        STATIC_DIR.resolve(),
        MAX_UPLOAD_MB,
        GEMINI_PARSE_MODEL,
        GEMINI_CHAT_MODEL,
        EMBEDDING_MODEL,
    )

# ── In-Memory Job Store ──────────────────────────────────────────────────────
# Maps job_id -> job state dict
_jobs: Dict[str, Dict[str, Any]] = {}


def _make_job() -> dict:
    return {
        "status": "queued",      # queued | running | done | error
        "stage": "",
        "stage_index": 0,        # 0-8 matching the 9 pipeline stages
        "percent": 0,
        "eta_seconds": None,
        "timings": {},           # stage -> elapsed_ms
        "error": None,
        "result": None,
        "events": [],            # buffered SSE event dicts
        "start_time": None,
    }


STAGES = [
    "Uploading Document",
    "Parsing Document",
    "Building Tree Structure",
    "Chunking Content",
    "Generating Embeddings",
    "Creating FAISS Index",
    "Creating BM25 Index",
    "Retrieval Processing",
    "Finalizing",
]

STAGE_PERCENTS = [5, 15, 30, 45, 60, 72, 82, 92, 100]


def _push_event(job: dict, stage_index: int, extra: dict = None):
    """Append an SSE event dict to the job's event buffer."""
    elapsed_total = (time.time() - job["start_time"]) * 1000 if job["start_time"] else 0
    stage = STAGES[stage_index]
    percent = STAGE_PERCENTS[stage_index]

    # Simple ETA: extrapolate from elapsed / percent
    eta = None
    if percent and percent < 100 and elapsed_total > 0:
        eta = round((elapsed_total / percent) * (100 - percent) / 1000, 1)

    event = {
        "stage": stage,
        "stage_index": stage_index,
        "percent": percent,
        "elapsed_ms": round(elapsed_total),
        "eta_seconds": eta,
        "timings": dict(job["timings"]),
        "status": job["status"],
        "error": job["error"],
    }
    if extra:
        event.update(extra)
    job["events"].append(event)
    job["stage"] = stage
    job["stage_index"] = stage_index
    job["percent"] = percent
    job["eta_seconds"] = eta


def _validate_upload_name(filename: Optional[str]) -> str:
    original_filename = Path(filename or "").name
    if not original_filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
    if not original_filename.lower().endswith((".pdf", ".md", ".markdown")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload a PDF or Markdown file.",
        )
    return original_filename


async def _save_upload_file(file: UploadFile, destination: Path) -> int:
    total = 0
    with open(destination, "wb") as buf:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                destination.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum upload size is {MAX_UPLOAD_MB} MB.",
                )
            buf.write(chunk)
    await file.close()
    return total


async def _run_ingestion(job_id: str, file_path: str, filename: str):
    """Background coroutine: runs the full ingestion pipeline, pushing SSE events."""
    job = _jobs[job_id]
    job["status"] = "running"
    job["start_time"] = time.time()

    def t_start():
        return time.time()

    def t_end(t0, label):
        ms = round((time.time() - t0) * 1000, 1)
        job["timings"][label] = ms
        return ms

    try:
        # Stage 0: Upload done (file already written before job creation)
        _push_event(job, 0)
        await asyncio.sleep(0.05)

        # Stage 1: Parse document
        _push_event(job, 1)
        t0 = t_start()
        loop = asyncio.get_event_loop()
        doc = await loop.run_in_executor(None, pipeline.parser.parse, file_path)
        doc["doc_name"] = filename
        pipeline._documents.append(doc)
        t_end(t0, "parsing_ms")
        _push_event(job, 2, {"doc_name": doc.get("doc_name", filename)})

        # Stage 3: Chunk
        _push_event(job, 3)
        t0 = t_start()
        chunks = await loop.run_in_executor(None, pipeline.chunker.chunk_document, doc)
        pipeline._chunks.extend(chunks)
        t_end(t0, "chunking_ms")
        await asyncio.sleep(0.05)

        # Stage 4: Embed
        _push_event(job, 4)
        t0 = t_start()
        # Embeddings are computed before indexing so timings can be reported separately.
        texts = [c.get("text", "") for c in chunks]
        embeddings = await loop.run_in_executor(
            None, pipeline.embedding_manager.encode, texts
        )
        t_end(t0, "embedding_ms")

        # Stage 5: FAISS index
        _push_event(job, 5)
        t0 = t_start()
        await loop.run_in_executor(
            None, pipeline.retriever.index_chunks, chunks, embeddings
        )
        pipeline._is_indexed = True
        t_end(t0, "faiss_ms")

        # Stage 6: BM25 index (already done inside retriever, capture timing label)
        _push_event(job, 6)
        job["timings"]["bm25_ms"] = job["timings"].get("faiss_ms", 0)  # BM25 builds alongside FAISS
        await asyncio.sleep(0.05)

        # Stage 7: Retrieval warm-up (optional validation pass)
        _push_event(job, 7)
        await asyncio.sleep(0.05)

        # Stage 8: Done
        elapsed_total = round((time.time() - job["start_time"]) * 1000, 1)
        job["result"] = {
            "doc_name": doc["doc_name"],
            "doc_type": doc["doc_type"],
            "doc_description": doc.get("doc_description", ""),
            "chunks_generated": len(chunks),
            "total_index_size": pipeline.retriever.size,
            "ingestion_time_ms": elapsed_total,
            "timings": dict(job["timings"]),
            "success": True,
        }
        job["status"] = "done"
        job["timings"]["total_ms"] = elapsed_total
        _push_event(job, 8, {"result": job["result"]})
        if not PERSIST_UPLOADS:
            Path(file_path).unlink(missing_ok=True)

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        logger.error(f"[job={job_id}] Ingestion error: {e}")
        # Push error event at current stage
        event = {
            "stage": job["stage"],
            "stage_index": job["stage_index"],
            "percent": job["percent"],
            "elapsed_ms": round((time.time() - job["start_time"]) * 1000) if job["start_time"] else 0,
            "eta_seconds": None,
            "timings": dict(job["timings"]),
            "status": "error",
            "error": str(e),
        }
        job["events"].append(event)

        # Clean up uploaded file
        try:
            Path(file_path).unlink(missing_ok=True)
        except Exception:
            pass


# ── Pydantic Request Models ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    use_cache: Optional[bool] = True


# ── REST Endpoints ─────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    """Return status of the ingestion pipeline and models."""
    try:
        status = pipeline.get_pipeline_status()
        status["success"] = True
        return status
    except Exception as e:
        logger.error(f"Error checking system status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/start")
async def start_ingestion(file: UploadFile = File(...)):
    """
    Upload a file and start async ingestion. Returns a job_id immediately.
    Clients should then SSE-stream /api/ingest/progress/{job_id}.
    """
    original_filename = _validate_upload_name(file.filename)

    job_id = str(uuid.uuid4())
    temp_path = UPLOAD_DIR / f"{job_id}_{original_filename}"

    # Write file to disk synchronously (fast – just I/O)
    await _save_upload_file(file, temp_path)

    # Create job and fire background task
    job = _make_job()
    _jobs[job_id] = job
    logger.info(f"[job={job_id}] Ingestion job created for: {original_filename}")

    async def locked_ingestion():
        async with ingestion_lock:
            await _run_ingestion(job_id, str(temp_path), original_filename)

    asyncio.create_task(locked_ingestion())

    return {"job_id": job_id, "filename": original_filename}


@app.get("/api/ingest/progress/{job_id}")
async def ingest_progress(job_id: str):
    """
    Server-Sent Events stream for ingestion progress.
    Streams events until the job completes or errors.
    """
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def event_generator():
        job = _jobs[job_id]
        sent = 0
        timeout = 300  # 5-minute max
        deadline = time.time() + timeout

        while time.time() < deadline:
            events = job["events"]
            while sent < len(events):
                evt = events[sent]
                yield f"data: {json.dumps(evt)}\n\n"
                sent += 1

            if job["status"] in ("done", "error"):
                break

            await asyncio.sleep(0.25)

        # Sentinel
        yield f"data: {json.dumps({'status': job['status'], 'done': True})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/ingest/result/{job_id}")
async def ingest_result(job_id: str):
    """Fetch the final result of a completed ingestion job."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    job = _jobs[job_id]
    if job["status"] == "error":
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {job['error']}")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Job still running.")
    return job["result"]


# Legacy sync endpoint kept for CLI compatibility
@app.post("/api/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Legacy sync ingest – kept for CLI and backward compatibility."""
    original_filename = _validate_upload_name(file.filename)
    temp_path = UPLOAD_DIR / f"{uuid.uuid4()}_{original_filename}"
    try:
        await _save_upload_file(file, temp_path)

        logger.info(f"Triggering ingestion via RAG pipeline for: {original_filename}")
        result = pipeline.ingest(str(temp_path))
        result["doc_name"] = original_filename
        result["success"] = True
        if not PERSIST_UPLOADS:
            temp_path.unlink(missing_ok=True)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to ingest file {original_filename}: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/api/query")
async def query_pipeline(req: QueryRequest):
    """Answer a user question based on the ingested context."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, lambda: pipeline.query(req.question, use_cache=req.use_cache)
        )
        return response
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/api/metrics")
async def get_metrics():
    """Fetch live aggregate quality and performance metrics."""
    try:
        metrics = pipeline.evaluator.get_aggregate_metrics()
        return metrics
    except Exception as e:
        logger.error(f"Failed to fetch metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/monitoring")
async def get_monitoring():
    """Return operational metrics for uptime monitoring."""
    process = psutil.Process(os.getpid())
    memory = process.memory_info()
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "requests_total": REQUEST_COUNT,
        "errors_total": ERROR_COUNT,
        "memory_rss_mb": round(memory.rss / 1024 / 1024, 2),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "python_version": platform.python_version(),
        "documents_ingested": len(pipeline._documents),
        "chunks_indexed": len(pipeline._chunks),
        "index_size": pipeline.retriever.size,
        "jobs_total": len(_jobs),
        "jobs_running": sum(1 for job in _jobs.values() if job["status"] in {"queued", "running"}),
    }


@app.post("/api/clear")
async def clear_cache():
    """Flush RAG query cache and reset indexes."""
    try:
        pipeline.cache.clear()
        pipeline.embedding_manager.clear_cache()
        pipeline.retriever.reset()
        pipeline._documents.clear()
        pipeline._chunks.clear()
        pipeline._is_indexed = False
        return {"success": True, "message": "Pipeline caches cleared successfully."}
    except Exception as e:
        logger.error(f"Cache flush failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    """Simple readiness probe for the frontend dashboard and deployment load balancers."""
    return {"status": "ok", "version": app.version}


@app.get("/api/ready")
async def readiness_check():
    """Readiness probe with deployment and pipeline diagnostics."""
    return {
        "status": "ready",
        "version": app.version,
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "max_upload_mb": MAX_UPLOAD_MB,
        "persist_uploads": PERSIST_UPLOADS,
        "cors_origins": CORS_ORIGINS,
        "required_env": {
            "gemini_api_key": bool(os.getenv("GEMINI_API_KEY")),
        },
        "models": {
            "parse": GEMINI_PARSE_MODEL,
            "chat": GEMINI_CHAT_MODEL,
            "embedding": EMBEDDING_MODEL,
        },
        "pipeline": pipeline.get_pipeline_status(),
    }


# ── Static Assets ─────────────────────────────────────────────────────────

@app.get("/")
async def get_portal():
    from fastapi.responses import FileResponse
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {
        "status": "online",
        "message": "PageIndex API is active. Web portal frontend files are missing in app/static.",
    }


@app.get("/app")
async def get_dashboard():
    from fastapi.responses import FileResponse
    dashboard_path = STATIC_DIR / "dashboard.html"
    if dashboard_path.exists():
        return FileResponse(dashboard_path)
    return {
        "status": "online",
        "message": "PageIndex API is active. Dashboard frontend files are missing in app/static.",
    }


@app.get("/page-index-vectorless-rag")
async def get_branded_dashboard():
    return await get_dashboard()


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
