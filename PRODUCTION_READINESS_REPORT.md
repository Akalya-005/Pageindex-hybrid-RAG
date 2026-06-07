# Production Readiness Report

Generated: 2026-06-07

## Deployment Target

- Recommended platform: Render Web Service
- Runtime: Docker
- HTTPS: Provided by Render managed TLS
- Health check: `/api/health`
- Readiness check: `/api/ready`
- Monitoring endpoint: `/api/monitoring`
- Blueprint: `render.yaml`

## Completed Fixes

- Fixed Gemini grounded-response JSON parsing so valid model responses are used.
- Added request IDs, structured request logging, process metrics, and error counting.
- Added startup validation and readiness diagnostics for required environment variables and model names.
- Moved model names, chunk sizing, upload paths, and static paths to environment variables.
- Serialized ingestion jobs around the shared in-memory FAISS/BM25 indexes.
- Removed duplicate embedding work during async ingestion.
- Fixed BM25 indexing so newly ingested documents append to the corpus instead of replacing earlier documents.
- Cleaned dashboard-visible mojibake and non-English glyph rendering.
- Improved responsive layout guards for mobile, tablet, laptop, and desktop.
- Added click, touch, keyboard, drag-and-drop, retry, error, loading, and success upload states.
- Updated Docker and Render config to use persistent mounted data paths.

## Local Validation

- Health endpoint: passed.
- Readiness endpoint: passed.
- Dashboard loads: passed.
- Visible UI text English-only: passed.
- Horizontal overflow checks at 1366x768, 1024x768, 768x1024, and 390x844: passed.
- Upload document: passed with `validation_sample.md`.
- Parse document: passed.
- Generate chunks: passed.
- Create embeddings: passed.
- Build FAISS/BM25 indexes: passed.
- Query document: passed.
- Verify citation: passed with `[Source 1]`.
- Verify source inspection: passed; inspector showed `validation_sample.md` and the exact passage.

## Deployment Status

Deployment is prepared but not completed from this machine because no production hosting credential is available.

Observed environment:

- Render CLI/token: not available.
- Railway/Fly/Netlify CLI/token: not available.
- Docker CLI: not installed.
- Git repository metadata/remote: not present in this folder.
- Vercel CLI: installed and authenticated, but Vercel is not suitable for this Dockerized long-running ML backend with in-memory indexes and persistent upload/cache needs.

## Required To Publish Permanent URL

1. Push this project to a Git repository or provide a Render API key/service access.
2. Create a Render Web Service from `render.yaml`.
3. Set `GEMINI_API_KEY` as a secret environment variable.
4. Deploy the Docker service on a paid always-on plan with the configured persistent disk.
5. Run the same validation checklist against the Render HTTPS URL.
