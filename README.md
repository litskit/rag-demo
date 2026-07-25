# RAG System

This repository contains a modular retrieval-augmented generation system.

## Initial architecture

The first milestone uses:

- FastAPI for the service surface
- Chroma for local vector storage
- OpenAI-compatible embeddings and generation through thin adapters
- Markdown and text file ingestion as the initial corpus scope

## Project layout

```text
src/rag/
  config.py
  logging.py
  api.py
  documents.py
  loaders.py
tests/
```

## Local setup

1. Create a virtual environment.
2. Install the package with development dependencies:

   ```bash
   python3 -m pip install -e ".[dev]"
   ```

3. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` if you want provider-backed functionality.

## Run the service

```bash
. .venv/bin/activate
uvicorn rag.api:app --reload
```

## Example API usage

Index local fixture documents:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path":"tests/fixtures/docs"}'
```

Query the index:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is RAG?"}'
```

## Test the project

```bash
. .venv/bin/activate
pytest
```

## Current status

The current implementation includes configuration, logging, a minimal FastAPI app factory with a health endpoint, deterministic source loading for Markdown and text documents, document chunking, a provider-isolated embeddings layer, local Chroma-backed indexing with idempotent upserts, retrieval over the persisted vector index with score filtering, and prompt-driven answer generation with an explicit no-context fallback.

The pipeline layer now composes ingestion and query answering end to end, so the core RAG flow can be exercised without the HTTP API.

## Current indexing flow

1. Discover and load supported source files.
2. Chunk each source document with stable chunk IDs.
3. Embed chunk content through the embedding service abstraction.
4. Upsert embedded chunks into the local Chroma collection.

## API endpoints

- `GET /health` returns basic service status.
- `POST /ingest` indexes supported files from a local path.
- `POST /query` runs retrieval plus grounded answer generation.

If provider-backed services are not configured, `POST /ingest` and `POST /query` return a `503` with a clear configuration error while `GET /health` still works.

## Architecture reference

See `docs/ARCHITECTURE.md` for component boundaries, data flow, and design tradeoffs.




