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

The current implementation includes configuration, logging, a minimal FastAPI app factory with a health endpoint, normalized source loading for Markdown and text documents, structure-aware document chunking, a provider-isolated embeddings layer with batching and caching, local Chroma-backed indexing with idempotent upserts, retrieval with lexical-aware reranking and source diversity limits, and prompt-driven answer generation with explicit context budgeting and a no-context fallback.

The pipeline layer now composes ingestion and query answering end to end, so the core RAG flow can be exercised without the HTTP API.

## Current indexing flow

1. Discover and load supported source files.
2. Normalize source text and preserve stable source metadata.
3. Chunk each source document with heading-aware boundaries and stable chunk IDs.
4. Embed chunk content through the embedding service abstraction.
5. Upsert embedded chunks into the local Chroma collection.

## Query-time quality controls

- Query text is normalized before embedding and prompt construction.
- Embeddings are normalized to unit vectors, cached by normalized text, and sent in batches.
- Retrieval uses vector similarity plus a lexical overlap signal to reduce false positives from embedding drift.
- Retrieved context is capped by both total prompt budget and per-chunk budget before generation.
- Results are diversified with a per-source chunk cap so one document does not dominate the answer context.

## Recommended tuning

- Raise `RAG_CHUNK_SIZE` only when documents are dense and internally coherent; otherwise retrieval precision usually degrades.
- Increase `RAG_RETRIEVAL_CANDIDATE_MULTIPLIER` when you want the lexical reranker to inspect more neighbors.
- Lower `RAG_RETRIEVAL_MAX_CHUNKS_PER_SOURCE` when answers overfit one file.
- Lower `RAG_PROMPT_MAX_CONTEXT_CHARS` if generation latency matters more than recall.
- Increase `RAG_EMBEDDING_BATCH_SIZE` only if the embedding provider and network path can tolerate larger requests.

## API endpoints

- `GET /health` returns basic service status.
- `POST /ingest` indexes supported files from a local path.
- `POST /query` runs retrieval plus grounded answer generation.

If provider-backed services are not configured, `POST /ingest` and `POST /query` return a `503` with a clear configuration error while `GET /health` still works.

## Architecture reference

See `docs/ARCHITECTURE.md` for component boundaries, data flow, and design tradeoffs.




