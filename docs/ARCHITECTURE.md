# RAG Architecture

This project implements a modular retrieval-augmented generation pipeline with clear component boundaries.

## Components

1. `loaders.py`
   Discovers supported source files (`.md`, `.txt`) in deterministic order and loads raw documents with stable source metadata.
2. `chunking.py`
   Splits source documents into reproducible overlapping chunks with stable chunk IDs and provenance metadata.
3. `embeddings.py`
   Defines the embedding provider contract and the application-facing embedding service. The production adapter targets an OpenAI-compatible API behind a thin abstraction.
4. `vector_store.py`
   Persists embeddings in a local Chroma collection and exposes count, fetch, upsert, and query operations.
5. `indexing.py`
   Coordinates chunk embedding and vector-store upserts.
6. `retrieval.py`
   Embeds queries, performs similarity search, translates distance to score, and returns scored retrieved chunks.
7. `prompts.py` and `llm.py`
   Build grounded prompts, derive citations from retrieved metadata, and generate answers. When there is no retrieval context, the system returns a deliberate fallback instead of asking the model to improvise.
8. `pipeline.py`
   Composes ingestion and query answering end to end without duplicating lower-level logic.
9. `api.py`
   Exposes `health`, `ingest`, and `query` over FastAPI with lazy provider-backed pipeline construction.

## Data flow

### Ingestion

1. Discover source files.
2. Load source documents.
3. Chunk documents.
4. Embed chunks.
5. Upsert embedded chunks into Chroma.

### Query answering

1. Embed the query.
2. Retrieve top-k chunks from Chroma.
3. Apply score filtering.
4. Build a grounded prompt from retrieved chunks.
5. Generate an answer or return a no-context fallback.

## Design choices

- Chroma was chosen for the first milestone because it keeps local setup small.
- Provider-backed embedding and generation are isolated behind protocols so local adapters can be added later without rewriting orchestration code.
- Chunk IDs and source metadata are stable so re-indexing is idempotent and citations stay explainable.
- The API layer is intentionally thin and is tested through dependency overrides to keep business logic out of routes.

## Current limitations

- The default production adapters require `OPENAI_API_KEY`.
- Initial ingestion supports Markdown and text files only.
- There is no reranking, authentication, or UI in this milestone.