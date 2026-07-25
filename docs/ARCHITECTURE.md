# RAG Architecture

This project implements a modular retrieval-augmented generation pipeline with clear component boundaries.

## Components

1. `loaders.py`
   Discovers supported source files (`.md`, `.txt`) in deterministic order, normalizes raw text, and loads documents with stable source metadata and content hashes.
2. `chunking.py`
   Splits source documents into reproducible overlapping chunks with stable chunk IDs, provenance metadata, section-heading carryover, and chunk hashes.
3. `embeddings.py`
   Defines the embedding provider contract and the application-facing embedding service. The service normalizes whitespace, batches requests, caches duplicate texts, and normalizes vectors to improve consistency before the vectors hit retrieval.
4. `vector_store.py`
   Persists embeddings in a local Chroma collection and exposes count, fetch, upsert, and query operations.
5. `indexing.py`
   Coordinates chunk embedding and vector-store upserts.
6. `retrieval.py`
   Embeds normalized queries, performs similarity search, reranks candidates with a lexical overlap signal, and applies per-source diversity limits before returning scored retrieved chunks.
7. `prompts.py` and `llm.py`
   Build grounded prompts, derive citations from retrieved metadata, constrain context size before generation, and return a deliberate fallback instead of asking the model to improvise when grounding is weak.
8. `pipeline.py`
   Composes ingestion and query answering end to end without duplicating lower-level logic.
9. `api.py`
   Exposes `health`, `ingest`, and `query` over FastAPI with lazy provider-backed pipeline construction.

## Data flow

### Ingestion

1. Discover source files.
2. Load source documents.
3. Normalize raw content and annotate source metadata.
4. Chunk documents with structure-aware boundaries.
5. Embed chunks with batching, caching, and vector normalization.
6. Upsert embedded chunks into Chroma.

### Query answering

1. Embed the query.
2. Retrieve an expanded candidate set from Chroma.
3. Rerank candidates with lexical overlap and apply source diversity limits.
4. Apply score filtering.
5. Build a grounded prompt from retrieved chunks within a context budget.
5. Generate an answer or return a no-context fallback.

## Design choices

- Chroma was chosen for the first milestone because it keeps local setup small.
- Provider-backed embedding and generation are isolated behind protocols so local adapters can be added later without rewriting orchestration code.
- Chunk IDs and source metadata are stable so re-indexing is idempotent and citations stay explainable.
- Retrieval does not trust embedding distance alone; a lightweight lexical reranker helps recover when vector neighborhoods are noisy.
- The API layer is intentionally thin and is tested through dependency overrides to keep business logic out of routes.

## Current limitations

- The default production adapters require `OPENAI_API_KEY`.
- Initial ingestion supports Markdown and text files only.
- The current reranker is intentionally lightweight and not a replacement for a dedicated cross-encoder reranker in a larger system.
- There is no authentication or UI in this milestone.