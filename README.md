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

## Current status

The current implementation includes configuration, logging, a minimal FastAPI app factory with a health endpoint, deterministic source loading for Markdown and text documents, document chunking, and a provider-isolated embeddings layer. Indexing, retrieval, and generation components are implemented in later milestones.

