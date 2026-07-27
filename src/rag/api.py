"""FastAPI application entrypoint."""

import logging
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException

LOGGER = logging.getLogger(__name__)

from .config import get_settings
from .embeddings import build_embedding_service
from .indexing import IndexingService
from .llm import build_llm_service
from .logging import configure_logging
from .pipeline import RAGPipeline, build_pipeline
from .retrieval import build_retrieval_service
from .schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse
from .vector_store import build_vector_store


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title=settings.app_name)

    @lru_cache(maxsize=1)
    def _build_pipeline() -> RAGPipeline:
        embedding_service = build_embedding_service(settings=settings)
        vector_store = build_vector_store(settings=settings)
        retrieval_service = build_retrieval_service(
            embedding_service=embedding_service,
            vector_store=vector_store,
            settings=settings,
        )
        llm_service = build_llm_service(settings=settings)
        indexing_service = IndexingService(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
        return build_pipeline(
            indexing_service=indexing_service,
            retrieval_service=retrieval_service,
            llm_service=llm_service,
            settings=settings,
        )

    def get_pipeline() -> RAGPipeline:
        try:
            return _build_pipeline()
        except ValueError as error:
            LOGGER.error("Pipeline configuration error: %s", error)
            raise HTTPException(
                status_code=503,
                detail="Service not configured. Check provider API key and settings.",
            ) from error
        except Exception as error:  # pragma: no cover
            LOGGER.error("Unexpected error building pipeline: %s", error)
            raise HTTPException(
                status_code=503,
                detail="Service temporarily unavailable.",
            ) from error

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok", "environment": settings.env}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(
        request: IngestRequest,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> IngestResponse:
        try:
            result = pipeline.ingest_path(Path(request.path))
        except FileNotFoundError:
            raise HTTPException(status_code=400, detail="Ingest path not found.")
        except PermissionError:
            raise HTTPException(status_code=400, detail="Ingest path is not accessible.")
        except Exception as error:
            LOGGER.error("Ingestion error for path %s: %s", request.path, error)
            raise HTTPException(status_code=500, detail="Ingestion failed.") from error
        return IngestResponse(
            document_count=result.document_count,
            chunk_count=result.chunk_count,
        )

    @app.post("/query", response_model=QueryResponse)
    def query(
        request: QueryRequest,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> QueryResponse:
        try:
            answer = pipeline.answer(request.question)
        except Exception as error:
            LOGGER.error("Query error: %s", error)
            raise HTTPException(status_code=500, detail="Query failed.") from error
        return QueryResponse(
            answer=answer.answer,
            citations=answer.citations,
            used_context=answer.used_context,
        )

    app.state.get_pipeline_dependency = get_pipeline

    return app


app = create_app()
