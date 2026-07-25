"""FastAPI application entrypoint."""

from fastapi import FastAPI

from .config import get_settings
from .logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title=settings.app_name)

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok", "environment": settings.env}

    return app


app = create_app()
