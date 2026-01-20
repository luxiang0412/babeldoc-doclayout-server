import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from server.config import get_settings
from server.model_manager import ModelManager
from server.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - load model on startup."""
    settings = get_settings()
    model_manager = ModelManager(settings)
    model_manager.load_model(settings)

    yield

    # Cleanup (if needed)
    logger.info("Shutting down server")


def create_app() -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="DocLayout-YOLO Server",
        description="Document layout detection using DocLayout-YOLO for BabelDOC",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.include_router(router)

    return app


app = create_app()


def main():
    """Run the server."""
    settings = get_settings()
    logger.info(f"Starting server on {settings.host}:{settings.port}")

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        workers=1,  # Single worker for GPU
        log_level="info",
    )


if __name__ == "__main__":
    main()
