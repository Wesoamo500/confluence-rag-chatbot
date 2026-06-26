from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.ingestion import IngestionPipeline
from app.logging_config import configure_logging
from app.rag import RagPipeline
from app.services.ai_client import AIClient
from app.services.confluence import ConfluenceClient
from app.services.job_manager import IngestionJobManager, RedisJobManager
from app.services.storage import Storage
from app.services.vector_store import QdrantVectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    storage = Storage(settings)
    storage.create_schema()

    vector_store = QdrantVectorStore(settings)

    app.state.settings = settings
    app.state.storage = storage
    app.state.vector_store = vector_store
    app.state.ai_client = None
    app.state.rag_pipeline = None
    app.state.ingestion_pipeline = None
    app.state.ingestion_error = None
    app.state.ingestion_jobs = (
        RedisJobManager(settings.redis_url)
        if settings.redis_url
        else IngestionJobManager()
    )

    ai_client = None
    try:
        ai_client = AIClient(settings)
        app.state.ai_client = ai_client
        app.state.rag_pipeline = RagPipeline(settings, ai_client, vector_store)
    except ValueError as exc:
        app.state.ingestion_error = str(exc)

    if ai_client is not None:
        try:
            app.state.ingestion_pipeline = IngestionPipeline(
                settings,
                ConfluenceClient(settings),
                ai_client,
                vector_store,
                storage,
            )
        except Exception as exc:
            app.state.ingestion_error = f"{exc.__class__.__name__}: {exc}"

    try:
        yield
    finally:
        if ai_client is not None:
            await ai_client.close()
        await vector_store.close()
        await app.state.ingestion_jobs.close()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(router, prefix="/api")
    return app


app = create_app()
