from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_rag_pipeline, get_storage
from app.core.security import UnsafeQueryError, sanitise_query
from app.rag import RagPipeline
from app.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    HealthResponse,
    IngestionJobResponse,
    IngestionJobStatusResponse,
    IngestCreatorRequest,
    IngestSpaceRequest,
)
from app.services.storage import Storage
from app.services.job_manager import IngestionJobManager


router = APIRouter()
logger = logging.getLogger(__name__)


def _error_detail(*, error_code: str, message: str, request_id: str) -> dict[str, str]:
    return {"error_code": error_code, "message": message, "request_id": request_id}


def _external_service_error(exc: Exception, *, operation: str, request_id: str) -> HTTPException:
    logger.exception(
        "external_service_error",
        extra={"request_id": request_id, "operation": operation, "exception_type": exc.__class__.__name__},
    )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=_error_detail(
            error_code="EXTERNAL_SERVICE_ERROR",
            message="Ingestion failed while contacting an external service. Check server logs for details.",
            request_id=request_id,
        ),
    )



def _get_ingestion_jobs(request: Request) -> IngestionJobManager:
    manager = getattr(request.app.state, "ingestion_jobs", None)
    if manager is None:
        manager = IngestionJobManager()
        request.app.state.ingestion_jobs = manager
    return manager


def _sse(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"
def _get_ingestion_pipeline(request: Request):
    ingestion_pipeline = getattr(request.app.state, "ingestion_pipeline", None)
    if ingestion_pipeline is None:
        request_id = str(uuid.uuid4())
        reason = getattr(request.app.state, "ingestion_error", None)
        logger.error("ingestion_pipeline_unavailable", extra={"request_id": request_id, "reason": reason})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_error_detail(
                error_code="INGESTION_NOT_CONFIGURED",
                message="Ingestion is not configured. Check server logs and environment settings.",
                request_id=request_id,
            ),
        )
    return ingestion_pipeline


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    checks: dict[str, str] = {}
    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store:
        try:
            checks["qdrant"] = await vector_store.health()
        except Exception as exc:  # pragma: no cover - external service dependent
            checks["qdrant"] = f"error: {exc.__class__.__name__}"

    checks["rag_pipeline"] = "configured" if getattr(request.app.state, "rag_pipeline", None) else "not configured"
    checks["ingestion_pipeline"] = (
        "configured" if getattr(request.app.state, "ingestion_pipeline", None) else "not configured"
    )
    ingestion_error = getattr(request.app.state, "ingestion_error", None)
    if ingestion_error:
        checks["ingestion_error"] = ingestion_error

    return HealthResponse(status="ok", checks=checks)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    rag: RagPipeline = Depends(get_rag_pipeline),
    storage: Storage = Depends(get_storage),
) -> ChatResponse:
    query_id = str(uuid.uuid4())
    conversation_id = request.conversation_id or str(uuid.uuid4())

    try:
        query = sanitise_query(request.query)
    except UnsafeQueryError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    chunks = await rag.retrieve(query, space_filter=request.space_filter)
    storage.log_query(
        query_id=query_id,
        conversation_id=conversation_id,
        query=query,
        retrieved_chunks=chunks,
    )

    answer, citations = await rag.answer(query, chunks)
    storage.log_answer(
        query_id=query_id,
        answer=answer,
        citation_urls=[str(citation["url"]) for citation in citations],
    )

    return ChatResponse(
        answer=answer,
        citations=citations,
        conversation_id=conversation_id,
        query_id=query_id,
    )


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    rag: RagPipeline = Depends(get_rag_pipeline),
    storage: Storage = Depends(get_storage),
) -> StreamingResponse:
    query_id = str(uuid.uuid4())
    conversation_id = request.conversation_id or str(uuid.uuid4())

    try:
        query = sanitise_query(request.query)
    except UnsafeQueryError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    async def events() -> AsyncIterator[str]:
        answer_parts: list[str] = []
        try:
            chunks = await rag.retrieve(query, space_filter=request.space_filter)
            storage.log_query(
                query_id=query_id,
                conversation_id=conversation_id,
                query=query,
                retrieved_chunks=chunks,
            )
            citations = rag.citations_for(chunks) if hasattr(rag, "citations_for") else []
            yield _sse(
                "metadata",
                {
                    "query_id": query_id,
                    "conversation_id": conversation_id,
                    "citations": citations,
                },
            )
            async for token in rag.stream_answer(query, chunks):
                answer_parts.append(token)
                yield _sse("token", token)
            answer = "".join(answer_parts)
            storage.log_answer(
                query_id=query_id,
                answer=answer,
                citation_urls=[str(citation["url"]) for citation in citations],
            )
            yield _sse("done", {"query_id": query_id, "conversation_id": conversation_id})
        except Exception as exc:
            logger.exception(
                "chat_stream_error",
                extra={"query_id": query_id, "conversation_id": conversation_id, "exception_type": exc.__class__.__name__},
            )
            yield _sse("error", {"message": "Streaming chat failed. Check server logs for details."})

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/feedback")
async def feedback(payload: FeedbackRequest, storage: Storage = Depends(get_storage)) -> dict[str, str]:
    storage.save_feedback(query_id=payload.query_id, helpful=payload.helpful, comment=payload.comment)
    return {"status": "thank you"}


@router.delete("/ingest/reset", status_code=status.HTTP_200_OK)
async def reset_ingestion_state(storage: Storage = Depends(get_storage)) -> dict[str, str]:
    """Clear the page_records sync table so all pages are re-ingested on next run."""
    with storage.connection() as conn:
        conn.execute("DELETE FROM page_records")
    return {"status": "page_records cleared"}


@router.post("/ingest/space", response_model=IngestionJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_space(request: Request, payload: IngestSpaceRequest) -> IngestionJobResponse:
    ingestion_pipeline = _get_ingestion_pipeline(request)
    manager = _get_ingestion_jobs(request)
    job = manager.create_job("ingest_space", lambda: ingestion_pipeline.ingest_space(payload.space_key))
    return IngestionJobResponse(job_id=job.job_id, operation=job.operation, status=job.status)


@router.post("/ingest/reindex/space", response_model=IngestionJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def reindex_space(request: Request, payload: IngestSpaceRequest) -> IngestionJobResponse:
    ingestion_pipeline = _get_ingestion_pipeline(request)
    manager = _get_ingestion_jobs(request)
    job = manager.create_job("reindex_space", lambda: ingestion_pipeline.reindex_space(payload.space_key))
    return IngestionJobResponse(job_id=job.job_id, operation=job.operation, status=job.status)

@router.post("/ingest/creator", response_model=IngestionJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_creator(request: Request, payload: IngestCreatorRequest) -> IngestionJobResponse:
    ingestion_pipeline = _get_ingestion_pipeline(request)
    manager = _get_ingestion_jobs(request)
    job = manager.create_job(
        "ingest_creator",
        lambda: ingestion_pipeline.ingest_creator(
            creator_account_id=payload.creator_account_id,
            space_keys=payload.space_keys,
            include_archived_spaces=payload.include_archived_spaces,
        ),
    )
    return IngestionJobResponse(job_id=job.job_id, operation=job.operation, status=job.status)


@router.post("/ingest/reindex/creator", response_model=IngestionJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def reindex_creator(request: Request, payload: IngestCreatorRequest) -> IngestionJobResponse:
    ingestion_pipeline = _get_ingestion_pipeline(request)
    manager = _get_ingestion_jobs(request)
    job = manager.create_job(
        "reindex_creator",
        lambda: ingestion_pipeline.reindex_creator(
            creator_account_id=payload.creator_account_id,
            space_keys=payload.space_keys,
            include_archived_spaces=payload.include_archived_spaces,
        ),
    )
    return IngestionJobResponse(job_id=job.job_id, operation=job.operation, status=job.status)

@router.get("/ingest/jobs/{job_id}", response_model=IngestionJobStatusResponse)
async def get_ingestion_job(request: Request, job_id: str) -> IngestionJobStatusResponse:
    manager = _get_ingestion_jobs(request)
    job = manager.get_job(job_id)
    if asyncio.iscoroutine(job):
        job = await job
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found.")
    return IngestionJobStatusResponse(**job.to_dict())



