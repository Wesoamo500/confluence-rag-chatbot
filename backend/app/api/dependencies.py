from __future__ import annotations

from fastapi import HTTPException, Request, status

from app.rag import RagPipeline
from app.services.storage import Storage


def get_rag_pipeline(request: Request) -> RagPipeline:
    pipeline = getattr(request.app.state, "rag_pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline is not configured. Set NVIDIA_API_KEY or AI_API_KEY.",
        )
    return pipeline


def get_storage(request: Request) -> Storage:
    return request.app.state.storage