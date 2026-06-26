from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, HttpUrl, field_validator


@dataclass(slots=True)
class ConfluencePage:
    page_id: str
    title: str
    space_key: str
    url: str
    body_html: str
    body_text: str
    last_modified: datetime | None = None
    author: str | None = None
    created_by: str | None = None
    parent_title: str | None = None
    labels: list[str] | None = None
    content_hash: str | None = None


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    page_id: str
    page_title: str
    page_url: str
    space_key: str
    text: str
    section_heading: str | None
    token_count: int
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    page_title: str
    page_url: str
    score: float
    space_key: str | None = None
    section_heading: str | None = None
    page_id: str | None = None
    metadata: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    conversation_id: str | None = None
    space_filter: str | None = Field(default=None, max_length=64)


class Citation(BaseModel):
    title: str
    url: HttpUrl | str
    section_heading: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    created_by: str | None = None
    last_modified_by: str | None = None
    last_modified: str | None = None
    labels: list[str] = Field(default_factory=list)

class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    conversation_id: str
    query_id: str


class IngestionJobResponse(BaseModel):
    job_id: str
    operation: str
    status: str


class IngestionJobStatusResponse(BaseModel):
    job_id: str
    operation: str
    status: str
    created_at: str
    updated_at: str
    result: dict[str, Any] | None = None
    error: str | None = None


class FeedbackRequest(BaseModel):
    query_id: str = Field(min_length=1)
    helpful: bool
    comment: str | None = Field(default=None, max_length=2_000)


class IngestSpaceRequest(BaseModel):
    space_key: str = Field(min_length=1, max_length=64)


class IngestCreatorRequest(BaseModel):
    creator_account_id: str | None = Field(default=None, min_length=1, max_length=256)
    space_keys: list[str] | None = None
    include_archived_spaces: bool = False

    @field_validator("space_keys")
    @classmethod
    def validate_space_keys(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        for space_key in value:
            if not space_key or len(space_key) > 128:
                raise ValueError("space keys must be between 1 and 128 characters")
            if not all(char.isalnum() or char in {"_", "-", "~"} for char in space_key):
                raise ValueError("space keys may only contain letters, numbers, underscore, hyphen, or tilde")
        return value


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, str] = Field(default_factory=dict)


