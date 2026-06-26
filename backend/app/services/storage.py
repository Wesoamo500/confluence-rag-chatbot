from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from app.config import Settings
from app.schemas import ConfluencePage, RetrievedChunk


class Storage:
    def __init__(self, settings: Settings) -> None:
        self._url = settings.database_url
        self.create_schema()

    def create_schema(self) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    query_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    retrieved_chunks JSONB NOT NULL DEFAULT '[]',
                    answer_text TEXT,
                    citation_urls JSONB NOT NULL DEFAULT '[]',
                    top_score REAL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id BIGSERIAL PRIMARY KEY,
                    query_id TEXT NOT NULL,
                    helpful INTEGER NOT NULL,
                    comment TEXT,
                    submitted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS page_records (
                    page_id TEXT NOT NULL,
                    sync_scope TEXT NOT NULL,
                    space_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    embedding_model TEXT,
                    chunking_version TEXT,
                    vector_size INTEGER,
                    sync_status TEXT NOT NULL DEFAULT 'active',
                    last_synced TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (page_id, sync_scope)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_trails (
                    id BIGSERIAL PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    payload JSONB,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_query_id ON feedback(query_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_page_records_scope ON page_records(sync_scope, sync_status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_trails_event ON audit_trails(event_type, created_at)"
            )

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self._url, row_factory=dict_row) as conn:
            yield conn

    def get_page_record(self, page_id: str, sync_scope: str) -> dict[str, object] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM page_records WHERE page_id = %s AND sync_scope = %s",
                (page_id, sync_scope),
            ).fetchone()
            return dict(row) if row else None

    def list_active_page_ids(self, sync_scope: str) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT page_id FROM page_records WHERE sync_scope = %s AND sync_status = 'active'",
                (sync_scope,),
            ).fetchall()
            return [str(row["page_id"]) for row in rows]

    def record_page_synced(
        self,
        *,
        page: ConfluencePage,
        sync_scope: str,
        chunk_count: int,
        embedding_model: str | None = None,
        chunking_version: str | None = None,
        vector_size: int | None = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO page_records
                    (page_id, sync_scope, space_key, title, url, content_hash, chunk_count,
                     embedding_model, chunking_version, vector_size, sync_status, last_synced)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'active', NOW())
                ON CONFLICT (page_id, sync_scope) DO UPDATE SET
                    space_key = EXCLUDED.space_key,
                    title = EXCLUDED.title,
                    url = EXCLUDED.url,
                    content_hash = EXCLUDED.content_hash,
                    chunk_count = EXCLUDED.chunk_count,
                    embedding_model = EXCLUDED.embedding_model,
                    chunking_version = EXCLUDED.chunking_version,
                    vector_size = EXCLUDED.vector_size,
                    sync_status = 'active',
                    last_synced = NOW()
                """,
                (
                    page.page_id,
                    sync_scope,
                    page.space_key,
                    page.title,
                    page.url,
                    page.content_hash or "",
                    chunk_count,
                    embedding_model,
                    chunking_version,
                    vector_size,
                ),
            )

    def mark_pages_deleted(self, *, page_ids: list[str], sync_scope: str) -> None:
        if not page_ids:
            return
        with self.connection() as conn:
            conn.executemany(
                """
                UPDATE page_records
                SET sync_status = 'deleted', last_synced = NOW()
                WHERE page_id = %s AND sync_scope = %s
                """,
                [(page_id, sync_scope) for page_id in page_ids],
            )

    def log_query(
        self,
        *,
        query_id: str,
        conversation_id: str,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> None:
        payload = json.dumps(
            [
                {"chunk_id": chunk.chunk_id, "score": chunk.score, "page_url": chunk.page_url}
                for chunk in retrieved_chunks
            ]
        )
        top_score = retrieved_chunks[0].score if retrieved_chunks else None
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO query_logs
                    (query_id, conversation_id, query_text, retrieved_chunks, top_score)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (query_id) DO UPDATE SET
                    conversation_id = EXCLUDED.conversation_id,
                    query_text = EXCLUDED.query_text,
                    retrieved_chunks = EXCLUDED.retrieved_chunks,
                    top_score = EXCLUDED.top_score
                """,
                (query_id, conversation_id, query, payload, top_score),
            )

    def log_answer(self, *, query_id: str, answer: str, citation_urls: list[str]) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE query_logs
                SET answer_text = %s, citation_urls = %s
                WHERE query_id = %s
                """,
                (answer, json.dumps(citation_urls), query_id),
            )

    def save_feedback(self, *, query_id: str, helpful: bool, comment: str | None) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO feedback (query_id, helpful, comment) VALUES (%s, %s, %s)",
                (query_id, int(helpful), comment),
            )

    def log_audit(self, *, event_type: str, payload: dict | None = None) -> None:
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO audit_trails (event_type, payload) VALUES (%s, %s)",
                (event_type, json.dumps(payload) if payload else None),
            )
