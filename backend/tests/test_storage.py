from __future__ import annotations

import os
import unittest

import psycopg
import pytest

from app.config import Settings
from app.schemas import ConfluencePage
from app.services.storage import Storage

TEST_DB_URL = os.getenv(
    "TEST_DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/rag_chatbot_test",
)


@pytest.fixture()
def storage():
    s = Storage(Settings(database_url=TEST_DB_URL))
    yield s
    with psycopg.connect(TEST_DB_URL) as conn:
        conn.execute("TRUNCATE query_logs, feedback, page_records, audit_trails RESTART IDENTITY CASCADE")


def _page(page_id: str = "1") -> ConfluencePage:
    return ConfluencePage(
        page_id=page_id,
        title="Page",
        space_key="ENG",
        url=f"https://example/wiki/{page_id}",
        body_html="",
        body_text="body",
        content_hash="hash",
    )


def test_list_active_page_ids_empty(storage):
    assert storage.list_active_page_ids("space:ENG") == []


def test_page_records_store_and_retrieve(storage):
    storage.record_page_synced(
        page=_page(),
        sync_scope="space:ENG",
        chunk_count=2,
        embedding_model="embed-v1",
        chunking_version="chunk-v1",
        vector_size=1024,
    )
    record = storage.get_page_record("1", "space:ENG")
    assert record["embedding_model"] == "embed-v1"
    assert record["chunking_version"] == "chunk-v1"
    assert record["vector_size"] == 1024


def test_record_page_upserts(storage):
    storage.record_page_synced(page=_page(), sync_scope="space:ENG", chunk_count=2)
    storage.record_page_synced(page=_page(), sync_scope="space:ENG", chunk_count=5)
    assert storage.get_page_record("1", "space:ENG")["chunk_count"] == 5


def test_mark_pages_deleted(storage):
    storage.record_page_synced(page=_page(), sync_scope="space:ENG", chunk_count=1)
    storage.mark_pages_deleted(page_ids=["1"], sync_scope="space:ENG")
    assert storage.list_active_page_ids("space:ENG") == []


def test_mark_pages_deleted_noop_on_empty_list(storage):
    storage.mark_pages_deleted(page_ids=[], sync_scope="space:ENG")


def test_log_query_and_answer(storage):
    storage.log_query(
        query_id="q1",
        conversation_id="c1",
        query="What is X?",
        retrieved_chunks=[],
    )
    storage.log_answer(query_id="q1", answer="X is Y.", citation_urls=["https://example.com"])


def test_log_query_upserts_on_conflict(storage):
    storage.log_query(query_id="q2", conversation_id="c1", query="original", retrieved_chunks=[])
    storage.log_query(query_id="q2", conversation_id="c1", query="updated", retrieved_chunks=[])


def test_save_feedback(storage):
    storage.log_query(query_id="q3", conversation_id="c1", query="Q?", retrieved_chunks=[])
    storage.save_feedback(query_id="q3", helpful=True, comment="great")


def test_log_audit(storage):
    storage.log_audit(event_type="ingestion.complete", payload={"pages": 10})
    storage.log_audit(event_type="ingestion.complete", payload=None)


# Keep unittest-style class so existing CI that uses unittest runner still works
class StoragePostgresTests(unittest.TestCase):
    def setUp(self):
        self.storage = Storage(Settings(database_url=TEST_DB_URL))

    def tearDown(self):
        with psycopg.connect(TEST_DB_URL) as conn:
            conn.execute(
                "TRUNCATE query_logs, feedback, page_records, audit_trails RESTART IDENTITY CASCADE"
            )

    def test_storage_initializes_and_lists_empty(self):
        self.assertEqual(self.storage.list_active_page_ids("space:ENG"), [])

    def test_page_records_store_embedding_metadata(self):
        self.storage.record_page_synced(
            page=_page(),
            sync_scope="space:ENG",
            chunk_count=2,
            embedding_model="embed-v1",
            chunking_version="chunk-v1",
            vector_size=1024,
        )
        record = self.storage.get_page_record("1", "space:ENG")
        self.assertEqual(record["embedding_model"], "embed-v1")
        self.assertEqual(record["chunking_version"], "chunk-v1")
        self.assertEqual(record["vector_size"], 1024)


if __name__ == "__main__":
    unittest.main()
