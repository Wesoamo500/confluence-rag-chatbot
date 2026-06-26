import unittest

from app.ingestion import IngestionPipeline
from app.schemas import ConfluencePage


class FakeConfluence:
    def __init__(self, pages):
        self.pages = pages

    def fetch_space_pages(self, space_key):
        return self.pages


class FakeAI:
    async def embed_texts(self, texts, *, input_type="passage"):
        return [[float(len(text)), 0.0] for text in texts]


class FakeVectorStore:
    def __init__(self):
        self.upserted = []
        self.deleted_page_ids = []

    async def ensure_collection(self, vector_size):
        self.vector_size = vector_size

    async def upsert_chunks(self, chunks, embeddings):
        self.upserted.extend(chunks)

    async def delete_pages(self, page_ids):
        self.deleted_page_ids.extend(page_ids)


class FakeStorage:
    def __init__(self):
        self.records = {}
        self.deleted = []

    def get_page_record(self, page_id, sync_scope):
        return self.records.get((page_id, sync_scope))

    def record_page_synced(self, *, page, sync_scope, chunk_count, embedding_model=None, chunking_version=None, vector_size=None):
        self.records[(page.page_id, sync_scope)] = {
            "content_hash": page.content_hash,
            "sync_status": "active",
            "chunk_count": chunk_count,
            "embedding_model": embedding_model,
            "chunking_version": chunking_version,
            "vector_size": vector_size,
        }

    def list_active_page_ids(self, sync_scope):
        return [page_id for (page_id, scope), record in self.records.items() if scope == sync_scope and record["sync_status"] == "active"]

    def mark_pages_deleted(self, *, page_ids, sync_scope):
        self.deleted.extend(page_ids)
        for page_id in page_ids:
            self.records[(page_id, sync_scope)]["sync_status"] = "deleted"


class IncrementalIngestionTests(unittest.IsolatedAsyncioTestCase):
    async def test_space_ingestion_skips_unchanged_pages_and_deletes_missing_pages(self):
        unchanged = ConfluencePage(
            page_id="1",
            title="Unchanged",
            space_key="ENG",
            url="https://example/wiki/1",
            body_html="",
            body_text="Same content " * 40,
            content_hash="same",
        )
        changed = ConfluencePage(
            page_id="2",
            title="Changed",
            space_key="ENG",
            url="https://example/wiki/2",
            body_html="",
            body_text="New content " * 40,
            content_hash="new",
        )
        storage = FakeStorage()
        storage.records[("1", "space:ENG")] = {"content_hash": "same", "sync_status": "active", "chunk_count": 1, "embedding_model": "unknown", "chunking_version": "chunking:v1"}
        storage.records[("2", "space:ENG")] = {"content_hash": "old", "sync_status": "active", "chunk_count": 1, "embedding_model": "unknown", "chunking_version": "chunking:v1"}
        storage.records[("3", "space:ENG")] = {"content_hash": "missing", "sync_status": "active", "chunk_count": 1, "embedding_model": "unknown", "chunking_version": "chunking:v1"}
        vector_store = FakeVectorStore()
        pipeline = IngestionPipeline(None, FakeConfluence([unchanged, changed]), FakeAI(), vector_store, storage)

        result = await pipeline.ingest_space("ENG")

        self.assertEqual(result["pages"], 2)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["deleted"], 1)
        self.assertTrue(all(chunk.page_id == "2" for chunk in vector_store.upserted))
        self.assertEqual(vector_store.deleted_page_ids, ["3", "2"])

    async def test_reindex_space_processes_unchanged_pages(self):
        unchanged = ConfluencePage(
            page_id="1",
            title="Unchanged",
            space_key="ENG",
            url="https://example/wiki/1",
            body_html="",
            body_text="Same content " * 40,
            content_hash="same",
        )
        storage = FakeStorage()
        storage.records[("1", "space:ENG")] = {
            "content_hash": "same",
            "sync_status": "active",
            "chunk_count": 1,
            "embedding_model": "test-embed",
            "chunking_version": "chunking:v1",
        }
        vector_store = FakeVectorStore()
        settings = type("Settings", (), {"ai_embed_model": "test-embed", "chunking_version": "chunking:v1"})()
        pipeline = IngestionPipeline(settings, FakeConfluence([unchanged]), FakeAI(), vector_store, storage)

        result = await pipeline.reindex_space("ENG")

        self.assertEqual(result["pages"], 1)
        self.assertEqual(result["skipped"], 0)
        self.assertGreater(result["chunks"], 0)
        self.assertTrue(vector_store.upserted)

    async def test_changed_embedding_metadata_prevents_skip(self):
        page = ConfluencePage(
            page_id="1",
            title="Same Hash",
            space_key="ENG",
            url="https://example/wiki/1",
            body_html="",
            body_text="Same content " * 40,
            content_hash="same",
        )
        storage = FakeStorage()
        storage.records[("1", "space:ENG")] = {
            "content_hash": "same",
            "sync_status": "active",
            "chunk_count": 1,
            "embedding_model": "old-embed",
            "chunking_version": "chunking:v1",
        }
        vector_store = FakeVectorStore()
        settings = type("Settings", (), {"ai_embed_model": "new-embed", "chunking_version": "chunking:v1"})()
        pipeline = IngestionPipeline(settings, FakeConfluence([page]), FakeAI(), vector_store, storage)

        result = await pipeline.ingest_space("ENG")

        self.assertEqual(result["skipped"], 0)
        self.assertTrue(vector_store.upserted)


if __name__ == "__main__":
    unittest.main()

