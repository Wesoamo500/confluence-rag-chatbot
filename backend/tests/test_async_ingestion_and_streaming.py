import time
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router


class FakeStorage:
    def __init__(self):
        self.queries = []
        self.answers = []

    def log_query(self, **kwargs):
        self.queries.append(kwargs)

    def log_answer(self, **kwargs):
        self.answers.append(kwargs)

    def save_feedback(self, **kwargs):
        pass


class FakeIngestionPipeline:
    async def ingest_space(self, space_key):
        return {"processed_pages": 2, "processed_chunks": 5, "skipped_pages": 1, "deleted_pages": 0}

    async def reindex_space(self, space_key):
        return {"processed_pages": 2, "processed_chunks": 5, "skipped_pages": 0, "deleted_pages": 0}
    async def ingest_creator(self, creator_account_id=None, space_keys=None, include_archived_spaces=False):
        return {"processed_pages": 3, "processed_chunks": 7, "skipped_pages": 0, "deleted_pages": 0}

    async def reindex_creator(self, creator_account_id=None, space_keys=None, include_archived_spaces=False):
        return {"processed_pages": 3, "processed_chunks": 7, "skipped_pages": 0, "deleted_pages": 0}

class FakeRagPipeline:
    async def retrieve(self, query, space_filter=None):
        return []

    async def answer(self, query, chunks):
        return "final answer", []

    async def stream_answer(self, query, chunks):
        yield "first "
        yield "second"


def build_app():
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.state.storage = FakeStorage()
    app.state.rag_pipeline = FakeRagPipeline()
    app.state.ingestion_pipeline = FakeIngestionPipeline()
    app.state.ingestion_error = None
    return app


class BackgroundIngestionApiTests(unittest.TestCase):
    def test_ingest_space_creates_background_job_and_status_returns_result(self):
        app = build_app()

        with TestClient(app) as client:
            response = client.post("/api/ingest/space", json={"space_key": "ENG"})
            self.assertEqual(response.status_code, 202)
            created = response.json()
            self.assertEqual(created["status"], "queued")
            self.assertIn("job_id", created)

            status_response = None
            for _ in range(20):
                status_response = client.get(f"/api/ingest/jobs/{created['job_id']}")
                if status_response.json()["status"] == "succeeded":
                    break
                time.sleep(0.05)

            self.assertIsNotNone(status_response)
            body = status_response.json()
            self.assertEqual(body["status"], "succeeded")
            self.assertEqual(body["result"]["processed_pages"], 2)

    def test_ingest_job_status_returns_404_for_unknown_job(self):
        app = build_app()

        with TestClient(app) as client:
            response = client.get("/api/ingest/jobs/missing")

        self.assertEqual(response.status_code, 404)

    def test_reindex_space_creates_background_job(self):
        app = build_app()

        with TestClient(app) as client:
            response = client.post("/api/ingest/reindex/space", json={"space_key": "ENG"})

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["operation"], "reindex_space")
    def test_reindex_creator_creates_background_job(self):
        app = build_app()

        with TestClient(app) as client:
            response = client.post("/api/ingest/reindex/creator", json={"space_keys": ["ENG"]})

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["operation"], "reindex_creator")

class StreamingChatApiTests(unittest.TestCase):
    def test_chat_stream_emits_metadata_tokens_and_done_event(self):
        app = build_app()

        with TestClient(app) as client:
            with client.stream("POST", "/api/chat/stream", json={"query": "what changed?"}) as response:
                body = "".join(response.iter_text())

        self.assertEqual(response.status_code, 200)
        self.assertIn("event: metadata", body)
        self.assertIn("event: token", body)
        self.assertIn('data: "first "', body)
        self.assertIn('data: "second"', body)
        self.assertIn("event: done", body)
        self.assertTrue(app.state.storage.queries)
        self.assertEqual(app.state.storage.answers[0]["answer"], "first second")


if __name__ == "__main__":
    unittest.main()


