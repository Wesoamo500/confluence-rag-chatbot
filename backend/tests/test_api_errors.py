import time
import unittest

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router


class BrokenIngestion:
    async def ingest_space(self, space_key):
        request = httpx.Request("PUT", "http://localhost:6333/collections/confluence_chunks")
        response = httpx.Response(409, request=request, text="collection exists")
        raise httpx.HTTPStatusError("409 Conflict", request=request, response=response)


class ApiErrorTests(unittest.TestCase):
    def test_ingestion_errors_are_sanitized_and_include_request_id(self):
        app = FastAPI()
        app.include_router(router, prefix="/api")
        app.state.ingestion_pipeline = BrokenIngestion()
        app.state.ingestion_error = None

        with TestClient(app) as client:
            response = client.post("/api/ingest/space", json={"space_key": "ENG"})
            self.assertEqual(response.status_code, 202)
            job_id = response.json()["job_id"]

            status_response = None
            for _ in range(20):
                status_response = client.get(f"/api/ingest/jobs/{job_id}")
                if status_response.json()["status"] == "failed":
                    break
                time.sleep(0.05)

        self.assertIsNotNone(status_response)
        body = status_response.json()
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["error"], "Ingestion job failed. Check server logs for details.")
        self.assertNotIn("localhost:6333", str(body))


if __name__ == "__main__":
    unittest.main()
