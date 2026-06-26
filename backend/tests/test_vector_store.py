import unittest

import httpx

from app.config import Settings
from app.services.vector_store import QdrantVectorStore


class VectorStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_delete_pages_ignores_missing_collection(self):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(str(request.url))
            return httpx.Response(404, request=request, json={"status": {"error": "Not found"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        store = QdrantVectorStore(Settings(qdrant_url="http://qdrant", qdrant_collection="chunks"), client=client)

        await store.delete_pages(["123"])

        self.assertEqual(requests, ["http://qdrant/collections/chunks/points/delete?wait=true"])


if __name__ == "__main__":
    unittest.main()