import unittest

import httpx

from app.config import Settings
from app.rag import RagPipeline
from app.schemas import RetrievedChunk
from app.services.ai_client import AIClient


class FakeVectorStore:
    async def dense_search(self, query_vector, *, limit, space_filter=None):
        return [
            RetrievedChunk(chunk_id="a", text="unrelated", page_title="A", page_url="u1", score=0.8),
            RetrievedChunk(chunk_id="b", text="retry policy", page_title="B", page_url="u2", score=0.7),
        ]

    async def keyword_search(self, query, *, limit, space_filter=None):
        return [RetrievedChunk(chunk_id="b", text="retry policy", page_title="B", page_url="u2", score=2)]


class FakeRerankAI:
    def __init__(self, scores=None, fail=False):
        self.calls = []
        self.scores = scores or []
        self.fail = fail

    async def embed_query(self, query):
        return [0.1]

    async def rerank(self, query, documents):
        self.calls.append((query, documents))
        if self.fail:
            raise RuntimeError("reranker down")
        return self.scores


class SettingsWithRerank:
    retrieval_top_k = 10
    generation_top_k = 2
    min_relevance_score = 0
    ai_rerank_enabled = True
    ai_rerank_top_k = 10


class RerankerPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieve_uses_ai_reranker_when_enabled(self):
        ai = FakeRerankAI(scores=[("a", 0.1), ("b", 0.95)])
        pipeline = RagPipeline(SettingsWithRerank(), ai, FakeVectorStore())

        results = await pipeline.retrieve("retry policy")

        self.assertEqual(results[0].chunk_id, "b")
        self.assertEqual(ai.calls[0][0], "retry policy")
        self.assertEqual([doc["id"] for doc in ai.calls[0][1]], ["b", "a"])

    async def test_retrieve_falls_back_to_local_reranker_when_ai_reranker_fails(self):
        ai = FakeRerankAI(fail=True)
        pipeline = RagPipeline(SettingsWithRerank(), ai, FakeVectorStore())

        results = await pipeline.retrieve("retry policy")

        self.assertEqual(results[0].chunk_id, "b")


class NvidiaRerankClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_rerank_posts_model_query_and_passages(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["json"] = request.read().decode()
            return httpx.Response(200, json={"rankings": [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        settings = Settings(ai_api_key="nvapi-test", ai_rerank_enabled=True, ai_rerank_model="nvidia/test-rerank")
        ai = AIClient(settings, client=client)

        scores = await ai.rerank("retry policy", [{"id": "a", "text": "a text"}, {"id": "b", "text": "b text"}])

        compact = seen["json"].replace(" ", "")
        self.assertEqual(seen["url"], "https://integrate.api.nvidia.com/v1/ranking")
        self.assertIn('"model":"nvidia/test-rerank"', compact)
        self.assertIn('"query":{"text":"retrypolicy"}', compact)
        self.assertIn('"passages":[{"text":"atext"},{"text":"btext"}]', compact)
        self.assertEqual(scores, [("b", 0.9), ("a", 0.1)])


if __name__ == "__main__":
    unittest.main()
