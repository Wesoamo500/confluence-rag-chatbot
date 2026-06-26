import unittest

from app.core.retrieval import reciprocal_rank_fusion, rerank_results
from app.rag import RagPipeline
from app.schemas import RetrievedChunk


class FakeAI:
    async def embed_query(self, query):
        return [0.1, 0.2]


class FakeVectorStore:
    async def dense_search(self, query_vector, *, limit, space_filter=None):
        return [
            RetrievedChunk(chunk_id="dense", text="Unrelated architecture note", page_title="A", page_url="u1", score=0.9),
            RetrievedChunk(chunk_id="shared", text="Kafka retry policy uses backoff", page_title="B", page_url="u2", score=0.8),
        ]

    async def keyword_search(self, query, *, limit, space_filter=None):
        return [
            RetrievedChunk(chunk_id="shared", text="Kafka retry policy uses backoff", page_title="B", page_url="u2", score=3),
            RetrievedChunk(chunk_id="keyword", text="Payment retry policy details", page_title="C", page_url="u3", score=2),
        ]


class Settings:
    retrieval_top_k = 10
    generation_top_k = 3
    min_relevance_score = 0
    hybrid_dense_weight = 1.0
    hybrid_keyword_weight = 1.0


class HybridRetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieve_uses_dense_and_keyword_results_then_reranks(self):
        pipeline = RagPipeline(Settings(), FakeAI(), FakeVectorStore())

        results = await pipeline.retrieve("retry policy")

        self.assertEqual(results[0].chunk_id, "shared")
        self.assertEqual({result.chunk_id for result in results}, {"shared", "keyword", "dense"})


class RerankTests(unittest.TestCase):
    def test_rerank_results_promotes_chunks_with_query_terms(self):
        chunks = [
            RetrievedChunk(chunk_id="a", text="Completely unrelated", page_title="A", page_url="u", score=0.5),
            RetrievedChunk(chunk_id="b", text="Retry policy and retry backoff", page_title="B", page_url="u", score=0.5),
        ]

        ranked = rerank_results("retry policy", chunks)

        self.assertEqual(ranked[0].chunk_id, "b")

    def test_reciprocal_rank_fusion_accepts_source_weights(self):
        dense = [RetrievedChunk(chunk_id="dense", text="Dense", page_title="Dense", page_url="u1", score=1)]
        keyword = [RetrievedChunk(chunk_id="keyword", text="Keyword", page_title="Keyword", page_url="u2", score=1)]

        fused = reciprocal_rank_fusion([dense, keyword], weights=[0.1, 3.0], limit=2)

        self.assertEqual(fused[0].chunk_id, "keyword")


if __name__ == "__main__":
    unittest.main()
