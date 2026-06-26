import unittest

import httpx

from app.config import Settings, get_settings
from app.services.ai_client import AIClient


class NvidiaConfigTests(unittest.TestCase):
    def test_default_ai_provider_uses_nvidia_nim(self) -> None:
        settings = Settings()

        self.assertEqual(settings.ai_provider, "nvidia")
        self.assertEqual(settings.ai_base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(settings.ai_embed_model, "nvidia/llama-nemotron-embed-1b-v2")
        self.assertEqual(settings.ai_llm_model, "meta/llama-3.3-70b-instruct")
        self.assertEqual(settings.ai_embedding_truncate, "END")

    def test_legacy_ai_chapter_env_values_still_map_to_generic_ai_settings(self) -> None:
        get_settings.cache_clear()
        old_env_file = None
        from pathlib import Path

        env_path = Path(".env")
        if env_path.exists():
            old_env_file = env_path.read_text(encoding="utf-8")
        try:
            env_path.write_text(
                "AI_CHAPTER_ENDPOINT=https://legacy.example.test/v1\n"
                "AI_CHAPTER_API_KEY=legacy-key\n"
                "AI_CHAPTER_EMBED_MODEL=legacy-embed\n"
                "AI_CHAPTER_LLM_MODEL=legacy-chat\n",
                encoding="utf-8",
            )

            settings = get_settings()

            self.assertEqual(settings.ai_base_url, "https://legacy.example.test/v1")
            self.assertEqual(settings.ai_api_key, "legacy-key")
            self.assertEqual(settings.ai_embed_model, "legacy-embed")
            self.assertEqual(settings.ai_llm_model, "legacy-chat")
        finally:
            get_settings.cache_clear()
            if old_env_file is None:
                env_path.unlink(missing_ok=True)
            else:
                env_path.write_text(old_env_file, encoding="utf-8")


class NvidiaAIClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_embed_texts_posts_passage_input_type_and_truncation(self) -> None:
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["authorization"] = request.headers.get("authorization")
            seen["json"] = request.read().decode()
            return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        settings = Settings(ai_api_key="nvapi-test")
        ai = AIClient(settings, client=client)

        embeddings = await ai.embed_texts(["hello"], input_type="passage")

        compact_json = seen["json"].replace(" ", "")
        self.assertEqual(embeddings, [[0.1, 0.2]])
        self.assertEqual(seen["url"], "https://integrate.api.nvidia.com/v1/embeddings")
        self.assertEqual(seen["authorization"], "Bearer nvapi-test")
        self.assertIn('"model":"nvidia/llama-nemotron-embed-1b-v2"', compact_json)
        self.assertIn('"input_type":"passage"', compact_json)
        self.assertIn('"truncate":"END"', compact_json)
        self.assertIn('"encoding_format":"float"', compact_json)

    async def test_embed_query_uses_query_input_type(self) -> None:
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["json"] = request.read().decode()
            return httpx.Response(200, json={"data": [{"embedding": [0.3]}]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ai = AIClient(Settings(ai_api_key="nvapi-test"), client=client)

        await ai.embed_query("what is dodokpo?")

        self.assertIn('"input_type":"query"', seen["json"].replace(" ", ""))

    async def test_embed_texts_rejects_empty_input_before_calling_provider(self) -> None:
        called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={"data": []})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ai = AIClient(Settings(ai_api_key="nvapi-test"), client=client)

        with self.assertRaises(ValueError):
            await ai.embed_texts(["   "], input_type="passage")

        self.assertFalse(called)


if __name__ == "__main__":
    unittest.main()