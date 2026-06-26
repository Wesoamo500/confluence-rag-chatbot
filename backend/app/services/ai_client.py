from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx

from app.config import Settings
from app.core.prompting import build_prompt

EmbeddingInputType = Literal["passage", "query"]


class AIClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if not settings.ai_base_url:
            raise ValueError("AI_BASE_URL or NVIDIA_BASE_URL is required.")
        if not settings.ai_api_key:
            raise ValueError("AI_API_KEY or NVIDIA_API_KEY is required.")

        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=60)
        self._owns_client = client is None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def embed_query(self, query: str) -> list[float]:
        embeddings = await self.embed_texts([query], input_type="query")
        return embeddings[0]

    async def embed_texts(self, texts: list[str], *, input_type: EmbeddingInputType = "passage") -> list[list[float]]:
        clean_texts = _validate_embedding_inputs(texts)
        response = await self._client.post(
            f"{self._settings.ai_base_url.rstrip('/')}/embeddings",
            headers=self._headers(),
            json={
                "model": self._settings.ai_embed_model,
                "input": clean_texts,
                "input_type": input_type,
                "truncate": self._settings.ai_embedding_truncate,
                "encoding_format": "float",
            },
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", [])
        return [item["embedding"] for item in data]


    async def rerank(self, query: str, documents: list[dict[str, str]]) -> list[tuple[str, float]]:
        if not documents:
            return []
        response = await self._client.post(
            f"{self._settings.ai_base_url.rstrip('/')}/ranking",
            headers=self._headers(),
            json={
                "model": self._settings.ai_rerank_model,
                "query": {"text": query},
                "passages": [{"text": document["text"]} for document in documents],
            },
        )
        response.raise_for_status()
        payload = response.json()
        return _extract_rerank_scores(payload, documents)
    async def generate_answer(self, query: str, context: str) -> str:
        response = await self._client.post(
            f"{self._settings.ai_base_url.rstrip('/')}/chat/completions",
            headers=self._headers(),
            json={
                "model": self._settings.ai_llm_model,
                "messages": build_prompt(query, context),
                "temperature": 0,
            },
        )
        response.raise_for_status()
        payload = response.json()
        return _extract_chat_text(payload)

    async def stream_answer(self, query: str, context: str) -> AsyncIterator[str]:
        async with self._client.stream(
            "POST",
            f"{self._settings.ai_base_url.rstrip('/')}/chat/completions",
            headers=self._headers(),
            json={
                "model": self._settings.ai_llm_model,
                "messages": build_prompt(query, context),
                "temperature": 0,
                "stream": True,
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                token = _extract_stream_token(line)
                if token:
                    yield token

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._settings.ai_api_key}",
            "Content-Type": "application/json",
        }


def _extract_rerank_scores(payload: dict[str, Any], documents: list[dict[str, str]]) -> list[tuple[str, float]]:
    raw_results = payload.get("rankings") or payload.get("results") or payload.get("data") or []
    scores: list[tuple[str, float]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if index is None:
            index = item.get("passage_index")
        score = item.get("score")
        if isinstance(index, int) and 0 <= index < len(documents) and isinstance(score, (int, float)):
            scores.append((documents[index]["id"], float(score)))
    return scores

def _validate_embedding_inputs(texts: list[str]) -> list[str]:
    if not texts:
        raise ValueError("Embedding input must contain at least one text item.")

    clean_texts: list[str] = []
    for text in texts:
        if not isinstance(text, str):
            raise ValueError("Embedding inputs must be strings.")
        clean = text.strip()
        if not clean:
            raise ValueError("Embedding inputs must not be empty strings.")
        clean_texts.append(clean)
    return clean_texts


def _extract_chat_text(payload: dict[str, Any]) -> str:
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("AI endpoint response did not match chat completions shape.") from exc


def _extract_stream_token(line: str) -> str | None:
    if not line.startswith("data: "):
        return None
    data = line.removeprefix("data: ").strip()
    if not data or data == "[DONE]":
        return None

    try:
        import json

        payload = json.loads(data)
        return payload["choices"][0]["delta"].get("content")
    except (KeyError, IndexError, TypeError, ValueError):
        return None
