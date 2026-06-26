# Confluence RAG Chatbot Backend

Backend-first scaffold for the Confluence RAG chatbot plan.

## What Is Implemented

- FastAPI app factory in `app/main.py`
- `/api/health`
- `/api/chat`
- `/api/feedback`
- `/api/ingest/space`
- `/api/ingest/creator`
- Confluence page extraction and HTML cleaning
- Creator-based Confluence ingestion using CQL
- Incremental page sync with content-hash skip and missing-page deletion
- Deterministic chunking with heading metadata
- NVIDIA NIM-compatible AI adapter for embeddings and chat completions
- Qdrant REST adapter for dense vector upsert/search, keyword payload scan, and page deletion
- Hybrid retrieval with reciprocal rank fusion and lightweight lexical reranking
- Sanitized API error responses with request IDs
- JSON structured application logs using standard-library logging
- SQLite query/feedback/page-sync logging for local development
- Core tests for safety, chunking, retrieval fusion/reranking, context assembly, creator CQL, NVIDIA AI config, API errors, and incremental ingestion

## Deliberate Scope Choices

- No installation was performed.
- Local storage uses SQLite so the backend can run before PostgreSQL is installed.
- NVIDIA NIM is the default AI provider because this project needs dedicated retrieval embeddings plus a chat model, and NVIDIA exposes retrieval/chat models through OpenAI-compatible APIs.
- The default embedding model is `nvidia/llama-nemotron-embed-1b-v2`. Embedding calls send `input_type="passage"` during ingestion and `input_type="query"` during retrieval.
- The default chat model is `meta/llama-3.3-70b-instruct`.
- Creator ingestion uses Confluence CQL with `creator = currentUser()` by default, or `creator = "<accountId>"` when an Atlassian account ID is provided.
- Hybrid retrieval currently combines dense Qdrant search with a local keyword scan over Qdrant payloads. A true Qdrant sparse-vector/BM25 index and model reranker are still stronger production upgrades.

## Run Locally After You Install Dependencies

From this `backend` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
copy .env.example .env
uvicorn app.main:app --reload
```

Health check:

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

Run tests:

```powershell
python -m unittest discover -s tests
```

## Ingestion

Ingest one Confluence space:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/api/ingest/space `
  -ContentType "application/json" `
  -Body '{"space_key":"ENG"}'
```

Ingest pages created by the Confluence API user across all spaces that user can view:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/api/ingest/creator `
  -ContentType "application/json" `
  -Body '{}'
```

Ingest pages created by a specific Atlassian account ID, optionally restricted to spaces:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/api/ingest/creator `
  -ContentType "application/json" `
  -Body '{"creator_account_id":"99:27935d01-XXXX-XXXX-XXXX-a9b8d3b2ae2e","space_keys":["ENG","~712020abc"]}'
```

## Required Configuration For Chat

`/api/health` works without external credentials. `/api/chat` requires:

- `NVIDIA_API_KEY` or `AI_API_KEY`
- `NVIDIA_BASE_URL` or `AI_BASE_URL`, default `https://integrate.api.nvidia.com/v1`
- `NVIDIA_EMBED_MODEL` or `AI_EMBED_MODEL`, default `nvidia/llama-nemotron-embed-1b-v2`
- `NVIDIA_LLM_MODEL` or `AI_LLM_MODEL`, default `meta/llama-3.3-70b-instruct`
- `AI_EMBEDDING_TRUNCATE`, default `END`
- `QDRANT_URL`
- `QDRANT_COLLECTION`

Legacy `AI_CHAPTER_ENDPOINT`, `AI_CHAPTER_API_KEY`, `AI_CHAPTER_EMBED_MODEL`, and `AI_CHAPTER_LLM_MODEL` are still accepted as fallback aliases.

`/api/ingest/space` and `/api/ingest/creator` additionally require:

- `CONFLUENCE_URL`
- `CONFLUENCE_USERNAME`
- `CONFLUENCE_API_TOKEN`

## Production Hardening Still Needed

- Replace SQLite storage with PostgreSQL migrations.
- Move ingestion into a background queue with durable job status.
- Replace local keyword scan with Qdrant sparse vectors or a dedicated lexical index.
- Add a model-based reranker after first-pass retrieval.
- Add auth/rate limiting before exposing the API outside a trusted network.
- Add Langfuse or equivalent traces once endpoint contracts are confirmed.