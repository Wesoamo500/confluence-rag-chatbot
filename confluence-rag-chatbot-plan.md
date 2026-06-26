# Confluence Documentation Chatbot — Full Engineering Plan
**Type:** Internal AI-Powered Knowledge Assistant (RAG Architecture)  
**Author:** Senior AI/ML Software Engineer  
**Status:** Production Blueprint  
**Last Updated:** June 2026

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Architecture Overview](#2-system-architecture-overview)
3. [Tech Stack — Full Decision Log](#3-tech-stack--full-decision-log)
4. [Phase 1 — Confluence Ingestion Pipeline](#4-phase-1--confluence-ingestion-pipeline)
5. [Phase 2 — Embedding & Vector Storage](#5-phase-2--embedding--vector-storage)
6. [Phase 3 — Retrieval & Reranking (RAG Core)](#6-phase-3--retrieval--reranking-rag-core)
7. [Phase 4 — LLM Generation Layer](#7-phase-4--llm-generation-layer)
8. [Phase 5 — Sync & Staleness Management](#8-phase-5--sync--staleness-management)
9. [Phase 6 — Chat API Backend](#9-phase-6--chat-api-backend)
10. [Phase 7 — Frontend / Interface](#10-phase-7--frontend--interface)
11. [Phase 8 — Observability & Feedback Loop](#11-phase-8--observability--feedback-loop)
12. [Phase 9 — Security & Access Control](#12-phase-9--security--access-control)
13. [Deployment & Infrastructure](#13-deployment--infrastructure)
14. [Sprint Plan — 6-Week Roadmap](#14-sprint-plan--6-week-roadmap)
15. [Failure Modes & Mitigations](#15-failure-modes--mitigations)
16. [Cost Model](#16-cost-model)
17. [Future Enhancements](#17-future-enhancements)

---

## 1. Executive Summary

This document is a complete engineering blueprint for building a **production-grade RAG (Retrieval-Augmented Generation) chatbot** that answers questions about your product's architecture, decisions, and processes — sourced entirely from your Confluence documentation space.

**What it does:**
- Ingests all Confluence pages and keeps them in sync automatically
- Accepts natural language questions ("Why did we choose Kafka over RabbitMQ?", "What's the retry policy for the payments service?")
- Returns accurate, cited answers with direct links back to the source Confluence pages
- Learns from user feedback to get better over time

**What it does NOT do:**
- It will not hallucinate answers from outside your docs
- It will not answer questions whose answer does not exist in the documentation
- It is not a general-purpose AI — it is scoped entirely to your product knowledge

**Core architectural pattern:** RAG (Retrieval-Augmented Generation)  
**Total estimated MVP build time:** 3–4 weeks for a small team  
**Operational cost estimate:** Low — primarily API calls at query time

---

## 2. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                           │
│                                                                     │
│   Confluence API ──► Page Fetcher ──► Chunker ──► Embedder         │
│         │                                              │            │
│   (webhook / poll)                            Vector Database       │
│                                               (Qdrant / pgvector)  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                              │
│                                                                     │
│   User Query                                                        │
│       │                                                             │
│       ▼                                                             │
│   Query Embedder ──► Dense Search ──┐                              │
│                                     ├──► RRF Merge ──► Reranker    │
│   Query Keywords ──► BM25 Search ───┘                   │          │
│                                                          ▼          │
│                                               Top-K Chunks (4–6)   │
│                                                          │          │
│                                                          ▼          │
│                                               LLM (your AI chapter │
│                                               endpoint + API key)   │
│                                                          │          │
│                                                          ▼          │
│                                            Answer + Source Citations│
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                           INTERFACES                                │
│                                                                     │
│   React Web UI  ──────────────────────────────────────────────     │
│   Slack Bot     ──────────────────► FastAPI Backend ──► RAG Engine  │
│   REST API      ──────────────────────────────────────────────     │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Design Principles

1. **Retrieval quality over model quality.** A better retrieval with a weaker model beats poor retrieval with the best model. Most engineering effort goes into the retrieval layer.
2. **Cite everything.** Every answer includes the source page URL. No citation = answer gets flagged.
3. **Refuse gracefully.** If the answer is not in the docs, say so explicitly. Never let the model answer from general knowledge.
4. **Async ingestion.** Ingestion and querying are fully decoupled. Ingestion failures never affect query availability.
5. **Observability from day one.** Log every query, retrieved chunk, and answer before shipping.

---

## 3. Tech Stack — Full Decision Log

### Why each choice was made

| Layer | Chosen Tech | Why | Alternatives Rejected |
|---|---|---|---|
| **Language** | Python 3.11+ | Dominant in ML/AI tooling, best library support | Node.js (weaker ML libs), Go (too low-level for RAG) |
| **Ingestion framework** | `atlassian-python-api` | Official, well-maintained Confluence client | Requests directly (more brittle), `confluence-python-lib` (less maintained) |
| **Chunking** | `langchain` RecursiveCharacterTextSplitter | Respects semantic boundaries (headings > paragraphs > sentences > characters) | Fixed-size splitting (loses context), sentence-only splitting (too small) |
| **Embedding model** | AI Chapter endpoint (yours) | Already provisioned, cost-controlled, compliant | OpenAI `text-embedding-3-small` (fallback if needed) |
| **Vector database** | **Qdrant** (self-hosted Docker) | Full control, no data leaves infra, fast, supports payload filtering and hybrid search natively | Pinecone (managed cost, data egress), pgvector (less performant at scale), Weaviate (heavier ops) |
| **BM25 / keyword search** | Qdrant built-in sparse vectors (BM42) | Hybrid search without a separate Elasticsearch cluster | Elasticsearch (heavy ops), Qdrant BM42 is production-ready |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) | Free, runs locally, fast enough for re-ranking 20 candidates | Cohere Rerank (paid per call, data leaves infra), BGE-Reranker (slightly heavier) |
| **LLM** | AI Chapter endpoint | Already provisioned — same as above | - |
| **Orchestration** | Direct Python (no framework) | Full control over prompt construction and retrieval flow | LangChain (hides too much, hard to debug), LlamaIndex (better, but still overhead for this use case) |
| **API backend** | FastAPI | Async, fast, auto-generates OpenAPI docs, easy to containerise | Flask (sync, slower), Django (too heavy) |
| **Task queue** | Celery + Redis | Async ingestion jobs, scheduled sync, retries | Temporal (overkill for this), cron (no retry logic) |
| **Database (metadata)** | PostgreSQL | Stores chunk metadata, feedback, query logs, sync state | SQLite (not prod-ready), MongoDB (relational data fits SQL better) |
| **Frontend** | React + Tailwind CSS | Fast to build, easy to maintain | Next.js (SSR not needed), Vue (smaller ecosystem) |
| **Slack bot** | Slack Bolt for Python | Official SDK, handles OAuth, event subscriptions natively | Custom webhooks (more work), Slashbot (deprecated) |
| **Containerisation** | Docker + Docker Compose | Dev/prod parity, easy onboarding | Bare metal (env drift), K8s (overkill for v1) |
| **Observability** | Langfuse (self-hosted) | Purpose-built for LLM observability — traces every query, retrieval, generation | Datadog (costly), custom logging (insufficient for LLM debugging) |

---

## 4. Phase 1 — Confluence Ingestion Pipeline

### 4.1 Confluence API Authentication

Two authentication options:

```python
# Option A: API Token (recommended for service accounts)
from atlassian import Confluence

confluence = Confluence(
    url="https://your-org.atlassian.net",
    username="service-account@your-org.com",
    password=os.environ["CONFLUENCE_API_TOKEN"],   # Atlassian API token
    cloud=True
)

# Option B: Personal Access Token (PAT) for self-hosted Confluence
confluence = Confluence(
    url="https://confluence.internal.your-org.com",
    token=os.environ["CONFLUENCE_PAT"]
)
```

**Important:** Create a dedicated service account with read-only access to the relevant Confluence spaces. Do not use a personal account — API tokens rotate when people leave.

---

### 4.2 Page Fetching Strategy

```python
import hashlib
from atlassian import Confluence
from dataclasses import dataclass
from datetime import datetime

@dataclass
class ConfluencePage:
    id: str
    title: str
    space_key: str
    url: str
    body_html: str
    body_text: str          # Stripped of HTML
    last_modified: datetime
    author: str
    parent_title: str | None
    labels: list[str]
    content_hash: str       # SHA256 of body — used for change detection

def fetch_all_pages(confluence: Confluence, space_key: str) -> list[ConfluencePage]:
    """
    Fetch all pages from a Confluence space with pagination.
    Returns structured page objects with metadata.
    """
    pages = []
    start = 0
    limit = 50  # Confluence API max per call

    while True:
        results = confluence.get_all_pages_from_space(
            space=space_key,
            start=start,
            limit=limit,
            expand="body.storage,version,ancestors,metadata.labels"
        )

        if not results:
            break

        for page in results:
            raw_html = page["body"]["storage"]["value"]
            clean_text = html_to_clean_text(raw_html)  # See 4.3

            pages.append(ConfluencePage(
                id=page["id"],
                title=page["title"],
                space_key=space_key,
                url=f"https://your-org.atlassian.net/wiki{page['_links']['webui']}",
                body_html=raw_html,
                body_text=clean_text,
                last_modified=datetime.fromisoformat(page["version"]["when"]),
                author=page["version"]["by"]["displayName"],
                parent_title=page["ancestors"][-1]["title"] if page["ancestors"] else None,
                labels=[l["name"] for l in page["metadata"]["labels"]["results"]],
                content_hash=hashlib.sha256(clean_text.encode()).hexdigest()
            ))

        start += limit

    return pages
```

**What to fetch alongside pages:**
- Page attachments (PDFs, diagrams) — extract text from PDFs, describe diagrams
- Blog posts in the space — often contain Architecture Decision Records (ADRs)
- Comments on pages — can contain important clarifications

---

### 4.3 HTML Cleaning & Text Extraction

Confluence stores content as HTML with custom macros. You need clean, structured text.

```python
from bs4 import BeautifulSoup
import re

def html_to_clean_text(html: str) -> str:
    """
    Convert Confluence HTML to clean, structured plain text.
    Preserves headings, tables, and code blocks as context markers.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove noise elements
    for tag in soup.find_all(["script", "style", "nav", "footer"]):
        tag.decompose()

    # Handle Confluence macros
    for macro in soup.find_all("ac:structured-macro"):
        macro_name = macro.get("ac:name", "")
        if macro_name == "code":
            # Preserve code blocks with a label
            body = macro.find("ac:plain-text-body")
            if body:
                macro.replace_with(f"\n[CODE BLOCK]\n{body.get_text()}\n[/CODE BLOCK]\n")
        elif macro_name in ["note", "warning", "tip", "info"]:
            # Preserve callout boxes — they often contain important decisions
            body = macro.find("ac:rich-text-body")
            if body:
                macro.replace_with(f"\n[{macro_name.upper()}]: {body.get_text()}\n")
        else:
            macro.decompose()

    # Convert headings to structured markers (helps chunker detect boundaries)
    for i in range(1, 7):
        for h in soup.find_all(f"h{i}"):
            h.replace_with(f"\n{'#' * i} {h.get_text().strip()}\n")

    # Convert table rows to readable format
    for table in soup.find_all("table"):
        rows = []
        for row in table.find_all("tr"):
            cells = [cell.get_text(strip=True) for cell in row.find_all(["th", "td"])]
            rows.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(rows) + "\n")

    text = soup.get_text(separator="\n")

    # Normalise whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()
```

---

### 4.4 Chunking Strategy — The Most Important Step

Poor chunking is the #1 reason RAG systems give bad answers. The goal is: **each chunk should be a self-contained unit of meaning that can answer a question on its own.**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dataclasses import dataclass

@dataclass
class Chunk:
    chunk_id: str           # UUID
    page_id: str            # Confluence page ID
    page_title: str
    page_url: str
    space_key: str
    section_heading: str    # The nearest H1/H2/H3 above this chunk
    text: str               # The chunk content
    token_count: int
    chunk_index: int        # Position in page (0, 1, 2...)
    total_chunks: int       # Total chunks from this page

def chunk_page(page: ConfluencePage) -> list[Chunk]:
    """
    Chunk a Confluence page into semantically coherent pieces.

    Strategy:
    - Primary split: by heading boundaries (## and ###)
    - Secondary split: RecursiveCharacterTextSplitter at 600 tokens
    - Overlap: 100 tokens (ensures context continuity between chunks)
    - Min chunk size: 100 tokens (discard tiny chunks — likely nav or metadata)
    """
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        chunk_size=600,         # ~450 words — fits well in LLM context
        chunk_overlap=100,      # 100 token overlap for continuity
        length_function=count_tokens,   # Use your tokenizer
        is_separator_regex=False
    )

    # Pre-split on major headings first to preserve heading context
    sections = split_by_headings(page.body_text)
    chunks = []

    for section_heading, section_text in sections:
        # Prepend the page title + section heading to every chunk
        # This is critical — it gives the LLM context about where a chunk came from
        header = f"Page: {page.title}\nSection: {section_heading}\n\n"
        sub_chunks = splitter.split_text(section_text)

        for i, chunk_text in enumerate(sub_chunks):
            if count_tokens(chunk_text) < 50:
                continue  # Skip tiny chunks (page metadata, stubs)

            full_text = header + chunk_text

            chunks.append(Chunk(
                chunk_id=str(uuid4()),
                page_id=page.id,
                page_title=page.title,
                page_url=page.url,
                space_key=page.space_key,
                section_heading=section_heading,
                text=full_text,
                token_count=count_tokens(full_text),
                chunk_index=len(chunks),
                total_chunks=-1  # filled after
            ))

    # Backfill total_chunks
    for chunk in chunks:
        chunk.total_chunks = len(chunks)

    return chunks

def split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split text into (heading, content) tuples at H1/H2 level."""
    import re
    sections = []
    current_heading = "Introduction"
    current_content = []

    for line in text.split("\n"):
        if re.match(r"^#{1,2} ", line):
            if current_content:
                sections.append((current_heading, "\n".join(current_content)))
            current_heading = line.lstrip("#").strip()
            current_content = []
        else:
            current_content.append(line)

    if current_content:
        sections.append((current_heading, "\n".join(current_content)))

    return sections
```

**Chunking rules of thumb:**
- `600 tokens` per chunk — enough context, small enough for precise retrieval
- Always prepend `Page: {title}\nSection: {heading}` to every chunk
- Discard chunks under 50 tokens — they're navigation artifacts
- Never split a table across chunks — tables are atomic units of meaning
- For ADRs (Architecture Decision Records): treat the entire ADR as one chunk, even if it's 800 tokens

---

## 5. Phase 2 — Embedding & Vector Storage

### 5.1 Embedding Generation

```python
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def embed_texts(texts: list[str], api_key: str, endpoint: str) -> list[list[float]]:
    """
    Call your AI chapter's embeddings endpoint.
    Includes retry logic with exponential backoff.
    """
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{endpoint}/embeddings",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"input": texts, "model": "text-embedding-3-small"},  # adjust model name
            timeout=30.0
        )
        response.raise_for_status()
        data = response.json()
        return [item["embedding"] for item in data["data"]]

async def embed_chunks_batch(
    chunks: list[Chunk],
    api_key: str,
    endpoint: str,
    batch_size: int = 100
) -> list[tuple[Chunk, list[float]]]:
    """
    Embed chunks in batches to respect rate limits.
    Returns (chunk, embedding) pairs.
    """
    results = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [chunk.text for chunk in batch]
        embeddings = await embed_texts(texts, api_key, endpoint)
        results.extend(zip(batch, embeddings))

        # Respect rate limits
        if i + batch_size < len(chunks):
            await asyncio.sleep(0.5)

    return results
```

---

### 5.2 Qdrant Schema & Storage

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, SparseVectorParams,
    PointStruct, SparseVector
)

COLLECTION_NAME = "confluence_docs"
EMBEDDING_DIM = 1536  # Match your embedding model's output dimension

def setup_qdrant(client: QdrantClient):
    """
    Create the Qdrant collection with:
    - Dense vectors: for semantic similarity search
    - Sparse vectors: for keyword/BM25 search
    """
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": VectorParams(
                size=EMBEDDING_DIM,
                distance=Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams()  # For BM42 keyword search
        }
    )

def upsert_chunks(client: QdrantClient, chunk_embeddings: list[tuple[Chunk, list[float]]]):
    """
    Store chunks and their embeddings in Qdrant.
    Payload contains all metadata needed to construct the final answer.
    """
    points = []
    for chunk, embedding in chunk_embeddings:
        points.append(PointStruct(
            id=chunk.chunk_id,
            vector={"dense": embedding},
            payload={
                # Stored as payload — returned with search results
                "page_id": chunk.page_id,
                "page_title": chunk.page_title,
                "page_url": chunk.page_url,
                "space_key": chunk.space_key,
                "section_heading": chunk.section_heading,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "chunk_index": chunk.chunk_index,
                "total_chunks": chunk.total_chunks,
            }
        ))

    # Upsert in batches of 100
    for i in range(0, len(points), 100):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i:i + 100]
        )
```

---

## 6. Phase 3 — Retrieval & Reranking (RAG Core)

This is the heart of the system. Poor retrieval = bad answers, even with the best LLM.

### 6.1 Hybrid Search with RRF Fusion

```python
from qdrant_client.models import SearchRequest, NamedVector, NamedSparseVector
from sentence_transformers import CrossEncoder

async def hybrid_search(
    query: str,
    client: QdrantClient,
    embed_fn,           # Your embedding function
    top_k: int = 20,    # Retrieve more than you'll use; reranker narrows it down
    space_filter: str | None = None
) -> list[dict]:
    """
    Perform hybrid search combining:
    1. Dense vector search (semantic similarity)
    2. Sparse/keyword search (BM25-style)
    3. Reciprocal Rank Fusion to merge results
    """
    # 1. Embed the query
    query_embedding = (await embed_fn([query]))[0]

    # 2. Dense search — finds conceptually similar chunks
    dense_results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=NamedVector(name="dense", vector=query_embedding),
        limit=top_k,
        query_filter={"must": [{"key": "space_key", "match": {"value": space_filter}}]}
        if space_filter else None,
        with_payload=True
    )

    # 3. Sparse/keyword search — finds chunks with matching terms
    sparse_query = build_sparse_vector(query)  # BM25 tokenisation
    sparse_results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=NamedSparseVector(name="sparse", vector=sparse_query),
        limit=top_k,
        with_payload=True
    )

    # 4. Reciprocal Rank Fusion
    return reciprocal_rank_fusion(
        [dense_results, sparse_results],
        top_k=top_k
    )

def reciprocal_rank_fusion(
    result_lists: list,
    top_k: int = 20,
    k: int = 60  # RRF constant — 60 is standard
) -> list[dict]:
    """
    Merge multiple ranked lists into one via RRF.
    Score = sum(1 / (k + rank)) across all lists.
    """
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}

    for results in result_lists:
        for rank, result in enumerate(results):
            doc_id = str(result.id)
            scores[doc_id] = scores.get(doc_id, 0) + (1 / (k + rank + 1))
            payloads[doc_id] = result.payload

    sorted_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [{"id": id, "score": scores[id], **payloads[id]} for id in sorted_ids]
```

---

### 6.2 Cross-Encoder Reranking

After hybrid search gives you 20 candidates, the reranker re-scores them based on the full (query, chunk) pair. This is significantly more accurate than vector similarity alone.

```python
from sentence_transformers import CrossEncoder

# Load once at startup — keep in memory
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    max_length=512
)

def rerank_results(
    query: str,
    candidates: list[dict],
    top_n: int = 5  # Final number of chunks to send to LLM
) -> list[dict]:
    """
    Rerank candidates using a cross-encoder.
    Much more accurate than vector similarity for final selection.
    """
    if not candidates:
        return []

    # Cross-encoder scores (query, passage) pairs
    pairs = [[query, candidate["text"]] for candidate in candidates]
    scores = reranker.predict(pairs)

    # Attach scores and sort
    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_n]
```

---

### 6.3 Deduplication & Context Window Assembly

Before sending to the LLM, deduplicate chunks from the same page and assemble context:

```python
def assemble_context(ranked_chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Deduplicate and assemble the final context block for the LLM.
    Returns (context_string, source_citations).
    """
    seen_page_sections = set()
    final_chunks = []

    for chunk in ranked_chunks:
        # Deduplicate on (page_id, section_heading)
        key = f"{chunk['page_id']}::{chunk['section_heading']}"
        if key not in seen_page_sections:
            seen_page_sections.add(key)
            final_chunks.append(chunk)

    # Build context block
    context_parts = []
    for i, chunk in enumerate(final_chunks, 1):
        context_parts.append(
            f"[SOURCE {i}] {chunk['page_title']} — {chunk['section_heading']}\n"
            f"URL: {chunk['page_url']}\n\n"
            f"{chunk['text']}\n"
            f"{'─' * 60}"
        )

    context = "\n\n".join(context_parts)

    # Citations for the response
    citations = [
        {
            "index": i,
            "title": chunk["page_title"],
            "section": chunk["section_heading"],
            "url": chunk["page_url"]
        }
        for i, chunk in enumerate(final_chunks, 1)
    ]

    return context, citations
```

---

## 7. Phase 4 — LLM Generation Layer

### 7.1 System Prompt Engineering

The system prompt is the single most impactful thing you control in generation quality.

```python
SYSTEM_PROMPT = """You are a documentation assistant for [Your Product Name].

Your job is to answer questions about the product's architecture, design decisions, APIs, and processes — using ONLY the documentation provided to you.

## Rules you MUST follow:

1. **Only use the provided documentation.** Never answer from general knowledge. If the documentation does not contain the answer, say: "I couldn't find information about this in the documentation. You may want to check Confluence directly or ask the relevant team."

2. **Always cite your sources.** At the end of every answer, list which [SOURCE N] you used. If you refer to a source inline, mention it.

3. **Be precise about technical details.** Don't paraphrase technical decisions or architecture choices — report them accurately as written.

4. **Distinguish confidence levels.** If something is clearly stated in the docs, say so. If you're inferring from related content, say "Based on [SOURCE N], this appears to be..."

5. **Preserve ADRs and decision rationale.** When answering questions about why something was built a certain way, include the reasoning from the documentation, not just the outcome.

6. **If documentation is conflicting or outdated**, flag it: "Note: [SOURCE 1] and [SOURCE 2] appear to have conflicting information on this. You may want to verify with the team."

## Format:
- Use clear, direct language
- Use bullet points for lists
- Use code blocks for any code, config, or commands
- Keep answers concise unless the question requires depth
- Always end with the citations list

## Context about this product:
[Product Name] is [brief description]. The team is [size] engineers.
"""

def build_prompt(query: str, context: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"""## Question
{query}

## Documentation Context
{context}

Please answer the question based solely on the documentation context above."""
        }
    ]
```

---

### 7.2 LLM Call with Streaming

```python
import httpx

async def generate_answer(
    query: str,
    context: str,
    citations: list[dict],
    api_key: str,
    endpoint: str,
    stream: bool = True
) -> AsyncGenerator[str, None]:
    """
    Call the LLM endpoint and stream the response.
    """
    messages = build_prompt(query, context)

    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST",
            f"{endpoint}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "your-model-name",  # from AI chapter
                "messages": messages,
                "max_tokens": 1500,
                "temperature": 0.1,    # Low temperature = more deterministic answers
                "stream": True
            },
            timeout=60.0
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
```

---

## 8. Phase 5 — Sync & Staleness Management

### 8.1 Change Detection Strategy

```python
import asyncio
from celery import Celery
from datetime import datetime, timedelta

celery_app = Celery("confluence_sync", broker="redis://localhost:6379/0")

@celery_app.task
def sync_confluence_spaces():
    """
    Scheduled task: runs every 2 hours.
    Only re-processes pages that have changed since last sync.
    """
    storage = get_storage()  # returns app.services.storage.Storage
    confluence = get_confluence_client()

    for space_key in settings.CONFLUENCE_SPACES:
        pages = fetch_all_pages(confluence, space_key)

        for page in pages:
            stored = storage.get_page_record(page.id, f"space:{space_key}")

            if stored is None:
                # New page - ingest it
                ingest_page.delay(page)
                storage.log_audit(event_type="new_page", payload={"page_id": page.id, "title": page.title})

            elif stored["content_hash"] != page.content_hash:
                # Changed page - delete old chunks, re-ingest
                delete_page_chunks.delay(page.id)
                ingest_page.delay(page)
                storage.log_audit(event_type="updated_page", payload={"page_id": page.id, "title": page.title})

            else:
                # No change - skip
                pass

        # Check for deleted pages
        stored_ids = set(storage.list_active_page_ids(f"space:{space_key}"))
        live_ids = {p.id for p in pages}
        deleted_ids = stored_ids - live_ids

        if deleted_ids:
            storage.mark_pages_deleted(page_ids=list(deleted_ids), sync_scope=f"space:{space_key}")
            for page_id in deleted_ids:
                delete_page_chunks.delay(page_id)
                storage.log_audit(event_type="deleted_page", payload={"page_id": page_id})

@celery_app.task
def ingest_page(page: ConfluencePage):
    '''Process a single page: chunk -> embed -> store.'''
    chunks = chunk_page(page)
    embeddings = asyncio.run(embed_chunks_batch(chunks, ...))
    upsert_chunks(qdrant_client, embeddings)

    # Update sync state in Postgres via Storage
    storage = get_storage()
    storage.record_page_synced(
        page=page,
        sync_scope=f"space:{page.space_key}",
        chunk_count=len(chunks),
    )
```

### 8.2 Confluence Webhook (Real-time Updates)

For near-real-time sync, configure a Confluence webhook:

```python
# In Confluence: Space settings → Integrations → Webhooks
# URL: https://your-chatbot.internal/webhooks/confluence
# Events: page_created, page_updated, page_deleted

@router.post("/webhooks/confluence")
async def confluence_webhook(request: Request):
    """Handle Confluence page change events."""
    payload = await request.json()
    event_type = payload.get("webhookEvent")
    page_id = payload["page"]["id"]

    if event_type in ["page_created", "page_updated"]:
        # Queue for async re-ingestion
        ingest_page_by_id.delay(page_id)

    elif event_type == "page_deleted":
        delete_page_chunks.delay(page_id)

    return {"status": "accepted"}
```

---

## 9. Phase 6 — Chat API Backend

### 9.1 FastAPI Application Structure

```
backend/
├── app/
│   ├── main.py              # FastAPI app entry point
│   ├── api/
│   │   ├── chat.py          # /chat endpoint
│   │   ├── feedback.py      # /feedback endpoint
│   │   ├── webhooks.py      # /webhooks/confluence
│   │   └── health.py        # /health
│   ├── core/
│   │   ├── rag.py           # RAG pipeline orchestration
│   │   ├── retrieval.py     # Qdrant search + reranking
│   │   ├── generation.py    # LLM call
│   │   └── embeddings.py    # Embedding utilities
│   ├── ingestion/
│   │   ├── confluence.py    # Confluence client
│   │   ├── chunker.py       # Chunking logic
│   │   └── tasks.py         # Celery tasks
│   ├── models/
│   │   ├── database.py      # SQLAlchemy models
│   │   └── schemas.py       # Pydantic schemas
│   └── config.py            # Settings via pydantic-settings
├── tests/
├── docker-compose.yml
└── requirements.txt
```

### 9.2 Chat Endpoint

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uuid, json
from datetime import datetime

class ChatRequest(BaseModel):
    query: str
    conversation_id: str | None = None
    space_filter: str | None = None    # Optional: limit to a specific Confluence space

class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    conversation_id: str
    query_id: str

@router.post("/chat")
async def chat(request: ChatRequest):
    query_id = str(uuid.uuid4())
    conversation_id = request.conversation_id or str(uuid.uuid4())

    # 1. Retrieve
    candidates = await hybrid_search(
        query=request.query,
        client=qdrant_client,
        embed_fn=embed_texts,
        space_filter=request.space_filter
    )

    # 2. Rerank
    ranked = rerank_results(request.query, candidates, top_n=5)

    # 3. Assemble context
    context, citations = assemble_context(ranked)

    # 4. Log the retrieval (for observability)
    await log_query(query_id, request.query, ranked, conversation_id)

    # 5. Guard: if no relevant docs found
    if not ranked or ranked[0]["rerank_score"] < 0.1:
        return {
            "answer": "I couldn't find relevant documentation to answer this question. "
                      "Try rephrasing, or check Confluence directly.",
            "citations": [],
            "conversation_id": conversation_id,
            "query_id": query_id
        }

    # 6. Generate (streaming)
    async def generate():
        full_answer = ""
        async for token in generate_answer(request.query, context, citations, ...):
            full_answer += token
            yield f"data: {json.dumps({'token': token})}\n\n"

        # Final message with citations and query_id
        yield f"data: {json.dumps({'done': True, 'citations': citations, 'query_id': query_id})}\n\n"

        # Log the completed answer
        await log_answer(query_id, full_answer, citations)

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/feedback")
async def submit_feedback(query_id: str, helpful: bool, comment: str | None = None):
    """
    Store user feedback (thumbs up/down) for quality tracking.
    This data will be used to improve retrieval and prompts over time.
    """
    db = get_db()
    db.add(FeedbackRecord(
        query_id=query_id,
        helpful=helpful,
        comment=comment,
        submitted_at=datetime.utcnow()
    ))
    db.commit()
    return {"status": "thank you"}
```

---

## 10. Phase 7 — Frontend / Interface

### 10.1 React Chat UI

**Key UI requirements:**
- Streaming response rendering (tokens appear as generated)
- Citation cards below each answer (click to open Confluence page)
- Thumbs up/down on each answer
- Conversation history (scoped to session)
- Confluence space filter dropdown
- "Searching documentation..." loading state

```
frontend/
├── src/
│   ├── components/
│   │   ├── ChatWindow.tsx       # Main chat container
│   │   ├── MessageBubble.tsx    # Individual message (user or bot)
│   │   ├── CitationCard.tsx     # Source citation with link to Confluence
│   │   ├── FeedbackButtons.tsx  # 👍 / 👎 + optional comment
│   │   ├── SpaceFilter.tsx      # Dropdown to filter by Confluence space
│   │   └── StreamingText.tsx    # Handles SSE token streaming
│   ├── hooks/
│   │   ├── useChat.ts           # Chat state + SSE connection
│   │   └── useFeedback.ts       # Feedback submission
│   ├── services/
│   │   └── api.ts               # Backend API client
│   └── App.tsx
```

### 10.2 Slack Bot (Recommended for Adoption)

A Slack bot dramatically increases adoption because engineers are already in Slack. In a channel, someone types a question — the bot answers immediately.

```python
from slack_bolt import App
from slack_bolt.adapter.fastapi import SlackRequestHandler

slack_app = App(
    token=os.environ["SLACK_BOT_TOKEN"],
    signing_secret=os.environ["SLACK_SIGNING_SECRET"]
)

@slack_app.event("app_mention")
async def handle_mention(event, say):
    """
    Respond when the bot is @mentioned in any channel.
    Example: "@DocsBot why did we choose PostgreSQL over MySQL?"
    """
    query = event["text"].replace(f"<@{slack_app.client.auth_test()['user_id']}>", "").strip()
    channel = event["channel"]
    thread_ts = event.get("thread_ts") or event["ts"]

    # Post a "thinking" message immediately
    thinking = await say(
        text="🔍 Searching documentation...",
        thread_ts=thread_ts
    )

    # Run the RAG pipeline
    result = await run_rag_pipeline(query)

    # Format response with citations as Confluence links
    blocks = format_slack_blocks(result["answer"], result["citations"])

    # Update the thinking message with the real answer
    await slack_app.client.chat_update(
        channel=channel,
        ts=thinking["ts"],
        blocks=blocks
    )
```

---

## 11. Phase 8 — Observability & Feedback Loop

### 11.1 What to Log

Every query creates a trace in **Langfuse** with:

```
Query Trace
├── Input: user query
├── Retrieval Span
│   ├── dense_search: top-20 candidates + scores
│   ├── sparse_search: top-20 candidates + scores  
│   ├── rrf_merge: merged ranking
│   └── rerank: final top-5 + rerank scores
├── Generation Span
│   ├── prompt: full prompt sent to LLM
│   ├── output: full answer
│   ├── token_usage: prompt/completion tokens
│   └── latency: time to first token, total time
└── Feedback (async)
    ├── helpful: true/false
    └── comment: optional text
```

### 11.2 Metrics Dashboard

Track these weekly:

| Metric | Target | Alert Threshold |
|---|---|---|
| Thumbs up rate | > 75% | < 60% |
| "No relevant docs found" rate | < 10% | > 20% |
| P95 query latency | < 3s | > 6s |
| Rerank top-1 score | > 0.5 avg | < 0.3 avg |
| Pages synced / failed | 100% success | any failure |
| Chunks with no queries (30d) | — | Monitor for coverage gaps |

### 11.3 Quality Improvement Workflow

**Weekly:**
1. Pull all queries with thumbs-down from the last week
2. For each bad answer, trace back through Langfuse: what was retrieved? What was the rerank score?
3. Categorise the failure:
   - **Wrong chunk retrieved** → chunking or metadata problem
   - **Right chunk retrieved, wrong answer** → prompt problem
   - **No chunk retrieved** → doc doesn't exist or needs to be written
   - **Answer correct but unhelpful** → format or detail level problem

**Monthly:**
1. Build a golden test set: 50 questions with known correct answers
2. Run the full pipeline on them and score
3. Track score over time as you improve chunking/prompts/reranking

---

## 12. Phase 9 — Security & Access Control

### Access Control Decision

This is the most complex governance question. **You have three options:**

| Option | Description | Complexity | Recommended If |
|---|---|---|---|
| **Flat access** | Bot has read access to all spaces; all users can query all docs | Low | All docs are non-sensitive and team is trusted |
| **Space-level RBAC** | Users can only query spaces they have Confluence access to | Medium | Some spaces are restricted to certain teams |
| **Page-level RBAC** | Check Confluence permissions per-chunk at query time | High | Strict data classification requirements |

**Recommended for most teams: Flat access with an acknowledgement screen.** Ship it simple, add RBAC later if it becomes a real requirement.

### Security Checklist

- [ ] API keys stored in environment variables / secret manager (never in code)
- [ ] HTTPS only on all endpoints
- [ ] Bot runs under a service account with read-only Confluence permissions
- [ ] Rate limiting on the `/chat` endpoint (prevent abuse)
- [ ] Input sanitisation — strip prompt injection attempts
- [ ] Webhook validation — verify `X-Atlassian-Token` header
- [ ] Query logs do not contain sensitive data from answers

### Prompt Injection Protection

```python
def sanitise_query(query: str) -> str:
    """
    Basic prompt injection protection.
    Strip attempts to override system instructions.
    """
    # Detect common injection patterns
    injection_patterns = [
        r"ignore (previous|above|all) instructions",
        r"you are now",
        r"system prompt",
        r"forget everything",
        r"act as",
    ]

    for pattern in injection_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            raise ValueError("Query contains disallowed patterns")

    # Truncate to prevent context flooding
    return query[:500]
```

---

## 13. Deployment & Infrastructure

### 13.1 Docker Compose (Development & Small Teams)

```yaml
version: "3.9"
services:
  backend:
    build: ./backend
    environment:
      - CONFLUENCE_URL=${CONFLUENCE_URL}
      - CONFLUENCE_API_TOKEN=${CONFLUENCE_API_TOKEN}
      - AI_CHAPTER_ENDPOINT=${AI_CHAPTER_ENDPOINT}
      - AI_CHAPTER_API_KEY=${AI_CHAPTER_API_KEY}
      - DATABASE_URL=postgresql://postgres:postgres@postgres:5432/docbot
      - QDRANT_URL=http://qdrant:6333
      - REDIS_URL=redis://redis:6379/0
      - LANGFUSE_SECRET_KEY=${LANGFUSE_SECRET_KEY}
    ports:
      - "8000:8000"
    depends_on: [postgres, qdrant, redis]

  celery_worker:
    build: ./backend
    command: celery -A app.ingestion.tasks worker --loglevel=info
    environment: *backend-env
    depends_on: [postgres, qdrant, redis]

  celery_beat:
    build: ./backend
    command: celery -A app.ingestion.tasks beat --loglevel=info
    environment: *backend-env
    depends_on: [redis]

  frontend:
    build: ./frontend
    ports:
      - "3000:3000"

  qdrant:
    image: qdrant/qdrant:latest
    volumes:
      - qdrant_data:/qdrant/storage
    ports:
      - "6333:6333"

  postgres:
    image: postgres:15
    volumes:
      - postgres_data:/var/lib/postgresql/data
    environment:
      - POSTGRES_PASSWORD=postgres
      - POSTGRES_DB=docbot

  redis:
    image: redis:7-alpine

  langfuse:
    image: langfuse/langfuse:latest
    ports:
      - "3001:3000"

volumes:
  qdrant_data:
  postgres_data:
```

### 13.2 Database Schema (PostgreSQL)

```sql
-- Track sync state for all Confluence pages
CREATE TABLE page_records (
    page_id         TEXT PRIMARY KEY,
    space_key       TEXT NOT NULL,
    title           TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    last_synced     TIMESTAMPTZ DEFAULT now(),
    chunk_count     INTEGER,
    sync_status     TEXT DEFAULT 'active'  -- active | deleted
);

-- Every query that comes in
CREATE TABLE query_logs (
    query_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID,
    query_text      TEXT NOT NULL,
    retrieved_chunks JSONB,             -- chunk IDs + scores
    answer_text     TEXT,
    citation_urls   TEXT[],
    top_rerank_score FLOAT,
    latency_ms      INTEGER,
    created_at      TIMESTAMPTZ DEFAULT now()
);

-- User feedback
CREATE TABLE feedback (
    id              SERIAL PRIMARY KEY,
    query_id        UUID REFERENCES query_logs(query_id),
    helpful         BOOLEAN NOT NULL,
    comment         TEXT,
    submitted_at    TIMESTAMPTZ DEFAULT now()
);

-- Sync event log
CREATE TABLE sync_events (
    id              SERIAL PRIMARY KEY,
    event_type      TEXT NOT NULL,    -- new_page | updated_page | deleted_page
    page_id         TEXT NOT NULL,
    page_title      TEXT,
    occurred_at     TIMESTAMPTZ DEFAULT now()
);

-- Indexes
CREATE INDEX idx_query_logs_created ON query_logs(created_at DESC);
CREATE INDEX idx_feedback_query_id ON feedback(query_id);
CREATE INDEX idx_page_records_space ON page_records(space_key);
```

---

## 14. Sprint Plan — 6-Week Roadmap

### Week 1 — Foundation
- [ ] Set up monorepo structure with Docker Compose
- [ ] Confluence API integration + page fetching for all target spaces
- [ ] HTML cleaning pipeline (`html_to_clean_text`)
- [ ] Chunking pipeline (RecursiveCharacterTextSplitter + heading pre-split)
- [ ] Qdrant instance setup, collection schema
- [ ] Embedding pipeline connected to AI chapter endpoint
- [ ] **Milestone:** All Confluence pages chunked and stored in Qdrant

### Week 2 — Retrieval Core
- [ ] Dense vector search implemented
- [ ] BM25/sparse search implemented
- [ ] RRF fusion implemented
- [ ] Cross-encoder reranker integrated and tested
- [ ] Context assembly with source attribution
- [ ] **Milestone:** Given a query, return top-5 relevant chunks from Qdrant

### Week 3 — Generation & API
- [ ] System prompt written and iterated on with 20 real test questions
- [ ] LLM call with streaming
- [ ] FastAPI backend: `/chat`, `/feedback`, `/health`
- [ ] Langfuse observability integration
- [ ] PostgreSQL schema + query logging
- [ ] **Milestone:** Full RAG pipeline works end-to-end via API call

### Week 4 — Interface
- [ ] React chat UI with streaming response rendering
- [ ] Citation cards with Confluence links
- [ ] Thumbs up/down feedback
- [ ] Slack bot integration
- [ ] **Milestone:** Internal team demo — 5 people use it for 1 day

### Week 5 — Sync & Hardening
- [ ] Celery + Redis async task queue
- [ ] Scheduled sync job (every 2 hours)
- [ ] Confluence webhook handler for real-time updates
- [ ] Change detection via content hash
- [ ] Input sanitisation + prompt injection protection
- [ ] Rate limiting on API
- [ ] **Milestone:** Docs stay in sync automatically; system handles edge cases

### Week 6 — Quality & Launch
- [ ] Build golden test set (50 questions + expected answers)
- [ ] Run evaluation, score, fix top failure modes
- [ ] Set up metrics dashboard in Langfuse
- [ ] Documentation for the team (how to use, how to contribute docs)
- [ ] Soft launch to full engineering team
- [ ] **Milestone:** Live for entire team with monitoring in place

---

## 15. Failure Modes & Mitigations

| Failure | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Stale docs — bot answers from outdated page | High | High | Webhook sync + show `last_updated` date on citations |
| Hallucination — LLM invents answer | Medium | High | Strict system prompt: "only use context"; refuse if rerank score low |
| Wrong chunk retrieved | High | Medium | Hybrid search + reranker; improve chunking on failure cases |
| Context window overflow | Low | Medium | Token budget on context assembly; drop lowest-ranked chunks first |
| Confluence API rate limit | Medium | Low | Exponential backoff; batch size limits; off-hours full re-sync |
| Qdrant downtime during query | Low | High | Health check endpoint; graceful error message to users |
| Cross-page knowledge gaps | Medium | Medium | Add cross-page linking in chunk metadata; retrieve related pages |
| Prompt injection from users | Low | Medium | Input sanitiser; monitor Langfuse for anomalous prompts |
| Embedding model changes | Low | High | Version-lock embedding model; re-embed all if model changes |

---

## 16. Cost Model

### At 100 questions/day, estimated costs:

| Component | Cost Model | Estimate |
|---|---|---|
| Embeddings (AI chapter endpoint) | Per token, queries only (~100 tokens each) | Minimal — 10K tokens/day |
| LLM generation (AI chapter endpoint) | Per token (~1500 output tokens/query) | 150K tokens/day |
| Qdrant (self-hosted) | Fixed infra cost | ~$20–50/mo (small VM) |
| PostgreSQL (self-hosted) | Fixed infra cost | Shared with other services |
| Redis (self-hosted) | Fixed infra cost | < $5/mo |
| Langfuse (self-hosted) | Fixed infra cost | < $10/mo |
| **Reranker (local cross-encoder)** | CPU inference, free | $0 |

**Total marginal cost per query:** Almost entirely your AI chapter endpoint usage.  
**Estimated infra fixed cost:** ~$50–100/month for self-hosted components.

---

## 17. Future Enhancements

These are **not** in scope for v1 but should be on your roadmap:

### Short-term (after launch)
- **Multi-turn conversation** — maintain context across follow-up questions ("What about the retry policy?" — knowing it refers to the last topic)
- **Query suggestions** — show popular questions on the home screen
- **Space/label filtering in UI** — let users scope questions to "payments" or "infrastructure"
- **Admin dashboard** — show ingestion status, sync health, coverage metrics

### Medium-term
- **PDF/diagram support** — extract text from attached PDFs; describe architecture diagrams using vision model
- **Slack channel memory** — in a channel, the bot remembers previous questions in the thread
- **Question → Confluence link** — "I don't have the answer but here are the most relevant pages" fallback
- **Automated test generation** — use the bot itself to generate QA pairs for your golden test set

### Long-term
- **Proactive notifications** — "This page you frequently query was just updated"
- **Gap detection** — "These questions had no good answers. You might want to write documentation for them."
- **Fine-tuned reranker** — Train on your own thumbs-up/down data for domain-specific ranking
- **Page-level access control** — Per-user Confluence permission checks before returning chunks

---

## Appendix A: Environment Variables Reference

```bash
# Confluence
CONFLUENCE_URL=https://your-org.atlassian.net
CONFLUENCE_API_TOKEN=your_token_here
CONFLUENCE_SPACES=PROD,ARCH,ENG      # Comma-separated space keys to index

# AI Chapter
AI_CHAPTER_ENDPOINT=https://your-ai-chapter-api.internal
AI_CHAPTER_API_KEY=your_key_here
AI_CHAPTER_EMBED_MODEL=text-embedding-3-small
AI_CHAPTER_LLM_MODEL=your-model-name

# Infrastructure
DATABASE_URL=postgresql://user:pass@host:5432/docbot
QDRANT_URL=http://localhost:6333
REDIS_URL=redis://localhost:6379/0

# Slack (optional)
SLACK_BOT_TOKEN=xoxb-...
SLACK_SIGNING_SECRET=...

# Observability
LANGFUSE_SECRET_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_HOST=http://localhost:3001

# App
SECRET_KEY=random_32_char_string
ENVIRONMENT=production
LOG_LEVEL=INFO
```

---

## Appendix B: Minimal Requirements for Launch

Before going live, these **must** be true:

1. ✅ All pages from target Confluence spaces are indexed
2. ✅ Pages re-sync within 2 hours of a change
3. ✅ Every answer includes at least one Confluence citation
4. ✅ "No answer found" rate is below 15%
5. ✅ P95 query latency is under 5 seconds
6. ✅ Thumbs up/down feedback is logging correctly
7. ✅ Langfuse traces are visible for every query
8. ✅ At least one person other than the builder has used it and approved
9. ✅ The team knows the bot can be wrong — link to Confluence is always shown

---

*This document is a living blueprint. Update it as architectural decisions are made and as the system evolves post-launch.*
