# Complete Guide to RAG (Retrieval-Augmented Generation)

## Table of Contents
1. [What is RAG?](#what-is-rag)
2. [Why Do We Need RAG?](#why-do-we-need-rag)
3. [Core Components](#core-components)
4. [System Architecture](#system-architecture)
5. [Data Flow Process](#data-flow-process)
6. [Implementation Details](#implementation-details)
7. [Advanced Features](#advanced-features)
8. [Best Practices](#best-practices)
9. [Current Backend Upgrade Notes](#current-backend-upgrade-notes)

---

## What is RAG?

**RAG (Retrieval-Augmented Generation)** is like having a super-smart assistant that can:
1. **Remember everything** it has read (Retrieval)
2. **Find relevant information** quickly when you ask questions
3. **Generate intelligent answers** using both its knowledge and the specific information it found

Think of it as combining a **search engine** with a **smart writer** - it searches through your documents to find relevant information, then uses AI to write a comprehensive answer based on what it found.

```mermaid
graph LR
    A[Your Question] --> B[Search Documents]
    B --> C[Find Relevant Info]
    C --> D[AI Generates Answer]
    D --> E[Smart Response]
    
    style A fill:#e1f5fe
    style E fill:#e8f5e8
```

---

## Why Do We Need RAG?

### The Problem with Traditional AI
- **Knowledge Cutoff**: AI models are trained on data up to a specific date
- **No Access to Private Data**: Can't access your company documents, databases, or recent information
- **Hallucination**: Sometimes makes up answers that sound correct but are wrong

### How RAG Solves These Problems
- **Always Up-to-Date**: Uses your latest documents and data
- **Factual Accuracy**: Answers are based on real documents you provide
- **Transparency**: Shows exactly which documents the answer came from
- **Privacy**: Works with your private, sensitive information

```mermaid
graph TD
    A[Traditional AI] --> B[Limited Knowledge]
    A --> C[Outdated Information]
    A --> D[May Hallucinate]
    
    E[RAG System] --> F[Your Latest Data]
    E --> G[Factual Answers]
    E --> H[Shows Sources]
    E --> I[Private & Secure]
    
    style A fill:#ffebee
    style E fill:#e8f5e8
```

---

## Core Components

### 1. **Document Store** ðŸ“š
**What it is**: A digital library that stores all your documents
**What it does**: Keeps your documents organized and searchable
**Examples**: Confluence pages, PDFs, Word documents, databases

### 2. **Vector Database** ðŸ§ 
**What it is**: A special type of database that understands meaning, not just words
**What it does**: Stores "embeddings" (mathematical representations of text meaning)
**Why it's special**: Can find documents that are *semantically* similar (same meaning, different words)

### 3. **Embedding Model** ðŸ”„
**What it is**: An AI that converts text into numbers (vectors)
**What it does**: Transforms both your documents and questions into a format the computer can compare
**Example**: "car" and "automobile" would have very similar vector representations

### 4. **Retrieval System** ðŸ”
**What it is**: The search engine of your RAG system
**What it does**: Finds the most relevant documents for your question
**How it works**: Compares your question's vector with document vectors

### 5. **Language Model (LLM)** ðŸ¤–
**What it is**: The AI that generates human-like responses
**What it does**: Takes the relevant documents and your question, then writes a comprehensive answer
**Examples**: GPT, Claude, Llama

### 6. **Reranker** âš¡
**What it is**: A quality control system for search results
**What it does**: Re-orders search results to put the most relevant documents first
**Why it's needed**: Improves answer accuracy by prioritizing better sources

### 7. **Hybrid Search Engine** ðŸŽ¯
**What it is**: Search that combines dense vector retrieval with keyword-based lexical retrieval
**What it does**: Runs dense search and keyword search, then combines the result sets with weighted Reciprocal Rank Fusion (RRF)
**How it works**: Uses NVIDIA embeddings for semantic search and weighted keyword scoring over indexed payload text for lexical search
**Why it's powerful**: It improves recall before the optional NVIDIA reranker selects the final evidence

---

## System Architecture

### High-Level Overview

```mermaid
graph TB
    subgraph "User Interface"
        A[Web Chat Interface]
        B[Mobile App]
    end
    
    subgraph "API Layer"
        C[REST API]
        D[Authentication]
    end
    
    subgraph "RAG Pipeline"
        E[Query Processing]
        F[Vector Search]
        G[Reranking]
        H[Context Assembly]
        I[Answer Generation]
    end
    
    subgraph "Data Storage"
        J[Vector Database<br/>Qdrant]
        K[Document Store<br/>Confluence]
        L[Chat History<br/>PostgreSQL]
    end
    
    subgraph "AI Services"
        M[Embedding Model<br/>NVIDIA]
        N[LLM<br/>Llama 3.3]
        O[Rerank Model<br/>Mistral 4B]
    end
    
    A --> C
    B --> C
    C --> D
    D --> E
    F --> G[Upsert Qdrant Points]
    F --> J
    F --> G
    G --> O
    G --> H
    H --> I
    I --> N
    I --> A
    
    F --> M
    K --> M
    
    style A fill:#2196f3,stroke:#1976d2,stroke-width:2px,color:#ffffff
    style J fill:#ff9800,stroke:#f57c00,stroke-width:2px,color:#ffffff
    style M fill:#9c27b0,stroke:#7b1fa2,stroke-width:2px,color:#ffffff
    style N fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
```

### Detailed Component Architecture

```mermaid
graph TB
    subgraph "Frontend Layer"
        A1[Angular Chat UI]
        A2[Real-time Messaging]
        A3[Source Citations]
    end
    
    subgraph "Backend Services"
        B1[FastAPI Server]
        B2[Authentication Service]
        B3[Chat Management]
        B4[Health Monitoring]
    end
    
    subgraph "RAG Core Engine"
        C1[Query Processor]
        C2[Hybrid Search Engine]
        C3[Context Builder]
        C4[Response Generator]
        C5[Citation Tracker]
    end
    
    subgraph "Search Components"
        D1[Dense Search<br/>Vector Similarity]
        D2[Sparse Search<br/>Keyword Matching]
        D3[Reciprocal Rank Fusion]
    end
    
    subgraph "Data Processing"
        E1[Document Chunker]
        E2[Embedding Generator]
        E3[Metadata Extractor]
    end
    
    subgraph "External Storage"
        F1[Qdrant Vector DB]
        F2[Confluence API]
        F3[PostgreSQL Database]
    end
    
    subgraph "AI Models"
        G1[NVIDIA Embeddings]
        G2[Llama 3.3 LLM]
        G3[Mistral Reranker]
    end
    
    A1 --> B1
    B1 --> C1
    C1 --> C2
    C2 --> D1
    C2 --> D2
    D1 --> D3
    D2 --> D3
    D3 --> C3
    C3 --> C4
    C4 --> A1
    
    C2 --> F1
    C2 --> F2
    E1 --> E2
    E2 --> G1
    C4 --> G2
    D3 --> G3
    
    style C1 fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
    style C2 fill:#ff9800,stroke:#f57c00,stroke-width:2px,color:#ffffff
    style F1 fill:#9c27b0,stroke:#7b1fa2,stroke-width:2px,color:#ffffff
    style G1 fill:#2196f3,stroke:#1976d2,stroke-width:2px,color:#ffffff
```

---

## Data Flow Process

### 1. Document Ingestion Process

```mermaid
sequenceDiagram
    participant User
    participant System
    participant Confluence
    participant Chunker
    participant Embedder
    participant VectorDB
    
    User->>System: Trigger document sync
    System->>Confluence: Fetch latest pages
    Confluence-->>System: Return documents
    System->>Chunker: Break into smaller pieces
    Chunker-->>System: Return chunks
    System->>Embedder: Convert to vectors
    Embedder-->>System: Return embeddings
    System->>VectorDB: Store vectors + metadata
    VectorDB-->>System: Confirm storage
    System-->>User: Sync complete
    
    Note over Chunker: Smart chunking preserves context<br/>while staying under token limits
    Note over Embedder: Creates mathematical representations<br/>that capture semantic meaning
```

### 2. Question Answering Process

```mermaid
sequenceDiagram
    participant User
    participant API
    participant QueryProcessor
    participant HybridSearch
    participant Reranker
    participant LLM
    participant UI
    
    User->>API: "How do I reset my password?"
    API->>QueryProcessor: Process query
    QueryProcessor->>QueryProcessor: Clean & optimize query
    QueryProcessor->>HybridSearch: Dense vector search + keyword retrieval
    
    HybridSearch->>HybridSearch: Dense search (embeddings)
    HybridSearch->>HybridSearch: Keyword scoring over payload text
    HybridSearch->>HybridSearch: Weighted local RRF fusion
    
    HybridSearch-->>Reranker: Top 20 candidates
    Reranker->>Reranker: Cross-encoder reranking
    Reranker-->>QueryProcessor: Top 8 best matches
    
    QueryProcessor->>LLM: Generate answer with context
    LLM-->>API: Generated response + citations
    API-->>UI: Stream response to user
    UI-->>User: Display answer with sources
    
    Note over HybridSearch: Single query combines semantic<br/>and lexical search efficiently
    Note over Reranker: AI model ensures precise<br/>relevance scoring
```

### 3. Hybrid Search Strategy

```mermaid
graph TD
    A["User Query: password reset"] --> B[Qdrant Hybrid Search]
    
    B --> C[Dense Vector Search]
    B --> D[Keyword Payload Search]
    
    C --> E["Semantic Similarity | Neural embeddings"]
    D --> F["Lexical Matching | weighted keyword score"]
    
    E --> G[Weighted RRF Fusion]
    F --> G
    
    G --> H[Top 20 Candidates]
    H --> I[AI Cross-Encoder Reranker]
    I --> J[Final Top 8 Results]
    J --> K[Answer Generation]
    
    style A fill:#2196f3,stroke:#1976d2,stroke-width:2px,color:#ffffff
    style B fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
    style G fill:#ff9800,stroke:#f57c00,stroke-width:2px,color:#ffffff
    style K fill:#9c27b0,stroke:#7b1fa2,stroke-width:2px,color:#ffffff
```

---

## Implementation Details

### Current Hybrid Retrieval Architecture

The current backend uses a two-lane retrieval strategy rather than native Qdrant sparse vectors:

1. Dense retrieval embeds the user query with NVIDIA embeddings and searches Qdrant vectors.
2. Keyword retrieval scores indexed payload text for exact terms, titles, headings, acronyms, and operational names.
3. Weighted Reciprocal Rank Fusion combines dense and keyword result lists.
4. The optional NVIDIA reranker reranks top candidates before context assembly.
5. If NVIDIA reranking fails, the backend falls back to local lexical reranking.

```mermaid
graph TD
    A[User Query] --> B[Embed Query]
    B --> C[Qdrant Dense Search]
    A --> D[Keyword Payload Scoring]
    C --> E[Weighted RRF Fusion]
    D --> E
    E --> F[NVIDIA Reranker]
    F --> G[Top Context Chunks]
    F -. failure .-> H[Local Lexical Reranker]
    H --> G
    G --> I[LLM Answer]
```
### Document Chunking Strategy

**Problem**: AI models have token limits, but documents can be very long.
**Solution**: Break documents into smaller, overlapping chunks.

```mermaid
graph LR
    A["Large Document | 5000 words"] --> B["Chunk 1 | 800 words"]
    A --> C["Chunk 2 | 800 words + overlap"]
    A --> D["Chunk 3 | 800 words + overlap"]
    A --> E["Chunk N | Final chunk"]
    
    B --> F[Embedding 1]
    C --> G[Embedding 2]
    D --> H[Embedding 3]
    E --> I[Embedding N]
    
    F --> J[Vector Database]
    G --> J
    H --> J

    
    style A fill:#f44336,stroke:#d32f2f,stroke-width:2px,color:#ffffff
    style J fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
```

### Vector Embeddings Explained

Think of embeddings like a **GPS coordinate system for meanings**:

```mermaid
graph TD
    A["Text: The car is red"] --> B[Embedding Model]
    B --> C["Vector: [0.2, -0.8, 0.5, 0.1, ...] | 1536 dimensions"]
    
    D["Text: The automobile is crimson"] --> B
    B --> E["Vector: [0.3, -0.7, 0.6, 0.0, ...] | Similar to first!"]
    
    F["Text: I love pizza"] --> B
    B --> G["Vector: [-0.5, 0.9, -0.2, 0.8, ...] | Very different"]
    
    C --> H[Similar meanings = Similar vectors]
    E --> H
    G --> I[Different meanings = Different vectors]
    
    style C fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
    style E fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
    style G fill:#f44336,stroke:#d32f2f,stroke-width:2px,color:#ffffff
```

### Reranking Process

**Why needed**: Vector search is good but not perfect. Reranking adds a second layer of intelligence.

```mermaid
graph TD
    A["Initial Search Results | Vector similarity scores"] --> B[Cross-Encoder Reranker]
    
    B --> C["Analyzes query + document together | More expensive but accurate"]
    
    C --> D["Reordered Results | Best matches first"]
    
    subgraph "Before Reranking"
        E["1. Document A - Score: 0.85"]
        F["2. Document B - Score: 0.82"]
        G["3. Document C - Score: 0.80"]
    end
    
    subgraph "After Reranking"
        H["1. Document C - Score: 0.95"]
        I["2. Document A - Score: 0.88"]
        J["3. Document B - Score: 0.75"]
    end
    
    E --> B
    F --> B
    G --> B
    
    B --> H
    B --> I
    B --> J
    
    style C fill:#ff9800,stroke:#f57c00,stroke-width:2px,color:#ffffff
    style H fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
```

---

## Advanced Features

### 1. **Background Ingestion and Reindex Jobs**

Ingestion runs as a background job so the API does not block while Confluence pages are fetched, chunked, embedded, and written to Qdrant.

```mermaid
graph TD
    A[POST /api/ingest/space] --> B[Create Job]
    A2[POST /api/ingest/reindex/space] --> B
    B --> C[Fetch Confluence Pages]
    C --> D[Chunk Pages]
    D --> E[Create Embeddings]
    E --> F[Ensure Qdrant Collection]
    F --> G[Upsert Vectors]
    G --> H[Record Postgres Sync Metadata]
    H --> I[Job Complete]
    I --> J["GET /api/ingest/jobs/{job_id}"]
```

Supported ingestion endpoints:

```http
POST /api/ingest/space
POST /api/ingest/creator
POST /api/ingest/reindex/space
POST /api/ingest/reindex/creator
GET  /api/ingest/jobs/{job_id}
DELETE /api/ingest/reset
```

Use reindex endpoints when Qdrant and Postgres drift, when the embedding model changes, or when chunking behavior changes.
### 2. **Streaming Responses**

Real-time answer generation for better user experience:

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant Backend
    participant LLM
    
    User->>Frontend: Submit question
    Frontend->>Backend: HTTP request
    Backend->>LLM: Generate answer (stream=true)
    
    loop Real-time streaming
        LLM-->>Backend: Token chunk
        Backend-->>Frontend: Send token
        Frontend-->>User: Display token
    end
    
    Backend-->>Frontend: Stream complete
    Frontend-->>User: Show sources
    
    Note over User,LLM: User sees answer being<br/>typed in real-time
```

### 3. **Citation System**

Tracks which documents contributed to each answer:

```mermaid
graph TD
    A[Retrieved Documents] --> B[Answer Generation]
    B --> C[Track Source References]
    
    C --> D[Inline Citations]
    C --> E[Source List]
    
    subgraph "Example Output"
        F["Answer with citations [1], [2]"]
        G["Sources: [1] User Guide [2] Admin Manual"]
    end
    
    D --> F
    E --> G
    
    style F fill:#2196f3,stroke:#1976d2,stroke-width:2px,color:#ffffff
    style G fill:#9c27b0,stroke:#7b1fa2,stroke-width:2px,color:#ffffff
```

---

## Best Practices

### 1. **Document Quality**
- **Structure**: Use clear headings and sections
- **Completeness**: Ensure important information isn't fragmented
- **Freshness**: Keep documents updated regularly

### 2. **Chunking Strategy**
- **Size**: 800-1600 tokens per chunk (optimal for most models)
- **Overlap**: 10-20% overlap between chunks to preserve context
- **Boundaries**: Split at natural boundaries (paragraphs, sections)

### 3. **Search Optimization**
- **Weighted Hybrid Retrieval**: Combine dense vector search and keyword scoring with weighted RRF
- **Keyword Scoring**: Use title, heading, and content weighting for exact-term recall
- **Cross-Encoder Reranking**: Use specialized models for final ranking
- **Field Weighting**: Apply different weights to titles, headings, and content
- **Fallback Mechanisms**: Graceful degradation when advanced features unavailable

### 4. **Performance Tuning**

```mermaid
graph TD
    A[Performance Optimization] --> B[Retrieval Speed]
    A --> C[Answer Quality]
    A --> D[Cost Efficiency]
    
    B --> B1[Vector Index Optimization]
    B --> B2[Batch Processing]
    B --> B3[Caching Strategies]
    
    C --> C1[Chunk Size Tuning]
    C --> C2[Reranking Models]
    C --> C3[Context Window Management]
    
    D --> D1[Model Selection]
    D --> D2[Request Batching]
    D --> D3[Resource Monitoring]
    
    style A fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
    style B fill:#2196f3,stroke:#1976d2,stroke-width:2px,color:#ffffff
    style C fill:#ff9800,stroke:#f57c00,stroke-width:2px,color:#ffffff
    style D fill:#9c27b0,stroke:#7b1fa2,stroke-width:2px,color:#ffffff
```

---

## Monitoring and Maintenance

### System Health Dashboard

```mermaid
graph TD
    A[System Monitoring] --> B[API Health]
    A --> C[Database Status]
    A --> D[AI Service Status]
    A --> E[Query Performance]
    
    B --> B1[Response Times]
    B --> B2[Error Rates]
    B --> B3[Throughput]
    
    C --> C1[Vector DB Connection]
    C --> C2[Document Sync Status]
    C --> C3[Storage Usage]
    
    D --> D1[Model Availability]
    D --> D2[Token Usage]
    D --> D3[Rate Limits]
    
    E --> E1[Search Latency]
    E --> E2[Answer Quality Scores]
    E --> E3[User Satisfaction]
    
    style A fill:#4caf50,stroke:#388e3c,stroke-width:2px,color:#ffffff
```

---

## Configuration Reference

### Environment Variables

```env
# Core AI Settings
AI_PROVIDER=nvidia
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_API_KEY=your-api-key
NVIDIA_EMBED_MODEL=nvidia/llama-nemotron-embed-1b-v2
NVIDIA_LLM_MODEL=meta/llama-3.3-70b-instruct
NVIDIA_RERANK_MODEL=nvidia/nv-rerankqa-mistral-4b-v3

# Database (PostgreSQL required)
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag_chatbot

# Reranking
AI_RERANK_ENABLED=true
AI_RERANK_TOP_K=20

# Retrieval Tuning
RETRIEVAL_TOP_K=20
GENERATION_TOP_K=5
MIN_RELEVANCE_SCORE=0.01
HYBRID_DENSE_WEIGHT=1.0
HYBRID_KEYWORD_WEIGHT=1.0

# Index Versioning
CHUNKING_VERSION=chunking:v1

# Optional Chunking Knobs
CHUNK_SIZE=1600
CHUNK_OVERLAP=200
MIN_CHUNK_SIZE=150
PRESERVE_HEADING_CONTEXT=true
```

---

## Current Backend Upgrade Notes

This project now includes production-oriented backend upgrades beyond the basic RAG flow.

### Background Jobs

`POST /api/ingest/space` and `POST /api/ingest/creator` create background jobs and return `202 Accepted` with a `job_id`. Poll job state with `GET /api/ingest/jobs/{job_id}`.

### Forced Reindex

Use these endpoints to rebuild vectors even when content hashes are unchanged:

```http
POST /api/ingest/reindex/space
POST /api/ingest/reindex/creator
```

This solves the Postgres/Qdrant drift case where ingestion reports many skipped pages but Qdrant has no collection.

### Index Metadata

Postgres `page_records` now stores `embedding_model`, `chunking_version`, and `vector_size`. A page is skipped only when the content hash and index metadata all match. Old rows without this metadata are treated as stale and reindexed once.

### Reranking

When `AI_RERANK_ENABLED=true`, retrieval calls the NVIDIA reranker after dense + keyword fusion. If reranking fails, the backend logs the failure and falls back to local lexical reranking.

### Hybrid Weights

Weighted RRF is tunable with:

```env
HYBRID_DENSE_WEIGHT=1.0
HYBRID_KEYWORD_WEIGHT=1.0
```

Increase keyword weight for exact terms, product names, page titles, acronyms, and IDs. Increase dense weight for broader semantic questions.

### Recovery Playbook

If chat fails with Qdrant `404 Not Found` for `/collections/confluence_chunks/points/search`, check the last ingestion job. If it shows `chunks: 0` and many skipped pages, run:

```http
POST /api/ingest/reindex/space
Content-Type: application/json

{
  "space_key": "dodokpo"
}
```

Then poll the returned job id. A healthy rebuild should produce `chunks` greater than zero and the Qdrant collection should appear in the dashboard.

### Verification

Run backend tests with:

```powershell
$env:TEST_DATABASE_URL="postgresql://postgres:postgres@localhost:5432/rag_chatbot_test"
pytest backend/tests
```

Ensure the test database exists before running:

```powershell
createdb rag_chatbot_test
```

---

## Conclusion

RAG systems transform static AI into dynamic, knowledgeable assistants that can work with your specific data. By combining powerful search capabilities with advanced language models, RAG provides:

- **Accurate, source-backed answers**
- **Real-time access to your latest information**
- **Transparent reasoning with citations**
- **Scalable, maintainable architecture**

This system architecture ensures your RAG implementation is robust, efficient, and ready for production use while maintaining the flexibility to evolve with your needs.

---

## Glossary

**Embedding**: A numerical representation of text that captures its semantic meaning  
**Vector Database**: A specialized database optimized for similarity search on high-dimensional vectors  
**Chunking**: The process of breaking large documents into smaller, manageable pieces  
**Retrieval**: The process of finding relevant documents based on a query  
**Generation**: The process of creating human-like text responses using AI  
**Reranking**: A secondary ranking process that improves the relevance of search results  
**Cross-encoder**: A type of AI model that directly compares query-document pairs for relevance  
**Semantic Search**: Search based on meaning rather than just keyword matching  
**Sparse Vector**: High-dimensional vector with mostly zero values, used for efficient lexical search
**Dense Vector**: Compact vector representation from neural embeddings for semantic search
**Hybrid Search**: Combination of dense semantic search and keyword lexical scoring
**Weighted RRF**: Local weighted Reciprocal Rank Fusion for combining dense and keyword result lists
**TF-IDF**: Term Frequency-Inverse Document Frequency, a statistical measure for word importance
**Field Weighting**: Assigning different importance levels to titles, headings, and content
**Token**: The basic unit of text processing in AI models (roughly 0.75 words)  
**Hallucination**: When AI generates information that sounds plausible but is factually incorrect


