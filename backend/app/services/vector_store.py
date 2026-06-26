from __future__ import annotations

from typing import Any
import re
from collections import Counter

import httpx

from app.config import Settings
from app.schemas import DocumentChunk, RetrievedChunk


class QdrantVectorStore:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=30)
        self._owns_client = client is None
        self._sparse_enabled = getattr(settings, 'enable_sparse_vectors', True)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> str:
        response = await self._client.get(f"{self._settings.qdrant_url.rstrip('/')}/")
        return "ok" if response.status_code < 500 else "unhealthy"

    async def ensure_collection(self, vector_size: int) -> None:
        base = f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}"

        existing = await self._client.get(base)
        if existing.status_code == 200:
            config = existing.json()["result"]["config"]["params"]
            
            # Check if collection has sparse vector support
            has_sparse = "sparse_vectors" in config and config["sparse_vectors"]
            needs_sparse = self._sparse_enabled
            
            if needs_sparse and not has_sparse:
                # Collection exists but doesn't support sparse vectors
                # We need to recreate it
                print(f"Recreating collection '{self._settings.qdrant_collection}' to add sparse vector support...")
                await self._client.delete(base)
            elif not needs_sparse and has_sparse:
                # Collection has sparse vectors but we don't need them - that's fine
                pass
            elif "vectors" in config:
                # Check dense vector configuration
                vector_config = config["vectors"]
                if isinstance(vector_config, dict):
                    if "size" in vector_config:
                        current_size = vector_config["size"]
                    elif "dense" in vector_config:
                        current_size = vector_config["dense"]["size"]
                    else:
                        current_size = None
                        
                    if current_size and current_size != vector_size:
                        raise ValueError(
                            f"Collection '{self._settings.qdrant_collection}' exists with vector size "
                            f"{current_size}, but pipeline expects {vector_size}."
                        )
                        
            # If we reach here and collection exists with compatible config, return
            if existing.status_code == 200:
                existing_check = await self._client.get(base)
                if existing_check.status_code == 200:
                    return

        if existing.status_code != 404 and existing.status_code != 200:
            existing.raise_for_status()

        # Create new collection with appropriate configuration
        if self._sparse_enabled:
            payload = {
                "vectors": {
                    "dense": {"size": vector_size, "distance": "Cosine"}
                },
                "sparse_vectors": {
                    "text": {"distance": "Dot"}
                },
                "on_disk_payload": True,
            }
        else:
            payload = {
                "vectors": {"size": vector_size, "distance": "Cosine"},
                "on_disk_payload": True,
            }
        
        response = await self._client.put(base, json=payload)
        response.raise_for_status()
        print(f"Created collection '{self._settings.qdrant_collection}' with sparse vectors: {self._sparse_enabled}")

    async def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        # Check collection configuration to determine vector format
        collection_info = await self._get_collection_info()
        has_sparse_support = self._has_sparse_support(collection_info)
        
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            point_data = {
                "id": _stable_numeric_id(chunk.chunk_id),
                "payload": {
                    "chunk_id": chunk.chunk_id,
                    "page_id": chunk.page_id,
                    "page_title": chunk.page_title,
                    "page_url": chunk.page_url,
                    "space_key": chunk.space_key,
                    "section_heading": chunk.section_heading,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                    "chunk_index": chunk.chunk_index,
                    "total_chunks": chunk.total_chunks,
                    "metadata": chunk.metadata or {},
                },
            }
            
            if self._sparse_enabled and has_sparse_support:
                # Use named vectors format for collections with sparse support
                point_data["vector"] = {
                    "dense": embedding,
                    "text": _create_sparse_vector(chunk)
                }
            else:
                # Use simple vector format for legacy collections
                point_data["vector"] = embedding
                
            points.append(point_data)
            
        response = await self._client.put(
            f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}/points",
            params={"wait": "true"},
            json={"points": points},
        )
        response.raise_for_status()

    async def delete_pages(self, page_ids: list[str]) -> None:
        if not page_ids:
            return
        response = await self._client.post(
            f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}/points/delete",
            params={"wait": "true"},
            json={
                "filter": {
                    "must": [
                        {"key": "page_id", "match": {"any": page_ids}},
                    ]
                }
            },
        )
        if response.status_code == 404:
            return
        response.raise_for_status()

    async def dense_search(
        self,
        query_vector: list[float],
        *,
        limit: int,
        space_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        # Check collection configuration to determine search format
        collection_info = await self._get_collection_info()
        has_sparse_support = self._has_sparse_support(collection_info)
        
        payload: dict[str, Any] = {
            "limit": limit, 
            "with_payload": True
        }
        
        if self._sparse_enabled and has_sparse_support:
            payload["vector"] = {"name": "dense", "vector": query_vector}
        else:
            payload["vector"] = query_vector
            
        if space_filter:
            payload["filter"] = _space_filter(space_filter)

        response = await self._client.post(
            f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}/points/search",
            json=payload,
        )
        response.raise_for_status()
        return [_point_to_chunk(point) for point in response.json().get("result", [])]
    
    async def _get_collection_info(self) -> dict:
        """Get collection configuration info."""
        response = await self._client.get(
            f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}"
        )
        response.raise_for_status()
        return response.json()["result"]["config"]["params"]
    
    def _has_sparse_support(self, collection_info: dict) -> bool:
        """Check if collection supports sparse vectors."""
        return "sparse_vectors" in collection_info and collection_info["sparse_vectors"]

    async def keyword_search(self, query: str, *, limit: int, space_filter: str | None = None) -> list[RetrievedChunk]:
        """Enhanced keyword search using Qdrant sparse vectors for better lexical matching."""
        # Check if collection supports sparse vectors
        try:
            collection_info = await self._get_collection_info()
            has_sparse_support = self._has_sparse_support(collection_info)
        except Exception:
            has_sparse_support = False
            
        if not self._sparse_enabled or not has_sparse_support:
            # Fallback to basic keyword search
            return await self._basic_keyword_search(query, limit=limit, space_filter=space_filter)
            
        # Use Qdrant sparse vector search
        try:
            sparse_query = _create_sparse_query(query)
            
            payload: dict[str, Any] = {
                "vector": {
                    "name": "text", 
                    "vector": sparse_query
                },
                "limit": limit,
                "with_payload": True,
            }
            
            if space_filter:
                payload["filter"] = _space_filter(space_filter)

            response = await self._client.post(
                f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}/points/search",
                json=payload,
            )
            response.raise_for_status()
            return [_point_to_chunk(point) for point in response.json().get("result", [])]
        except Exception:
            # Fallback to basic keyword search if sparse search fails
            return await self._basic_keyword_search(query, limit=limit, space_filter=space_filter)
    
    async def hybrid_search(
        self,
        query: str,
        query_vector: list[float],
        *,
        limit: int,
        space_filter: str | None = None,
        alpha: float = 0.5
    ) -> list[RetrievedChunk]:
        """Hybrid search combining dense and sparse vectors in a single Qdrant query."""
        if not self._sparse_enabled:
            # Fallback to separate searches
            from app.core.retrieval import reciprocal_rank_fusion
            dense_results = await self.dense_search(query_vector, limit=limit, space_filter=space_filter)
            sparse_results = await self.keyword_search(query, limit=limit, space_filter=space_filter)
            return reciprocal_rank_fusion([dense_results, sparse_results], limit=limit)
        
        # Native Qdrant hybrid search
        sparse_query = _create_sparse_query(query)
        
        payload: dict[str, Any] = {
            "prefetch": [
                {
                    "query": query_vector,
                    "using": "dense",
                    "limit": limit * 2
                },
                {
                    "query": sparse_query,
                    "using": "text", 
                    "limit": limit * 2
                }
            ],
            "query": {
                "fusion": "rrf"
            },
            "limit": limit,
            "with_payload": True
        }
        
        if space_filter:
            payload["filter"] = _space_filter(space_filter)

        response = await self._client.post(
            f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}/points/query",
            json=payload,
        )
        response.raise_for_status()
        return [_point_to_chunk(point) for point in response.json().get("result", [])]
    
    async def _basic_keyword_search(self, query: str, *, limit: int, space_filter: str | None = None) -> list[RetrievedChunk]:
        """Fallback basic keyword search for backward compatibility."""
        from app.core.retrieval import keyword_score
        
        payload: dict[str, Any] = {"limit": max(limit * 5, 50), "with_payload": True, "with_vector": False}
        if space_filter:
            payload["filter"] = _space_filter(space_filter)

        response = await self._client.post(
            f"{self._settings.qdrant_url.rstrip('/')}/collections/{self._settings.qdrant_collection}/points/scroll",
            json=payload,
        )
        response.raise_for_status()
        points = response.json().get("result", {}).get("points", [])
        scored = []
        for point in points:
            chunk = _point_to_chunk(point)
            score = keyword_score(query, f"{chunk.page_title} {chunk.section_heading or ''} {chunk.text}")
            if score > 0:
                scored.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        page_title=chunk.page_title,
                        page_url=chunk.page_url,
                        score=score,
                        space_key=chunk.space_key,
                        section_heading=chunk.section_heading,
                        page_id=chunk.page_id,
                        metadata=chunk.metadata,
                    )
                )
        return sorted(scored, key=lambda chunk: chunk.score, reverse=True)[:limit]


def _space_filter(space_filter: str) -> dict[str, Any]:
    return {"must": [{"key": "space_key", "match": {"value": space_filter}}]}


def _stable_numeric_id(value: str) -> int:
    import hashlib

    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def _point_to_chunk(point: dict[str, Any]) -> RetrievedChunk:
    payload = point.get("payload") or {}
    return RetrievedChunk(
        chunk_id=payload["chunk_id"],
        text=payload["text"],
        page_title=payload["page_title"],
        page_url=payload["page_url"],
        score=float(point.get("score", 0.0)),
        space_key=payload.get("space_key"),
        section_heading=payload.get("section_heading"),
        page_id=payload.get("page_id"),
        metadata=payload.get("metadata") or {},
    )


def _create_sparse_vector(chunk: DocumentChunk) -> dict[str, Any]:
    """Create sparse vector representation using TF-IDF-like approach."""
    # Combine all text fields with different weights
    text_fields = []
    
    # Title gets 3x weight
    if chunk.page_title:
        text_fields.extend([chunk.page_title] * 3)
    
    # Section heading gets 2x weight  
    if chunk.section_heading:
        text_fields.extend([chunk.section_heading] * 2)
    
    # Content gets 1x weight
    text_fields.append(chunk.text)
    
    # Tokenize and create term frequency map
    all_text = " ".join(text_fields).lower()
    tokens = _tokenize_text(all_text)
    
    if not tokens:
        return {"indices": [], "values": []}
    
    # Calculate term frequencies
    term_freq = Counter(tokens)
    total_terms = len(tokens)
    
    # Create sparse vector with term hashes as indices
    indices = []
    values = []
    
    for term, count in term_freq.items():
        # Use hash as index (Qdrant handles large sparse dimensions)
        term_hash = _hash_term(term)
        tf_score = count / total_terms
        
        indices.append(term_hash)
        values.append(tf_score)
    
    return {
        "indices": indices,
        "values": values
    }


def _create_sparse_query(query: str) -> dict[str, Any]:
    """Create sparse vector for query with boost for exact terms."""
    tokens = _tokenize_text(query.lower())
    
    if not tokens:
        return {"indices": [], "values": []}
    
    # Count term frequencies in query
    term_freq = Counter(tokens)
    total_terms = len(tokens)
    
    indices = []
    values = []
    
    for term, count in term_freq.items():
        term_hash = _hash_term(term)
        # Boost query terms (higher values for exact matches)
        boost_score = (count / total_terms) * 2.0  # 2x boost for query terms
        
        indices.append(term_hash)
        values.append(boost_score)
    
    return {
        "indices": indices,
        "values": values
    }


def _tokenize_text(text: str) -> list[str]:
    """Tokenize text for sparse vector creation."""
    # Remove special characters and split on whitespace
    clean_text = re.sub(r'[^\w\s]', ' ', text)
    tokens = clean_text.split()
    
    # Filter out very short tokens and common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'}
    
    filtered_tokens = [
        token.lower() for token in tokens 
        if len(token) >= 2 and token.lower() not in stop_words
    ]
    
    return filtered_tokens


def _hash_term(term: str) -> int:
    """Create consistent hash for term to use as sparse vector index."""
    import hashlib
    
    # Use MD5 for speed, convert to positive integer
    hash_bytes = hashlib.md5(term.encode('utf-8')).digest()
    return int.from_bytes(hash_bytes[:4], byteorder='big') % (2**31 - 1)