from __future__ import annotations

from app.config import Settings
from app.core.context import assemble_context
import logging
from app.core.retrieval import apply_min_score, reciprocal_rank_fusion, rerank_results
from app.schemas import RetrievedChunk
from app.services.ai_client import AIClient
from app.services.vector_store import QdrantVectorStore


NO_ANSWER = (
    "I couldn't find enough relevant Confluence documentation to answer this question. "
    "Try rephrasing the question or checking Confluence directly."
)


logger = logging.getLogger(__name__)


class RagPipeline:
    def __init__(self, settings: Settings, ai_client: AIClient, vector_store: QdrantVectorStore) -> None:
        self._settings = settings
        self._ai_client = ai_client
        self._vector_store = vector_store

    async def retrieve(self, query: str, space_filter: str | None = None) -> list[RetrievedChunk]:
        """Enhanced retrieval using Qdrant native hybrid search when available."""
        query_vector = await self._ai_client.embed_query(query)
        
        # Try native hybrid search first (most efficient)
        if hasattr(self._vector_store, 'hybrid_search') and getattr(self._vector_store, '_sparse_enabled', False):
            try:
                logger.info("Using native Qdrant hybrid search")
                fused = await self._vector_store.hybrid_search(
                    query=query,
                    query_vector=query_vector,
                    limit=self._settings.retrieval_top_k,
                    space_filter=space_filter,
                )
            except Exception as exc:
                logger.warning(f"Native hybrid search failed: {exc}, falling back to separate searches")
                fused = await self._fallback_hybrid_search(query, query_vector, space_filter)
        else:
            # Fallback to separate searches with RRF
            logger.info("Using separate dense + sparse searches with RRF")
            fused = await self._fallback_hybrid_search(query, query_vector, space_filter)
        
        # Apply reranking
        reranked = await self._rerank(query, fused)
        
        # Filter by relevance score
        return apply_min_score(reranked, self._settings.min_relevance_score)
    
    async def _fallback_hybrid_search(self, query: str, query_vector: list[float], space_filter: str | None) -> list[RetrievedChunk]:
        """Fallback hybrid search using separate dense and sparse searches."""
        dense_results = await self._vector_store.dense_search(
            query_vector,
            limit=self._settings.retrieval_top_k,
            space_filter=space_filter,
        )
        sparse_results = await self._vector_store.keyword_search(
            query,
            limit=self._settings.retrieval_top_k,
            space_filter=space_filter,
        )
        return reciprocal_rank_fusion([dense_results, sparse_results], limit=self._settings.retrieval_top_k)

    async def _rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Enhanced reranking with fallback strategy and error resilience."""
        if not chunks:
            return []
            
        # Try AI reranking first if enabled
        if getattr(self._settings, "ai_rerank_enabled", False):
            try:
                ai_reranked = await self._ai_rerank(query, chunks)
                logger.info(f"AI reranking successful for {len(chunks)} chunks")
                return ai_reranked
            except Exception as exc:
                logger.warning(
                    "AI reranking failed, falling back to lexical reranking", 
                    extra={
                        "exception_type": exc.__class__.__name__,
                        "error_message": str(exc),
                        "chunk_count": len(chunks)
                    }
                )
        
        # Fallback to enhanced lexical reranking
        logger.debug(f"Using lexical reranking for {len(chunks)} chunks")
        return rerank_results(query, chunks, limit=self._settings.generation_top_k, boost_factor=15.0)

    async def _ai_rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Enhanced AI reranking with better document composition and score normalization."""
        candidate_limit = min(
            getattr(self._settings, "ai_rerank_top_k", self._settings.retrieval_top_k), 
            len(chunks)
        )
        candidates = chunks[:candidate_limit]
        
        # Enhanced document composition for better reranking
        documents = []
        for chunk in candidates:
            # Construct context-rich document text
            doc_parts = []
            
            # Add page title with emphasis
            if chunk.page_title:
                doc_parts.append(f"Title: {chunk.page_title}")
                
            # Add section heading if available
            if chunk.section_heading:
                doc_parts.append(f"Section: {chunk.section_heading}")
                
            # Add main content
            doc_parts.append(f"Content: {chunk.text}")
            
            documents.append({
                "id": chunk.chunk_id,
                "text": "\n".join(doc_parts),
            })
        
        # Get rerank scores from AI model
        scores = await self._ai_client.rerank(query, documents)
        
        # Process and normalize scores
        by_id = {chunk.chunk_id: chunk for chunk in candidates}
        scored_ids = {chunk_id for chunk_id, _ in scores}
        
        # Sort by rerank score (descending)
        sorted_scores = sorted(scores, key=lambda item: item[1], reverse=True)
        
        # Build final reranked list with normalized scores
        reranked: list[RetrievedChunk] = []
        max_score = sorted_scores[0][1] if sorted_scores else 1.0
        
        for rank, (chunk_id, score) in enumerate(sorted_scores):
            if chunk_id in by_id:
                # Normalize score to 0-1 range and add rank boost
                normalized_score = (score / max_score) * 100 + (50 - rank)  # Rank boost
                reranked.append(self._with_score(by_id[chunk_id], normalized_score))
        
        # Add unscored chunks at the end with lower scores
        for chunk in candidates:
            if chunk.chunk_id not in scored_ids:
                reranked.append(self._with_score(chunk, chunk.score * 0.5))  # Lower priority
                
        # Add remaining chunks beyond candidate limit
        reranked.extend(chunks[candidate_limit:])
        
        return reranked[: self._settings.generation_top_k]

    def _with_score(self, chunk: RetrievedChunk, score: float) -> RetrievedChunk:
        return RetrievedChunk(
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

    def citations_for(self, chunks: list[RetrievedChunk]) -> list[dict[str, object]]:
        _, citations = assemble_context(chunks)
        return citations

    async def stream_answer(self, query: str, chunks: list[RetrievedChunk]):
        if not chunks:
            yield NO_ANSWER
            return
        context, _ = assemble_context(chunks)
        if not context:
            yield NO_ANSWER
            return
        async for token in self._ai_client.stream_answer(query, context):
            yield token

    async def answer(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, list[dict[str, object]]]:
        if not chunks:
            return NO_ANSWER, []

        context, citations = assemble_context(chunks)
        if not context:
            return NO_ANSWER, []

        answer = await self._ai_client.generate_answer(query, context)
        return answer, citations


