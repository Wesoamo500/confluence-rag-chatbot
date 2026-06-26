"""Advanced reranking service with multiple strategies and fallback mechanisms."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Protocol

from app.schemas import RetrievedChunk
from app.services.ai_client import AIClient

logger = logging.getLogger(__name__)


class RerankerStrategy(ABC):
    """Abstract base class for reranking strategies."""
    
    @abstractmethod
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], limit: int | None = None
    ) -> list[RetrievedChunk]:
        """Rerank chunks based on query relevance."""
        pass


class CrossEncoderReranker(RerankerStrategy):
    """Cross-encoder based reranking using AI models."""
    
    def __init__(self, ai_client: AIClient, top_k: int = 20):
        self.ai_client = ai_client
        self.top_k = top_k
    
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], limit: int | None = None
    ) -> list[RetrievedChunk]:
        """Rerank using cross-encoder model."""
        if not chunks:
            return []
            
        # Limit candidates for efficiency
        candidates = chunks[:min(self.top_k, len(chunks))]
        
        # Prepare documents with enhanced context
        documents = []
        for chunk in candidates:
            context_parts = []
            if chunk.page_title:
                context_parts.append(f"Title: {chunk.page_title}")
            if chunk.section_heading:
                context_parts.append(f"Section: {chunk.section_heading}")
            context_parts.append(f"Content: {chunk.text}")
            
            documents.append({
                "id": chunk.chunk_id,
                "text": "\n".join(context_parts)
            })
        
        try:
            # Get rerank scores
            scores = await self.ai_client.rerank(query, documents)
            
            # Create score mapping
            score_map = {chunk_id: score for chunk_id, score in scores}
            
            # Apply scores and sort
            reranked = []
            for chunk in candidates:
                if chunk.chunk_id in score_map:
                    new_score = score_map[chunk.chunk_id]
                    reranked.append(self._with_score(chunk, new_score))
                else:
                    # Fallback score for unmatched chunks
                    reranked.append(self._with_score(chunk, chunk.score * 0.5))
            
            # Sort by new scores
            reranked.sort(key=lambda x: x.score, reverse=True)
            
            # Add remaining chunks if any
            remaining = chunks[len(candidates):]
            reranked.extend(remaining)
            
            return reranked[:limit] if limit else reranked
            
        except Exception as exc:
            logger.error(f"Cross-encoder reranking failed: {exc}")
            raise
    
    def _with_score(self, chunk: RetrievedChunk, score: float) -> RetrievedChunk:
        """Create new chunk with updated score."""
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


class HybridReranker(RerankerStrategy):
    """Hybrid reranking combining multiple strategies."""
    
    def __init__(
        self,
        primary: RerankerStrategy,
        fallback: RerankerStrategy,
        primary_weight: float = 0.7,
        fallback_weight: float = 0.3
    ):
        self.primary = primary
        self.fallback = fallback
        self.primary_weight = primary_weight
        self.fallback_weight = fallback_weight
    
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], limit: int | None = None
    ) -> list[RetrievedChunk]:
        """Combine primary and fallback reranking strategies."""
        if not chunks:
            return []
        
        try:
            # Try primary strategy first
            primary_result = await self.primary.rerank(query, chunks, limit)
            logger.debug(f"Primary reranking successful: {len(primary_result)} chunks")
            return primary_result
            
        except Exception as exc:
            logger.warning(f"Primary reranking failed: {exc}, using fallback")
            
            try:
                # Fallback to secondary strategy
                fallback_result = await self.fallback.rerank(query, chunks, limit)
                logger.debug(f"Fallback reranking successful: {len(fallback_result)} chunks")
                return fallback_result
                
            except Exception as fallback_exc:
                logger.error(f"Both reranking strategies failed: {fallback_exc}")
                # Return original chunks as last resort
                return chunks[:limit] if limit else chunks


class RerankerFactory:
    """Factory for creating reranker instances."""
    
    @staticmethod
    def create_reranker(
        strategy: str,
        ai_client: AIClient | None = None,
        **kwargs: Any
    ) -> RerankerStrategy:
        """Create reranker based on strategy name."""
        from app.core.retrieval import rerank_results
        
        if strategy == "cross_encoder" and ai_client:
            return CrossEncoderReranker(ai_client, **kwargs)
        elif strategy == "hybrid" and ai_client:
            # Create hybrid with cross-encoder primary and lexical fallback
            cross_encoder = CrossEncoderReranker(ai_client, **kwargs)
            lexical = LexicalReranker(**kwargs)
            return HybridReranker(cross_encoder, lexical)
        else:
            return LexicalReranker(**kwargs)


class LexicalReranker(RerankerStrategy):
    """Lexical/keyword-based reranking."""
    
    def __init__(self, boost_factor: float = 15.0):
        self.boost_factor = boost_factor
    
    async def rerank(
        self, query: str, chunks: list[RetrievedChunk], limit: int | None = None
    ) -> list[RetrievedChunk]:
        """Rerank using lexical scoring."""
        from app.core.retrieval import rerank_results
        return rerank_results(query, chunks, limit=limit, boost_factor=self.boost_factor)