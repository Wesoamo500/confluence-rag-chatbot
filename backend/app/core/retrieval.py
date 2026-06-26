from __future__ import annotations

from collections.abc import Sequence
import math
import re

from app.schemas import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def keyword_score(query: str, text: str) -> float:
    """Enhanced lexical scoring with TF-IDF-like weighting."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    text_terms = tokenize(text)
    if not text_terms:
        return 0.0

    frequencies: dict[str, int] = {}
    for term in text_terms:
        frequencies[term] = frequencies.get(term, 0) + 1

    # Enhanced scoring with position weighting and exact match bonus
    overlap = 0.0
    exact_matches = 0
    
    for term in query_terms:
        if term in frequencies:
            # TF component with logarithmic scaling
            tf_score = 1 + math.log(frequencies[term])
            overlap += tf_score
            exact_matches += 1
            
    # Bonus for exact phrase matches
    query_lower = query.lower()
    text_lower = text.lower()
    if query_lower in text_lower:
        exact_matches += len(query_terms)  # Boost for phrase match
    
    if not query_terms:
        return 0.0
        
    coverage = exact_matches / len(query_terms)  # Precision
    density = overlap / max(len(text_terms), 1)   # Density in document
    
    # Combined score with phrase match bonus
    base_score = (coverage * 0.7) + (density * 0.3)
    phrase_bonus = 0.2 if query_lower in text_lower else 0.0
    
    return base_score + phrase_bonus


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    limit: int = 20,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}

    source_weights = list(weights or [1.0] * len(ranked_lists))
    if len(source_weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists length")

    for list_index, ranked in enumerate(ranked_lists):
        source_weight = source_weights[list_index]
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + source_weight / (k + rank)
            chunks.setdefault(chunk.chunk_id, chunk)

    fused = [
        RetrievedChunk(
            chunk_id=chunk_id,
            text=chunks[chunk_id].text,
            page_title=chunks[chunk_id].page_title,
            page_url=chunks[chunk_id].page_url,
            score=score,
            space_key=chunks[chunk_id].space_key,
            section_heading=chunks[chunk_id].section_heading,
            page_id=chunks[chunk_id].page_id,
            metadata=chunks[chunk_id].metadata,
        )
        for chunk_id, score in scores.items()
    ]

    return sorted(fused, key=lambda chunk: chunk.score, reverse=True)[:limit]


def rerank_results(
    query: str, chunks: Sequence[RetrievedChunk], *, limit: int | None = None, boost_factor: float = 10.0
) -> list[RetrievedChunk]:
    """Enhanced lexical reranking with configurable boost and title/heading weighting."""
    reranked = []
    for chunk in chunks:
        # Multi-field text construction with weights
        title_text = chunk.page_title
        heading_text = chunk.section_heading or ''
        content_text = chunk.text
        
        # Calculate weighted lexical scores
        title_score = keyword_score(query, title_text) * 2.0      # Title gets 2x weight
        heading_score = keyword_score(query, heading_text) * 1.5   # Heading gets 1.5x weight  
        content_score = keyword_score(query, content_text) * 1.0   # Content baseline weight
        
        combined_lexical = title_score + heading_score + content_score
        
        # Preserve vector score and add lexical boost
        final_score = (chunk.score * 100) + (combined_lexical * boost_factor)
        
        reranked.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                page_title=chunk.page_title,
                page_url=chunk.page_url,
                score=final_score,
                space_key=chunk.space_key,
                section_heading=chunk.section_heading,
                page_id=chunk.page_id,
                metadata=chunk.metadata,
            )
        )
    sorted_chunks = sorted(reranked, key=lambda chunk: chunk.score, reverse=True)
    return sorted_chunks[:limit] if limit is not None else sorted_chunks


def apply_min_score(chunks: Sequence[RetrievedChunk], min_score: float) -> list[RetrievedChunk]:
    return [chunk for chunk in chunks if chunk.score >= min_score]
