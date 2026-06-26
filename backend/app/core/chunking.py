from __future__ import annotations

import hashlib
import re

from app.schemas import DocumentChunk


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_SECTION_SPLIT_RE = re.compile(r"(?m)(?=^#{1,4}\s)")  # split before any heading


def estimate_token_count(text: str) -> int:
    return max(1, int(len(text.split()) * 1.33))


def _nearest_heading(text: str) -> str | None:
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return None
    return matches[-1].group(2).strip()


def _split_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)

        while len(paragraph) > chunk_size:
            chunks.append(paragraph[:chunk_size].strip())
            paragraph = paragraph[chunk_size - chunk_overlap :].strip()
        current = paragraph

    if current:
        chunks.append(current)

    if chunk_overlap and len(chunks) > 1:
        overlapped = [chunks[0]]
        for previous, chunk in zip(chunks, chunks[1:]):
            prefix = previous[-chunk_overlap:].strip()
            overlapped.append(f"{prefix}\n\n{chunk}".strip())
        return overlapped

    return chunks


def _split_by_sections(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split on markdown headings first, then apply paragraph chunking within each section.
    Preserves heading context across chunks for better retrieval."""
    sections = [s.strip() for s in _SECTION_SPLIT_RE.split(text) if s.strip()]
    if not sections:
        return _split_with_overlap(text, chunk_size, chunk_overlap)

    all_chunks: list[str] = []
    for section in sections:
        # Extract heading from section for context preservation
        heading_match = _HEADING_RE.search(section)
        section_heading = heading_match.group(0) if heading_match else ""
        
        if len(section) <= chunk_size:
            all_chunks.append(section)
        else:
            # Split large sections but preserve heading context
            section_chunks = _split_with_overlap(section, chunk_size, chunk_overlap)
            for i, chunk in enumerate(section_chunks):
                if i > 0 and section_heading and not chunk.startswith(section_heading):
                    # Add heading context to subsequent chunks if not already present
                    chunk = f"{section_heading}\n\n{chunk}"
                all_chunks.append(chunk)
    return all_chunks


def chunk_text(
    *,
    page_id: str,
    page_title: str,
    page_url: str,
    space_key: str,
    text: str,
    chunk_size: int = 1_600,
    chunk_overlap: int = 200,  # Increased for better context preservation
    min_chunk_size: int = 150,  # Slightly larger minimum
    metadata: dict | None = None,
) -> list[DocumentChunk]:
    raw_chunks = [
        chunk
        for chunk in _split_by_sections(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if len(chunk.strip()) >= min_chunk_size
    ]
    total = len(raw_chunks)

    chunks: list[DocumentChunk] = []
    for index, chunk in enumerate(raw_chunks):
        digest = hashlib.sha256(f"{page_id}:{index}:{chunk}".encode("utf-8")).hexdigest()[:24]
        chunks.append(
            DocumentChunk(
                chunk_id=f"{page_id}:{digest}",
                page_id=page_id,
                page_title=page_title,
                page_url=page_url,
                space_key=space_key,
                text=chunk,
                section_heading=_nearest_heading(chunk),
                token_count=estimate_token_count(chunk),
                chunk_index=index,
                total_chunks=total,
                metadata=metadata or {},
            )
        )

    return chunks


