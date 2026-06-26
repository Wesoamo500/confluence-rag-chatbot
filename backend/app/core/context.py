from __future__ import annotations

from app.schemas import RetrievedChunk


def assemble_context(
    chunks: list[RetrievedChunk],
    *,
    max_chars: int = 12_000,
) -> tuple[str, list[dict[str, object]]]:
    context_parts: list[str] = []
    citations_by_url: dict[str, dict[str, object]] = {}
    used_chars = 0

    for display_index, chunk in enumerate(chunks, start=1):
        heading = f" > {chunk.section_heading}" if chunk.section_heading else ""
        metadata_lines = _metadata_lines(chunk.metadata or {})
        metadata_block = "\n" + "\n".join(metadata_lines) if metadata_lines else ""
        header = f"[{display_index}] {chunk.page_title}{heading}\nURL: {chunk.page_url}{metadata_block}"
        block = f"{header}\n{chunk.text.strip()}"
        if used_chars + len(block) > max_chars:
            break

        context_parts.append(block)
        used_chars += len(block)

        citation = citations_by_url.setdefault(
            chunk.page_url,
            {
                "title": chunk.page_title,
                "url": chunk.page_url,
                "section_heading": chunk.section_heading,
                "chunk_ids": [],
                "created_by": (chunk.metadata or {}).get("created_by"),
                "last_modified_by": (chunk.metadata or {}).get("last_modified_by"),
                "last_modified": (chunk.metadata or {}).get("last_modified"),
                "labels": (chunk.metadata or {}).get("labels") or [],
            },
        )
        citation["chunk_ids"].append(chunk.chunk_id)  # type: ignore[index, union-attr]

    return "\n\n---\n\n".join(context_parts), list(citations_by_url.values())


def _metadata_lines(metadata: dict[str, object]) -> list[str]:
    lines: list[str] = []
    if metadata.get("created_by"):
        lines.append(f"Created by: {metadata['created_by']}")
    if metadata.get("last_modified_by"):
        lines.append(f"Last modified by: {metadata['last_modified_by']}")
    if metadata.get("last_modified"):
        lines.append(f"Last modified: {metadata['last_modified']}")
    if metadata.get("parent_title"):
        lines.append(f"Parent page: {metadata['parent_title']}")
    labels = metadata.get("labels")
    if isinstance(labels, list) and labels:
        lines.append(f"Labels: {', '.join(str(label) for label in labels)}")
    return lines
