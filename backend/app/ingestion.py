from __future__ import annotations

from app.config import Settings
from app.core.chunking import chunk_text
from app.schemas import ConfluencePage
from app.services.ai_client import AIClient
from app.services.confluence import ConfluenceClient
from app.services.storage import Storage
from app.services.vector_store import QdrantVectorStore


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        confluence: ConfluenceClient,
        ai_client: AIClient,
        vector_store: QdrantVectorStore,
        storage: Storage,
    ) -> None:
        self._settings = settings
        self._confluence = confluence
        self._ai_client = ai_client
        self._vector_store = vector_store
        self._storage = storage

    async def ingest_space(self, space_key: str) -> dict[str, int]:
        pages = self._confluence.fetch_space_pages(space_key)
        return await self._ingest_pages(pages, sync_scope=f"space:{space_key}")

    async def reindex_space(self, space_key: str) -> dict[str, int]:
        pages = self._confluence.fetch_space_pages(space_key)
        return await self._ingest_pages(pages, sync_scope=f"space:{space_key}", force=True)

    async def ingest_creator(
        self,
        *,
        creator_account_id: str | None = None,
        space_keys: list[str] | None = None,
        include_archived_spaces: bool = False,
    ) -> dict[str, int]:
        pages = self._confluence.fetch_pages_by_creator(
            creator_account_id=creator_account_id,
            space_keys=space_keys,
            include_archived_spaces=include_archived_spaces,
        )
        creator = creator_account_id or "currentUser"
        spaces = ",".join(space_keys or ["*"])
        return await self._ingest_pages(pages, sync_scope=f"creator:{creator}:spaces:{spaces}")

    async def reindex_creator(
        self,
        *,
        creator_account_id: str | None = None,
        space_keys: list[str] | None = None,
        include_archived_spaces: bool = False,
    ) -> dict[str, int]:
        pages = self._confluence.fetch_pages_by_creator(
            creator_account_id=creator_account_id,
            space_keys=space_keys,
            include_archived_spaces=include_archived_spaces,
        )
        creator = creator_account_id or "currentUser"
        spaces = ",".join(space_keys or ["*"])
        return await self._ingest_pages(pages, sync_scope=f"creator:{creator}:spaces:{spaces}", force=True)

    async def _ingest_pages(self, pages: list[ConfluencePage], *, sync_scope: str, force: bool = False) -> dict[str, int]:
        total_chunks = 0
        skipped = 0
        seen_page_ids = {page.page_id for page in pages}
        active_page_ids = set(self._storage.list_active_page_ids(sync_scope))
        deleted_page_ids = sorted(active_page_ids - seen_page_ids)

        if deleted_page_ids:
            await self._vector_store.delete_pages(deleted_page_ids)
            self._storage.mark_pages_deleted(page_ids=deleted_page_ids, sync_scope=sync_scope)

        for page in pages:
            existing = self._storage.get_page_record(page.page_id, sync_scope)
            if not force and self._can_skip_page(existing, page):
                skipped += 1
                continue

            await self._vector_store.delete_pages([page.page_id])
            chunks = chunk_text(
                page_id=page.page_id,
                page_title=page.title,
                page_url=page.url,
                space_key=page.space_key,
                text=page.body_text,
                metadata=self._page_metadata(page),
            )
            if chunks:
                embed_inputs = [
                    f"{chunk.page_title}\n{chunk.section_heading or ''}\n{chunk.text}".strip()
                    for chunk in chunks
                ]
                embeddings = await self._ai_client.embed_texts(embed_inputs, input_type="passage")
                await self._vector_store.ensure_collection(vector_size=len(embeddings[0]))
                await self._vector_store.upsert_chunks(chunks, embeddings)
                total_chunks += len(chunks)
                vector_size = len(embeddings[0])

            self._storage.record_page_synced(
                page=page,
                sync_scope=sync_scope,
                chunk_count=len(chunks),
                embedding_model=self._embedding_model(),
                chunking_version=self._chunking_version(),
                vector_size=vector_size if chunks else None,
            )

        return {"pages": len(pages), "chunks": total_chunks, "skipped": skipped, "deleted": len(deleted_page_ids)}

    def _can_skip_page(self, existing: dict[str, object] | None, page: ConfluencePage) -> bool:
        return bool(
            existing
            and existing.get("sync_status") == "active"
            and existing.get("content_hash") == page.content_hash
            and existing.get("embedding_model") == self._embedding_model()
            and existing.get("chunking_version") == self._chunking_version()
        )

    def _page_metadata(self, page: ConfluencePage) -> dict[str, object]:
        metadata: dict[str, object] = {}
        if page.created_by:
            metadata["created_by"] = page.created_by
        if page.author:
            metadata["last_modified_by"] = page.author
        if page.last_modified:
            metadata["last_modified"] = page.last_modified.isoformat()
        if page.parent_title:
            metadata["parent_title"] = page.parent_title
        if page.labels:
            metadata["labels"] = page.labels
        return metadata

    def _embedding_model(self) -> str:
        return str(getattr(self._settings, "ai_embed_model", "unknown"))

    def _chunking_version(self) -> str:
        return str(getattr(self._settings, "chunking_version", "chunking:v1"))


