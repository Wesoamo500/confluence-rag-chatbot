from __future__ import annotations

import hashlib
import re
from datetime import datetime
from html import unescape
from typing import Any

from app.config import Settings
from app.schemas import ConfluencePage


def html_to_clean_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError("beautifulsoup4 is required for Confluence HTML extraction.") from exc

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(["script", "style", "nav", "footer"]):
        tag.decompose()

    for macro in soup.find_all("ac:structured-macro"):
        macro_name = macro.get("ac:name", "")
        if macro_name == "code":
            body = macro.find("ac:plain-text-body")
            if body:
                macro.replace_with(f"\n[CODE BLOCK]\n{body.get_text()}\n[/CODE BLOCK]\n")
        elif macro_name in {"note", "warning", "tip", "info"}:
            body = macro.find("ac:rich-text-body")
            if body:
                macro.replace_with(f"\n[{macro_name.upper()}]: {body.get_text(' ', strip=True)}\n")
        else:
            macro.decompose()

    for level in range(1, 7):
        for heading in soup.find_all(f"h{level}"):
            heading.replace_with(f"\n{'#' * level} {heading.get_text(' ', strip=True)}\n")

    for table in soup.find_all("table"):
        rows = []
        for row in table.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(rows) + "\n")

    text = unescape(soup.get_text(separator="\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def build_creator_cql(creator_account_id: str | None, space_keys: list[str] | None) -> str:
    creator = f'creator = "{_escape_cql_string(creator_account_id)}"' if creator_account_id else "creator = currentUser()"
    parts = ["type = page", creator]
    if space_keys:
        quoted_spaces = ", ".join(f'"{_escape_cql_string(space_key)}"' for space_key in space_keys)
        parts.append(f"space in ({quoted_spaces})")
    return " and ".join(parts)


class ConfluenceClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.confluence_url:
            raise ValueError("CONFLUENCE_URL is required.")
        if not settings.confluence_username or not settings.confluence_api_token:
            raise ValueError("CONFLUENCE_USERNAME and CONFLUENCE_API_TOKEN are required.")

        try:
            from atlassian import Confluence
        except ImportError as exc:
            raise RuntimeError("atlassian-python-api is required for Confluence ingestion.") from exc

        self._base_url = settings.confluence_url.rstrip("/")
        self._client = Confluence(
            url=self._base_url,
            username=settings.confluence_username,
            password=settings.confluence_api_token,
            cloud=True,
        )

    def fetch_space_pages(self, space_key: str) -> list[ConfluencePage]:
        pages: list[ConfluencePage] = []
        start = 0
        limit = 50

        while True:
            results = self._client.get_all_pages_from_space(
                space=space_key,
                start=start,
                limit=limit,
                expand="body.storage,version,history,ancestors,metadata.labels,space",
            )
            if not results:
                break

            pages.extend(_page_to_confluence_page(page, self._base_url, fallback_space_key=space_key) for page in results)
            start += limit

        return pages

    def fetch_pages_by_creator(
        self,
        *,
        creator_account_id: str | None = None,
        space_keys: list[str] | None = None,
        include_archived_spaces: bool = False,
    ) -> list[ConfluencePage]:
        pages: list[ConfluencePage] = []
        start = 0
        limit = 50
        cql = build_creator_cql(creator_account_id=creator_account_id, space_keys=space_keys)

        while True:
            response = self._client.cql(
                cql=cql,
                start=start,
                limit=limit,
                expand="content.body.storage,content.version,content.history,content.ancestors,content.metadata.labels,content.space",
                include_archived_spaces=include_archived_spaces,
                excerpt="none",
            )
            results = response.get("results", [])
            if not results:
                break

            for result in results:
                content = result.get("content") or result
                pages.append(_page_to_confluence_page(content, self._base_url, fallback_space_key=None))

            if len(results) < limit:
                break
            start += limit

        return pages


def _page_to_confluence_page(page: dict[str, Any], base_url: str, fallback_space_key: str | None) -> ConfluencePage:
    raw_html = page.get("body", {}).get("storage", {}).get("value", "")
    body_text = html_to_clean_text(raw_html)
    webui = page.get("_links", {}).get("webui", "")
    labels = page.get("metadata", {}).get("labels", {}).get("results", [])
    ancestors = page.get("ancestors") or []
    version = page.get("version") or {}
    history = page.get("history") or {}
    space_key = (page.get("space") or {}).get("key") or fallback_space_key or "UNKNOWN"

    return ConfluencePage(
        page_id=str(page["id"]),
        title=page["title"],
        space_key=space_key,
        url=f"{base_url}/wiki{webui}" if webui else base_url,
        body_html=raw_html,
        body_text=body_text,
        last_modified=_parse_datetime(version.get("when")),
        author=(version.get("by") or {}).get("displayName"),
        created_by=(history.get("createdBy") or {}).get("displayName"),
        parent_title=ancestors[-1]["title"] if ancestors else None,
        labels=[label["name"] for label in labels if "name" in label],
        content_hash=hashlib.sha256(body_text.encode("utf-8")).hexdigest(),
    )


def _escape_cql_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
