"""WebExtractTool - search the web or extract content from a specific URL."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from ..config import Config
from .base import Tool


class WebExtractInput(BaseModel):
    """Input schema for WebExtractTool."""

    query: str | None = Field(None, description="Search query. Provide this to search the web.")
    url: str | None = Field(None, description="URL to fetch and extract content from. Provide this to read a specific page.")
    max_results: int = Field(5, description="Maximum search results when using query.", ge=1, le=10)
    max_length: int = Field(8000, description="Maximum content length before offloading/summarizing when using url.", ge=2000, le=50000)


class WebExtractTool(Tool):
    """Search the web or fetch and extract content from a specific page."""

    name = "web_extract"
    description = (
        "Search the internet or extract content from a web page. "
        "Use 'query' to search for current information (news, weather, docs, etc.). "
        "Use 'url' to read full articles, documentation, or papers after finding them via search. "
        "If extracted content is very long, it will be summarized by an LLM and the original saved to a file."
    )
    Input = WebExtractInput
    can_parallel = True

    async def execute(
        self,
        *,
        query: str | None = None,
        url: str | None = None,
        max_results: int = 5,
        max_length: int = 8000,
    ) -> str:
        if not query and not url:
            return "Error: You must provide either 'query' or 'url' (or both)."

        parts: list[str] = []

        if query:
            parts.append(await self._search(query, max_results))

        if url:
            parts.append(await self._extract(url, max_length))

        return "\n\n---\n\n".join(parts)

    def _get_firecrawl_client(self) -> "Firecrawl":
        from firecrawl import Firecrawl

        config = Config()
        api_key = config.firecrawl_api_key
        if not api_key:
            raise RuntimeError(
                "Firecrawl API key is not configured. "
                "Set FIRECRAWL_API_KEY environment variable or add 'firecrawl_api_key' to config.json."
            )
        return Firecrawl(api_key=api_key)

    async def _search(self, query: str, max_results: int) -> str:
        try:
            fc = self._get_firecrawl_client()

            def _sync_search():
                return fc.search(query, limit=max_results)

            result = await asyncio.to_thread(_sync_search)

            if not result or not result.web:
                return f"No results found for '{query}'."

            structured: list[dict[str, str]] = []
            for r in result.web:
                data = r.model_dump() if hasattr(r, "model_dump") else r
                if isinstance(data, dict):
                    structured.append({
                        "title": data.get("title") or "No title",
                        "url": data.get("url") or "",
                        "description": data.get("description") or "",
                    })

            return json.dumps(
                {"query": query, "results": structured},
                ensure_ascii=False,
                indent=2,
            )
        except Exception as e:
            return f"Error performing web search: {e}"

    async def _extract(self, url: str, max_length: int) -> str:
        try:
            fc = self._get_firecrawl_client()

            def _sync_scrape():
                return fc.scrape(url, formats=["markdown"])

            doc = await asyncio.to_thread(_sync_scrape)
        except Exception as e:
            return f"Error fetching URL: {e}"

        text = doc.markdown if doc and hasattr(doc, "markdown") else None
        if not text:
            return "No readable text could be extracted from the page."

        if len(text) <= max_length:
            return f"Extracted content from {url}:\n\n{text}"

        file_path = self._offload_to_file(url, text)
        try:
            summary = await self._summarize(text)
        except Exception as e:
            summary = f"(Summarization failed: {e})"

        return (
            f"Extracted content from {url} is very long ({len(text)} chars). "
            f"It has been saved to: {file_path}\n\n"
            f"--- LLM Summary ---\n{summary}\n\n"
            f"Use file_read(path='{file_path}') if you need the full original content."
        )

    def _offload_to_file(self, url: str, content: str) -> str:
        archive_dir = Path(".agent_memory/archive")
        archive_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_name = re.sub(r"[^\w]+", "_", url)[:50].strip("_")
        filename = f"fetch_url_{ts}_{safe_name}.md"
        filepath = archive_dir / filename

        header = f"# Fetched content from {url}\n\n"
        filepath.write_text(header + content, encoding="utf-8")

        try:
            return str(filepath.relative_to(Path.cwd()))
        except ValueError:
            return str(filepath)

    async def _summarize(self, content: str) -> str:
        config = Config()
        llm = config.create_llm()
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a web content summarizer. Summarize the following webpage content concisely "
                    "in the same language as the content (usually Chinese for Chinese pages). "
                    "Preserve core facts, key data, and conclusions. Output only the summary."
                ),
            },
            {
                "role": "user",
                "content": f"Please summarize this webpage content:\n\n{content[:20000]}",
            },
        ]
        return await llm.complete(messages=messages, max_tokens=2048)
