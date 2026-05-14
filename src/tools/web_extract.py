"""WebExtractTool - search the web or extract content from a specific URL."""

from __future__ import annotations

import asyncio
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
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


class _HTMLTextExtractor(HTMLParser):
    """Extract readable text from HTML, skipping scripts/styles/headers/footers."""

    def __init__(self) -> None:
        super().__init__()
        self._text_parts: list[str] = []
        self._skip_counter = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "iframe",
            "svg",
            "canvas",
        }:
            self._skip_counter += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "iframe",
            "svg",
            "canvas",
        }:
            self._skip_counter -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_counter <= 0:
            self._text_parts.append(data)

    def get_text(self) -> str:
        raw = " ".join(self._text_parts)
        cleaned = re.sub(r"\s+", " ", raw).strip()
        return cleaned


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

    async def _search(self, query: str, max_results: int) -> str:
        try:
            from ddgs import DDGS

            with DDGS() as ddgs:
                results = ddgs.text(query, max_results=max_results)

            if not results:
                return f"No results found for '{query}'."

            structured: list[dict[str, str]] = []
            for r in results:
                structured.append({
                    "title": r.get("title", "No title"),
                    "url": r.get("href", ""),
                    "description": r.get("body", ""),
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
            html = await self._fetch_html(url)
        except urllib.error.HTTPError as e:
            return f"Error fetching URL: HTTP {e.code} {e.reason}"
        except urllib.error.URLError as e:
            return f"Error fetching URL: {e.reason}"
        except Exception as e:
            return f"Error fetching URL: {e}"

        extractor = _HTMLTextExtractor()
        try:
            extractor.feed(html)
        except Exception:
            pass
        text = extractor.get_text()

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

    async def _fetch_html(self, url: str) -> str:
        def _sync_fetch() -> str:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                    ),
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                charset = resp.headers.get_content_charset() or "utf-8"
                return resp.read().decode(charset, errors="replace")

        return await asyncio.to_thread(_sync_fetch)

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
