"""Tavily execution component, intentionally separate from the retriever."""

from __future__ import annotations

import os
from threading import Lock
from typing import Any

from .config import AgentConfig


class TavilySearchTool:
    def __init__(
        self,
        api_key: str | None = None,
        config: AgentConfig | None = None,
        client: Any | None = None,
        request_timeout: float | None = None,
    ):
        self.config = config or AgentConfig()
        self._client_lock = Lock()
        self._owns_client = client is None
        self._request_timeout = request_timeout
        if client is not None:
            self.client = client
            return

        key = api_key or os.getenv("TAVILY_API_KEY")
        if not key:
            raise ValueError("Tavily requires TAVILY_API_KEY or api_key.")
        from tavily import TavilyClient

        self.client = TavilyClient(api_key=key)

    def search(self, query: str) -> list[dict[str, Any]]:
        # TavilyClient owns a mutable requests.Session; protect only web calls,
        # not retrieval or LLM calls from independent graph invocations.
        with self._client_lock:
            response = self.client.search(
                query=query,
                search_depth=self.config.web_search_depth,
                max_results=self.config.web_max_results,
                include_domains=list(self.config.preferred_web_domains),
                include_domains_mode="prefer",
                include_answer=False,
                include_raw_content=False,
                **({"timeout": self._request_timeout} if self._request_timeout is not None else {}),
            )
        if isinstance(response, dict):
            results = response.get("results", [])
        else:
            results = response
        return [dict(item) for item in (results or []) if isinstance(item, dict)]

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if self._owns_client and callable(close):
            close()
