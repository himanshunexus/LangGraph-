"""Optional Tavily research and evidence deduplication."""

import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from langchain_core.tools import ToolException
from langchain_tavily import TavilySearch

from schemas import EvidenceItem, State
from settings import load_environment


def _canonical_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", "")
    )


def make_tavily_search() -> TavilySearch:
    load_environment()
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError(
            "Research was requested, but TAVILY_API_KEY is missing from "
            "the workspace or chapter .env file."
        )
    return TavilySearch(max_results=5, handle_tool_error=False)


def research_node(state: State, search_tool: Any | None = None) -> dict:
    """Search selected queries and keep one evidence item per canonical URL."""
    decision = state["decision"]
    queries = decision.queries or [state["topic"]]
    tool = search_tool or make_tavily_search()
    seen: set[str] = set()
    items: list[EvidenceItem] = []
    warnings: list[str] = []

    for query in queries:
        try:
            response = tool.invoke({"query": query})
        except ToolException as error:
            if "No search results found" not in str(error):
                raise
            warnings.append(f"Tavily returned no results for query: {query}")
            continue
        if not isinstance(response, dict):
            raise TypeError(
                f"Expected Tavily search results as a dictionary, got "
                f"{type(response).__name__}."
            )
        results = response.get("results", [])
        for result in results or []:
            url = str(result.get("url", "")).strip()
            if not url:
                continue
            canonical = _canonical_url(url)
            if canonical in seen:
                continue
            seen.add(canonical)
            items.append(
                EvidenceItem(
                    title=str(result.get("title") or url),
                    url=url,
                    content=str(result.get("content") or result.get("snippet") or ""),
                    score=result.get("score"),
                )
            )

    if not items:
        warnings.append("No usable search results; drafting without web evidence.")
    return {
        "evidence": items,
        "research_warnings": warnings,
        "events": [f"Research complete: {len(items)} unique sources."],
    }
