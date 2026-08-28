"""
tools/web_search.py — DuckDuckGo Web Search Tool
===================================================

Gives the agent the ability to look up current information from the web.

Why DuckDuckGo?
  - No API key required.
  - Free for reasonable usage.
  - Returns clean JSON results via the DuckDuckGo Instant Answer API.
  - Privacy-friendly.

How it works:
  1. We POST a query to the DuckDuckGo "html" API endpoint.
  2. Parse the HTML response to extract text snippets (abstract + results).
  3. Return a clean, summarised string the LLM can reason about.

Alternative: Use httpx to hit https://api.duckduckgo.com/?q=...&format=json
  which returns structured JSON. We use this approach (much cleaner than HTML parsing).

Permission: RESTRICTED
  - Makes outbound network requests (side effect).
  - Read-only, no data is written or mutated.
  - Safe for automated use but requires network access.

Common edge cases:
  - DuckDuckGo rate-limits aggressive usage — we add a small delay between calls.
  - Empty results: DuckDuckGo's Instant Answer API returns nothing for many queries.
    In that case we fall back to a "no results" message.
  - Timeout: httpx times out after 10s to prevent the loop from hanging.
"""

import json

import httpx

from app.tools.base import tool, ToolPermission
from app.tools.registry import registry


@tool(
    name="web_search",
    description=(
        "Search the web for current information. Returns a summary of relevant results. "
        "Use this for: recent events, facts you are unsure about, documentation lookups, "
        "current prices or statistics. Do NOT use for mathematical calculations (use calculator instead)."
    ),
    permission=ToolPermission.RESTRICTED,
)
async def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo and return a text summary of results.

    Args:
        query: The search query string.
        max_results: Maximum number of results to include in the summary.

    Returns:
        A formatted string with search results, or an error message.
    """
    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if max_results < 1 or max_results > 10:
        max_results = 5

    # DuckDuckGo JSON API — no API key needed.
    # `no_html=1` strips HTML tags from the response.
    # `skip_disambig=1` skips disambiguation pages.
    url = "https://api.duckduckgo.com/"
    params = {
        "q": query,
        "format": "json",
        "no_html": "1",
        "skip_disambig": "1",
        "no_redirect": "1",
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
        except httpx.TimeoutException:
            raise RuntimeError("Web search timed out after 10 seconds.")
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"Search API returned HTTP {e.response.status_code}.")

    data = response.json()

    # Build a result summary from the DuckDuckGo response structure.
    parts: list[str] = []

    # 1. Instant answer / abstract (best quality — from Wikipedia, etc.)
    abstract = data.get("Abstract", "").strip()
    abstract_source = data.get("AbstractSource", "")
    if abstract:
        source_note = f" (Source: {abstract_source})" if abstract_source else ""
        parts.append(f"**Summary**{source_note}: {abstract}")

    # 2. Answer (short factual answer, e.g. for "capital of France")
    answer = data.get("Answer", "").strip()
    if answer:
        parts.append(f"**Direct Answer**: {answer}")

    # 3. Definition (for dictionary queries)
    definition = data.get("Definition", "").strip()
    if definition:
        def_source = data.get("DefinitionSource", "")
        source_note = f" (Source: {def_source})" if def_source else ""
        parts.append(f"**Definition**{source_note}: {definition}")

    # 4. Related topics (additional results)
    related = data.get("RelatedTopics", [])
    result_count = 0
    for item in related:
        if result_count >= max_results:
            break
        # Items can be dicts (result) or dicts with "Topics" list (category).
        if "Text" in item and item.get("Text"):
            url_link = item.get("FirstURL", "")
            parts.append(f"• {item['Text']}" + (f" [{url_link}]" if url_link else ""))
            result_count += 1
        elif "Topics" in item:
            # Expand sub-topics one level.
            for sub in item["Topics"]:
                if result_count >= max_results:
                    break
                if sub.get("Text"):
                    url_link = sub.get("FirstURL", "")
                    parts.append(f"• {sub['Text']}" + (f" [{url_link}]" if url_link else ""))
                    result_count += 1

    if not parts:
        # DuckDuckGo Instant Answers has limited coverage. Return a clear message
        # so the LLM knows to try a different approach or admit it doesn't know.
        return (
            f"No instant answer found for: '{query}'. "
            "The search engine did not return a direct result. "
            "Consider rephrasing the query or using a different source."
        )

    header = f"Web search results for: '{query}'\n{'─' * 40}\n"
    return header + "\n".join(parts)


registry.register(web_search)
