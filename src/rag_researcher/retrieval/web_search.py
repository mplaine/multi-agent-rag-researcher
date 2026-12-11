from functools import lru_cache
from typing import Any

from langfuse import get_client, observe
from tavily import TavilyClient


# Create the Tavily client on first use. TavilyClient reads TAVILY_API_KEY from the environment.
@lru_cache(maxsize=1)
def get_tavily_client() -> TavilyClient:
    return TavilyClient()


# Search the web for supporting context.
@observe(name="search-web", as_type="retriever", capture_input=False)
def web_search(query: str, num_results: int = 5) -> dict[str, Any]:
    get_client().update_current_span(input=query)
    try:
        result = get_tavily_client().search(
            query=query,
            search_depth="basic",
            max_results=num_results,
            include_answer=False,
            include_raw_content=True,
            include_images=False,
        )
        return {"query": query, "results": result.get("results", [])}
    except Exception:
        return {"query": query, "results": []}
