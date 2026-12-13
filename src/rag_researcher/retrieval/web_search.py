from functools import lru_cache
from typing import Any

from langfuse import get_client, observe
from tavily import TavilyClient

# Tavily returns the full text of each page, and one page can hold more than 200,000 characters.
# The Retriever, the Writer and the Verifier read this text, so a long page costs many input tokens.
# The cap keeps all of a typical page. The Tavily "content" snippet keeps the text that matches the query.
# ponytail: the cap keeps only the start of a long page. If the start often misses the facts, select chunks by relevance.
MAX_RAW_CONTENT_CHARS = 8_000
CUT_NOTE = "\n[web_search removed the rest of the page text.]"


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
        results = [
            {
                **item,
                "raw_content": item["raw_content"][:MAX_RAW_CONTENT_CHARS] + CUT_NOTE,
            }
            if len(item.get("raw_content") or "") > MAX_RAW_CONTENT_CHARS
            else item
            for item in result.get("results", [])
        ]
        return {"query": query, "results": results}
    except Exception:
        return {"query": query, "results": []}
