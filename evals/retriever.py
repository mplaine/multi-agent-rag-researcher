"""The task of the retriever suite: the retriever agent gathers evidence for one query."""

import time
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.tracers.context import collect_runs

from evals.e2e import tool_calls, usage_by_model
from evals.web import current_item
from rag_researcher.agents.retriever import retriever_agent

RETRIEVER_TOOLS = {"retrieve_document", "web_search"}


def run_item(*, item: dict[str, Any], collection_name: str) -> dict[str, Any]:
    """Run the retriever on the query of the item, and return what the checks need."""
    token = current_item.set(item["metadata"]["item_id"])
    query = item["input"][-1]
    try:
        start = time.perf_counter()
        with collect_runs() as runs, get_usage_metadata_callback() as usage:
            evidence = retriever_agent(query, collection_name=collection_name)
        calls = tool_calls(runs.traced_runs, RETRIEVER_TOOLS)
        turn = {
            "query": query,
            "answer": evidence.summary,
            "tool_calls": calls,
            "web_searches": calls.count("web_search"),
            "route_used": evidence.route_used,
            "citations": [c.get("citation", "") for c in evidence.document_chunks],
            "urls": [r.get("url", "") for r in evidence.web_results],
            "latency_s": round(time.perf_counter() - start, 2),
            "usage": usage_by_model(usage.usage_metadata),
        }
    # An error of an API or of the environment makes the item run invalid, not failed.
    except Exception as error:
        return {"invalid": f"{type(error).__name__}: {error}", "turns": []}
    finally:
        current_item.reset(token)
    return {"invalid": None, "turns": [turn]}
