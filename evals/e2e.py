"""The task of the e2e suite: all agents answer the user turns of one item."""

import time
from collections.abc import Iterable
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.tracers.context import collect_runs
from langchain_core.tracers.schemas import Run

from evals.web import current_item
from rag_researcher.agents import orchestrator_agent

ORCHESTRATOR_TOOLS = {
    "reuse_cached_evidence",
    "call_retriever_agent",
    "call_writer_agent",
    "call_verifier_agent",
}


def tool_calls(runs: Iterable[Run], names: set[str]) -> list[str]:
    """Return the names of the tool calls in names, in the order of their start."""
    found: list[Run] = []
    stack = list(runs)
    while stack:
        run = stack.pop()
        if run.run_type == "tool" and run.name in names:
            found.append(run)
        stack.extend(run.child_runs)
    return [run.name for run in sorted(found, key=lambda run: run.start_time)]


def usage_by_model(usage_metadata: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Return the input, the cached input and the output token counts of each model."""
    return {
        model: {
            "input": counts["input_tokens"],
            "cached": counts.get("input_token_details", {}).get("cache_read", 0),
            "output": counts["output_tokens"],
        }
        for model, counts in usage_metadata.items()
    }


def run_item(*, item: dict[str, Any], collection_name: str) -> dict[str, Any]:
    """Run the turns of the item in one new session, and return what the checks need."""
    token = current_item.set(item["metadata"]["item_id"])
    session_id = f"eval-{uuid4()}"
    turns: list[dict[str, Any]] = []
    try:
        for query in item["input"]:
            start = time.perf_counter()
            # The collectors record the tool calls and the token counts of this turn.
            with collect_runs() as runs, get_usage_metadata_callback() as usage:
                state = orchestrator_agent(
                    query,
                    collection_name=collection_name,
                    session_id=session_id,
                    verbose=False,
                )
            evidence = state.evidence
            turns.append(
                {
                    "query": query,
                    "answer": state.final_answer,
                    # The grounded judge reads the evidence text that the writer and the verifier read.
                    "evidence": evidence.formatted() if evidence else "",
                    "verification": state.verification,
                    "tool_calls": tool_calls(runs.traced_runs, ORCHESTRATOR_TOOLS),
                    "web_searches": len(tool_calls(runs.traced_runs, {"web_search"})),
                    "route_used": evidence.route_used if evidence else None,
                    "citations": [
                        chunk.get("citation", "")
                        for chunk in (evidence.document_chunks if evidence else [])
                    ],
                    "urls": [
                        result.get("url", "")
                        for result in (evidence.web_results if evidence else [])
                    ],
                    "latency_s": round(time.perf_counter() - start, 2),
                    "usage": usage_by_model(usage.usage_metadata),
                }
            )
    # An error of an API or of the environment makes the item run invalid, not failed.
    except Exception as error:
        return {"invalid": f"{type(error).__name__}: {error}", "turns": turns}
    finally:
        current_item.reset(token)
    return {"invalid": None, "turns": turns}
