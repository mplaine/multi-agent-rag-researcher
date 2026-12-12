"""The replay and the record of the Tavily web search for the eval runs."""

import json
from contextvars import ContextVar
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

WEB_FIXTURES_DIR = Path(__file__).parent / "fixtures" / "web"

# The task of the runner sets the ID of the item that runs now.
current_item: ContextVar[str] = ContextVar("current_item", default="")


def fixture_path(item_id: str) -> Path:
    return WEB_FIXTURES_DIR / f"{item_id}.json"


class ReplayClient:
    """A Tavily client that returns the recorded results of the current item."""

    def __init__(self) -> None:
        self.missing: set[str] = set()

    def search(self, **_: Any) -> dict[str, Any]:
        item_id = current_item.get()
        path = fixture_path(item_id)
        if not path.exists():
            self.missing.add(item_id)
            return {"results": []}
        # The retriever writes different queries in each run, so the replay ignores the query.
        calls = json.loads(path.read_text())["calls"]
        results = {
            result["url"]: result for call in calls for result in call["results"]
        }
        return {"results": list(results.values())}


class RecordingClient:
    """A Tavily client that calls Tavily and keeps the results of each item."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.calls: dict[str, list[dict[str, Any]]] = {}

    def search(self, **kwargs: Any) -> dict[str, Any]:
        result = self.client.search(**kwargs)
        self.calls.setdefault(current_item.get(), []).append(
            {"query": kwargs.get("query", ""), "results": result.get("results", [])}
        )
        return result

    def save(self) -> list[Path]:
        """Write one file for each item that called the web. Return the paths."""
        WEB_FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
        recorded_at = datetime.now(UTC).isoformat(timespec="seconds")
        paths = []
        for item_id, calls in self.calls.items():
            fixture = {"item_id": item_id, "recorded_at": recorded_at, "calls": calls}
            path = fixture_path(item_id)
            path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
            paths.append(path)
        return paths


def install(*, record: bool) -> ReplayClient | RecordingClient:
    """Make web_search use a replay client or a recording client, and return that client."""
    # The retriever imports web_search by name, so the runner replaces the Tavily client.
    # The package also exports a function named web_search, so get the module from import_module.
    module = import_module("rag_researcher.retrieval.web_search")
    client = RecordingClient(module.get_tavily_client()) if record else ReplayClient()
    module.get_tavily_client = lambda: client  # pyright: ignore[reportAttributeAccessIssue]
    return client
