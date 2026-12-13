from importlib import import_module

import pytest

from rag_researcher.retrieval.web_search import (
    CUT_NOTE,
    MAX_RAW_CONTENT_CHARS,
    web_search,
)

# The package also exports a function named web_search, so get the module from import_module.
web_search_module = import_module("rag_researcher.retrieval.web_search")


@pytest.fixture
def tavily_results(monkeypatch):
    """Make web_search use a fake Tavily client. The test adds the results to the list."""
    results: list[dict] = []

    class FakeTavily:
        def search(self, **_):
            return {"results": results}

    monkeypatch.setattr(web_search_module, "get_tavily_client", FakeTavily)
    return results


def test_web_search_cuts_long_page_text_and_keeps_the_citation(tavily_results):
    long_page = {
        "url": "https://example.com/long",
        "title": "Long page",
        "content": "The snippet that matches the query.",
        "raw_content": "x" * MAX_RAW_CONTENT_CHARS + "y" * 200_000,
    }
    tavily_results.append(long_page)

    [result] = web_search("query")["results"]

    assert result == long_page | {"raw_content": "x" * MAX_RAW_CONTENT_CHARS + CUT_NOTE}


def test_web_search_keeps_short_or_missing_page_text(tavily_results):
    short_page = {
        "url": "https://example.com/a",
        "raw_content": "x" * MAX_RAW_CONTENT_CHARS,
    }
    no_page = {"url": "https://example.com/b", "raw_content": None}
    tavily_results.extend([short_page, no_page])

    assert web_search("query")["results"] == [short_page, no_page]
