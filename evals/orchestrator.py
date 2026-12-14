"""The task of the orchestrator suite: the real orchestrator model routes each turn to fake workers.

The fake workers make no model calls and no searches, so the suite tests the routing at a low cost.
"""

from typing import Any
from unittest.mock import patch

from evals import e2e
from rag_researcher.agents import orchestrator
from rag_researcher.evidence import ResearchEvidencePack

# Each fact is a text and its citation. The evidence must answer the query, as real evidence does.
# Otherwise the orchestrator calls the retriever again, and the suite tests the fake, not the routing.
CONTEXT = (
    "The Gemma 3 1B model has a context window of 32K tokens. "
    "The 4B, 12B and 27B models have a context window of 128K tokens",
    "[Gemma 3 Technical Report.pdf p.2]",
)
TRAINING = (
    "Gemma 3 27B was trained on 14 trillion tokens",
    "[Gemma 3 Technical Report.pdf p.3]",
)
ORIGIN = (
    "The Gemma Team at Google DeepMind developed Gemma 3. "
    "The Gemma 3 models range from 1 to 27 billion parameters",
    "[Gemma 3 Technical Report.pdf p.1]",
)
SPARSE_ATTENTION = (
    "The only architectural change of DeepSeek-V3.2 is DeepSeek Sparse Attention (DSA). "
    "The DSA prototype has a lightning indexer and a fine-grained token selection mechanism",
    "[DeepSeek-V3.2.pdf p.3]",
)
# The first fact with a keyword in the query is the evidence. CONTEXT is the default.
FACTS_BY_KEYWORD = (
    ("train", TRAINING),
    ("deepseek", SPARSE_ATTENTION),
    ("developed", ORIGIN),
    ("parameters", ORIGIN),
)


def fact_for(query: str) -> tuple[str, str]:
    # ponytail: a keyword selects the fact. Add a fact when a new item asks about a new topic.
    lowered = query.lower()
    return next((fact for word, fact in FACTS_BY_KEYWORD if word in lowered), CONTEXT)


def report_for(query: str) -> str:
    text, citation = fact_for(query)
    return f"{text} {citation}."


def fake_retriever(query: str, **_: Any) -> ResearchEvidencePack:
    text, citation = fact_for(query)
    return ResearchEvidencePack(
        query=query,
        route_used="documents",
        summary=report_for(query),
        document_evidence={"chunks": [{"citation": citation, "content": text}]},
    )


def run_item(*, item: dict[str, Any], collection_name: str) -> dict[str, Any]:
    """Run the turns of the item with fake workers, and return what the checks need."""
    # The patch replaces the workers only during this item run, so the other suites keep the real workers.
    with patch.multiple(
        orchestrator,
        retriever_agent=fake_retriever,
        writer_agent=lambda user_query, **_: report_for(user_query),
        verifier_agent=lambda written_draft, **_: written_draft,
    ):
        return e2e.run_item(item=item, collection_name=collection_name)
