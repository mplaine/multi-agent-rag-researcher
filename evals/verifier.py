"""The task of the verifier suite: the verifier agent checks a given draft against frozen evidence.

Most drafts hold one seeded defect, and the other drafts are correct. Thus the suite measures the defects
that the verifier removes and the correct drafts that it keeps.
"""

import time
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

from evals.e2e import usage_by_model
from evals.writer import load_evidence
from rag_researcher.agents.verifier import verifier_agent


def run_item(*, item: dict[str, Any], collection_name: str) -> dict[str, Any]:
    """Run the verifier on the draft of the item, and return what the checks need."""
    query, draft = item["input"]["query"], item["input"]["draft"]
    try:
        evidence = load_evidence(item["metadata"]["evidence"])
        evidence_text = evidence.formatted()
        start = time.perf_counter()
        with get_usage_metadata_callback() as usage:
            # The orchestrator removes unknown links after the verifier. The suite keeps them, so it tests the verifier only.
            answer = verifier_agent(
                user_query=query,
                written_draft=draft,
                evidence_text=evidence_text,
            )
        turn = {
            "query": query,
            "draft": draft,
            "answer": answer,
            "evidence": evidence.model_dump(),
            "citations": [c.get("citation", "") for c in evidence.document_chunks],
            "urls": [r.get("url", "") for r in evidence.web_results],
            "latency_s": round(time.perf_counter() - start, 2),
            "usage": usage_by_model(usage.usage_metadata),
        }
    # A missing evidence file or an API error makes the item run invalid, not failed.
    except Exception as error:
        return {"invalid": f"{type(error).__name__}: {error}", "turns": []}
    return {"invalid": None, "turns": [turn]}
