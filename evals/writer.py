"""The task of the writer suite: the writer agent drafts an answer from frozen evidence.

The frozen evidence gives the same input to each run. Thus a change in a score comes from the writer.
"""

import time
from pathlib import Path
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

from evals.e2e import usage_by_model
from rag_researcher.agents.writer import writer_agent
from rag_researcher.evidence import ResearchEvidencePack

EVIDENCE_DIR = Path(__file__).parent / "fixtures" / "evidence"


def load_evidence(item_id: str) -> ResearchEvidencePack:
    """Load the frozen evidence pack of the item."""
    path = EVIDENCE_DIR / f"{item_id}.json"
    return ResearchEvidencePack.model_validate_json(path.read_text())


def run_item(*, item: dict[str, Any], collection_name: str) -> dict[str, Any]:
    """Run the writer on the query and the frozen evidence of the item, and return what the checks need."""
    query = item["input"][-1]
    try:
        evidence = load_evidence(item["metadata"]["item_id"])
        evidence_text = evidence.formatted()
        start = time.perf_counter()
        with get_usage_metadata_callback() as usage:
            answer = writer_agent(user_query=query, evidence_text=evidence_text)
        turn = {
            "query": query,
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
