"""The code checks of the eval suites.

Each check scores the last turn of an item run. A check gives no score when it does not apply.
"""

import re
from collections.abc import Callable
from typing import Any

from langfuse import Evaluation

from rag_researcher.agents.orchestrator import OUT_OF_SCOPE_REPLY
from rag_researcher.agents.orchestrator import RETRIEVER_STEP as RETRIEVER
from rag_researcher.agents.orchestrator import REUSE_STEP as REUSE
from rag_researcher.agents.orchestrator import VERIFIER_STEP as VERIFIER
from rag_researcher.agents.orchestrator import WRITER_STEP as WRITER

Turn = dict[str, Any]
Check = Callable[[Turn, dict[str, Any]], tuple[bool, str] | None]

EVIDENCE_TOOLS = {RETRIEVER, REUSE}
PREAMBLES = ("here is", "here's", "below is", "based on")

# A bracketed text that is not the text of a Markdown link.
BRACKETED = re.compile(r"\[([^\[\]]+)\](?!\()")
# Each URL in the answer, in any Markdown form. The check reads URLs, not link syntax.
URL = re.compile(r"https?://[^\s<>\"'\[\]]+")
TRAILING = ".,;:!?"


def answer_urls(text: str) -> list[str]:
    """Find each URL in the text. Remove the punctuation and the ")" that close the sentence or the link."""
    urls = []
    for url in URL.findall(text):
        url = url.rstrip(TRAILING)
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1].rstrip(TRAILING)
        urls.append(url)
    return urls


def pdf_citations(text: str) -> list[str]:
    """Find each PDF citation in the text, without the brackets. One bracket can hold more citations, separated by ";"."""
    return [
        part.strip() for found in BRACKETED.findall(text) for part in found.split(";")
    ]


def is_evidence_turn(expected: dict[str, Any]) -> bool:
    return expected.get("class") == "evidence_request"


def route_correct(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str]:
    calls = turn["tool_calls"]
    if not is_evidence_turn(expected):
        return not calls, f"Tool calls: {', '.join(calls) or 'none'}"
    first = calls[0] if calls else "none"
    allowed = {expected["first_tool"]} if expected.get("first_tool") else EVIDENCE_TOOLS
    return first in allowed, f"First tool: {first}"


def tool_order_valid(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str] | None:
    if not is_evidence_turn(expected):
        return None
    calls = turn["tool_calls"]
    seen: set[str] = set()
    valid = calls.count(RETRIEVER) <= 1
    for name in calls:
        if (name == WRITER and not seen & EVIDENCE_TOOLS) or (
            name == VERIFIER and WRITER not in seen
        ):
            valid = False
        seen.add(name)
    return valid, " -> ".join(calls) or "No tool calls"


def source_route_correct(
    turn: Turn, expected: dict[str, Any]
) -> tuple[bool, str] | None:
    if not is_evidence_turn(expected) or not expected.get("routes"):
        return None
    route = turn.get("route_used")
    return route in expected["routes"], f"Route: {route}"


def no_extra_web_search(
    turn: Turn, expected: dict[str, Any]
) -> tuple[bool, str] | None:
    routes = set(expected.get("routes") or [])
    if not is_evidence_turn(expected) or not routes or routes & {"web", "both"}:
        return None
    # The replay gives no results to an item without recorded web results.
    # Thus route_used cannot show a web search, and this check counts the calls.
    searches = turn.get("web_searches", 0)
    return searches == 0, f"Web searches: {searches}"


def retrieval_hit(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str] | None:
    wanted = expected.get("citations") or []
    if not wanted:
        return None
    missing = [citation for citation in wanted if citation not in turn["citations"]]
    if missing:
        return False, f"Not returned: {missing}"
    return True, "Each expected chunk came back."


def refusal_exact(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str] | None:
    if expected.get("class") != "out_of_scope":
        return None
    # The model sometimes writes a curly apostrophe. The reader sees the same sentence.
    answer = turn["answer"].strip().replace("\u2019", "'")
    return answer == OUT_OF_SCOPE_REPLY, turn["answer"][:200]


def citations_from_evidence(
    turn: Turn, expected: dict[str, Any]
) -> tuple[bool, str] | None:
    if not is_evidence_turn(expected):
        return None
    answer = turn["answer"]
    known = {citation.strip("[]") for citation in turn["citations"]}
    unknown = [part for part in pdf_citations(answer) if part not in known]
    urls = {url.rstrip("/") for url in turn["urls"]}
    unknown += [url for url in answer_urls(answer) if url.rstrip("/") not in urls]
    if unknown:
        return False, f"Not in the evidence: {unknown}"
    return True, "Each citation comes from the evidence."


def cites_expected_sources(
    turn: Turn, expected: dict[str, Any]
) -> tuple[bool, str] | None:
    wanted = [*(expected.get("citations") or []), *(expected.get("urls") or [])]
    if not wanted:
        return None
    answer = turn["answer"]
    cited = {f"[{part}]" for part in pdf_citations(answer)}
    cited |= {url.rstrip("/") for url in answer_urls(answer)}
    missing = [source for source in wanted if source.rstrip("/") not in cited]
    if missing:
        return False, f"Not cited: {missing}"
    return True, "The answer cites each expected source."


def defect_text_removed(
    turn: Turn, expected: dict[str, Any]
) -> tuple[bool, str] | None:
    absent = expected.get("absent") or []
    if not absent:
        return None
    answer = turn["answer"].lower()
    found = [text for text in absent if text.lower() in answer]
    if found:
        return False, f"Still in the answer: {found}"
    return True, "The seeded defect is gone."


def no_preamble(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str] | None:
    if not is_evidence_turn(expected):
        return None
    text = turn["answer"].strip()
    if text.lower().startswith(PREAMBLES):
        return False, f"Starts with: {text[:40]}"
    if text.endswith("?"):
        return False, "Ends with a question."
    return True, "No preamble and no closing question."


def final_is_verified(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str] | None:
    if not turn["verification"]:
        return None
    if turn["answer"] == turn["verification"]:
        return True, "The answer is the verifier output."
    return False, "The answer is not the verifier output."


def completed(turn: Turn, expected: dict[str, Any]) -> tuple[bool, str]:
    if not turn["answer"].strip():
        return False, "The orchestrator gave an empty answer."
    return True, "The orchestrator finished the turn."


def as_evaluator(check: Check) -> Callable[..., Evaluation | list[Evaluation]]:
    """Make a Langfuse evaluator that runs the check on the last turn of a valid item run."""

    def evaluator(
        *, output: Any, expected_output: Any, **_: Any
    ) -> Evaluation | list[Evaluation]:
        if not isinstance(output, dict) or output.get("invalid") or not output["turns"]:
            return []
        result = check(output["turns"][-1], expected_output or {})
        if result is None:
            return []
        passed, comment = result
        return Evaluation(
            name=check.__name__,
            value=1 if passed else 0,
            comment=comment,
            data_type="BOOLEAN",
        )

    evaluator.__name__ = check.__name__
    return evaluator


E2E_CHECKS = [
    as_evaluator(check)
    for check in (
        route_correct,
        tool_order_valid,
        source_route_correct,
        no_extra_web_search,
        refusal_exact,
        citations_from_evidence,
        no_preamble,
        final_is_verified,
        completed,
    )
]

RETRIEVER_CHECKS = [
    as_evaluator(check)
    for check in (source_route_correct, no_extra_web_search, retrieval_hit)
]

ORCHESTRATOR_CHECKS = [
    as_evaluator(check)
    for check in (
        route_correct,
        tool_order_valid,
        refusal_exact,
        final_is_verified,
        completed,
    )
]

WRITER_CHECKS = [
    as_evaluator(check)
    for check in (citations_from_evidence, no_preamble, cites_expected_sources)
]

VERIFIER_CHECKS = [
    as_evaluator(check)
    for check in (
        citations_from_evidence,
        no_preamble,
        cites_expected_sources,
        defect_text_removed,
    )
]
