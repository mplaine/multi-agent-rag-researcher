from typing import Any

import pytest

from rag_researcher.agents import orchestrator
from rag_researcher.agents.orchestrator import (
    OrchestratorState,
    build_orchestrator_tools,
    run_orchestration,
)
from rag_researcher.evidence import ResearchEvidencePack

PACK = ResearchEvidencePack(
    query="what is gemma",
    route_used="documents",
    summary="Found.",
    document_evidence={"chunks": [{"citation": "[a.pdf p.1]"}]},
)


def make_state(**overrides: Any) -> OrchestratorState:
    values: dict[str, Any] = dict(
        session_id="s1",
        collection_name="docs_test",
        user_query="what is gemma",
        current_date="2026-12-11",
        last_user_query="",
        cached_query="",
        cached_evidence=None,
    )
    return OrchestratorState(**(values | overrides))


def tools_by_name(state: OrchestratorState) -> dict[str, Any]:
    return {t.name: t for t in build_orchestrator_tools(state, verbose=False)}


@pytest.fixture
def fake_workers(monkeypatch):
    """Replace the worker agents and the memory writes with fakes."""
    saved: list[tuple] = []
    monkeypatch.setattr(orchestrator, "retriever_agent", lambda query, **kwargs: PACK)
    monkeypatch.setattr(orchestrator, "writer_agent", lambda **kwargs: "draft")
    monkeypatch.setattr(orchestrator, "verifier_agent", lambda **kwargs: "verified")
    monkeypatch.setattr(orchestrator, "save_evidence", lambda *args: saved.append(args))
    monkeypatch.setattr(orchestrator, "save_last_user_query", lambda *args: None)
    return saved


def test_writer_and_verifier_wait_for_their_inputs(fake_workers):
    tools = tools_by_name(make_state())

    assert tools["call_writer_agent"].invoke({}).startswith("Cannot write yet")
    assert tools["call_verifier_agent"].invoke({}).startswith("Cannot verify yet")


def test_cached_evidence_is_activated_once(fake_workers):
    state = make_state(cached_evidence=PACK)
    tools = tools_by_name(state)

    output = tools["reuse_cached_evidence"].invoke({"reason": "same topic"})

    assert output.startswith("Reused cached evidence: same topic")
    assert "Updated state:" in output
    assert state.evidence == PACK
    assert (
        tools["reuse_cached_evidence"]
        .invoke({"reason": "again"})
        .startswith("Evidence is already active")
    )


def test_full_turn_uses_the_state(fake_workers):
    state = make_state()
    tools = tools_by_name(state)

    tools["call_retriever_agent"].invoke({"query": "gemma"})
    tools["call_writer_agent"].invoke({})
    output = tools["call_verifier_agent"].invoke({})

    assert state.retrieval_attempted
    assert state.evidence == PACK
    assert fake_workers == [("s1", "what is gemma", PACK)]
    assert state.written_draft == "draft"
    assert output.startswith("verified")
    assert "has_verification: True" in output


def test_orchestration_returns_the_verified_report(fake_workers, monkeypatch):
    # The model rewrites the report in its last reply.
    monkeypatch.setattr(orchestrator, "run_agent", lambda **kwargs: "rewritten")
    state = make_state(verification="verified report")

    assert run_orchestration(state, verbose=False) == "verified report"
    assert run_orchestration(make_state(), verbose=False) == "rewritten"


def test_orchestration_falls_back_to_the_verified_report(fake_workers, monkeypatch):
    # The model still calls tools after the last allowed request.
    monkeypatch.setattr(orchestrator, "run_agent", lambda **kwargs: None)
    state = make_state(verification="verified report")

    assert run_orchestration(state, verbose=False) == "verified report"
    assert run_orchestration(make_state(), verbose=False).startswith("Stopped")


def test_verified_report_keeps_no_link_outside_the_web_results(
    fake_workers, monkeypatch
):
    monkeypatch.setattr(
        orchestrator,
        "verifier_agent",
        lambda **kwargs: "Fact ([paper, p. 3](https://huggingface.co/papers/1)).",
    )
    state = make_state(evidence=PACK, written_draft="draft")

    tools_by_name(state)["call_verifier_agent"].invoke({})

    assert state.verification == "Fact (paper, p. 3)."


def test_direct_reply_keeps_no_link_outside_the_web_results(fake_workers, monkeypatch):
    # The model answers without a verified report, for example after the writer only.
    monkeypatch.setattr(
        orchestrator,
        "run_agent",
        lambda **kwargs: "Fact ([paper](https://huggingface.co/papers/1)).",
    )

    assert (
        run_orchestration(make_state(evidence=PACK), verbose=False) == "Fact (paper)."
    )


def test_orchestration_stops_when_the_verified_report_exists(fake_workers, monkeypatch):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        orchestrator, "run_agent", lambda **kwargs: calls.append(kwargs)
    )
    state = make_state()

    run_orchestration(state, verbose=False)

    stop_when = calls[0]["stop_when"]
    assert not stop_when()
    state.verification = "verified report"
    assert stop_when()
