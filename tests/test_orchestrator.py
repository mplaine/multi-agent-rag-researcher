from typing import Any

import pytest

from rag_researcher.agents import orchestrator
from rag_researcher.agents.orchestrator import OrchestratorState, run_orchestration
from rag_researcher.evidence import ResearchEvidencePack
from rag_researcher.router import SMALL_TALK_REPLIES, Routing

PACK = ResearchEvidencePack(
    query="what is gemma",
    route_used="documents",
    summary="Found.",
    document_evidence={"chunks": [{"citation": "[a.pdf p.1]"}]},
)
EVIDENCE_STEPS = ["call_writer_agent", "call_verifier_agent"]


def make_state(**overrides: Any) -> OrchestratorState:
    values: dict[str, Any] = dict(
        session_id="s1",
        collection_name="docs_test",
        user_query="what is gemma",
        last_user_query="",
        cached_query="",
        cached_evidence=None,
    )
    return OrchestratorState(**(values | overrides))


def use_route(monkeypatch, route: str, small_talk_kind: str = "thanks") -> None:
    routing = Routing(route=route, small_talk_kind=small_talk_kind, answers={})  # type: ignore[arg-type]
    monkeypatch.setattr(orchestrator, "route_turn", lambda *args, **kwargs: routing)


@pytest.fixture
def fake_workers(monkeypatch):
    """Replace the worker agents and the memory writes with fakes. Return the saved evidence."""
    saved: list[tuple] = []
    monkeypatch.setattr(orchestrator, "retriever_agent", lambda query, **kwargs: PACK)
    monkeypatch.setattr(orchestrator, "writer_agent", lambda **kwargs: "draft")
    monkeypatch.setattr(orchestrator, "verifier_agent", lambda **kwargs: "verified")
    monkeypatch.setattr(orchestrator, "save_evidence", lambda *args: saved.append(args))
    return saved


def test_retrieve_route_runs_the_workers_in_order(fake_workers, monkeypatch):
    use_route(monkeypatch, "retrieve")
    state = make_state()

    assert run_orchestration(state, verbose=False) == "verified"
    assert state.steps == ["call_retriever_agent", *EVIDENCE_STEPS]
    assert state.evidence == PACK
    assert state.written_draft == "draft"
    assert state.verification == "verified"
    assert fake_workers == [("s1", "what is gemma", PACK)]


def test_reuse_route_uses_the_cached_evidence(fake_workers, monkeypatch):
    use_route(monkeypatch, "reuse_cached_evidence")
    state = make_state(cached_evidence=PACK)

    assert run_orchestration(state, verbose=False) == "verified"
    assert state.steps == ["reuse_cached_evidence", *EVIDENCE_STEPS]
    assert state.evidence == PACK
    assert fake_workers == []


@pytest.mark.parametrize(
    ("route", "answer"),
    [
        ("social", SMALL_TALK_REPLIES["thanks"]),
        ("out_of_scope", orchestrator.OUT_OF_SCOPE_REPLY),
    ],
)
def test_direct_routes_run_no_worker(fake_workers, monkeypatch, route, answer):
    use_route(monkeypatch, route)
    state = make_state()

    assert run_orchestration(state, verbose=False) == answer
    assert state.steps == []
    assert state.evidence is None


def test_retrieval_without_evidence_gives_the_retriever_summary(
    fake_workers, monkeypatch
):
    use_route(monkeypatch, "retrieve")
    empty = ResearchEvidencePack(query="q", route_used="none", summary="Nothing found.")
    monkeypatch.setattr(orchestrator, "retriever_agent", lambda query, **kwargs: empty)
    state = make_state()

    assert run_orchestration(state, verbose=False) == "Nothing found."
    assert state.steps == ["call_retriever_agent"]
    assert fake_workers == []


def test_verified_report_keeps_no_link_outside_the_web_results(
    fake_workers, monkeypatch
):
    use_route(monkeypatch, "retrieve")
    monkeypatch.setattr(
        orchestrator,
        "verifier_agent",
        lambda **kwargs: "Fact ([paper, p. 3](https://huggingface.co/papers/1)).",
    )

    assert run_orchestration(make_state(), verbose=False) == "Fact (paper, p. 3)."
