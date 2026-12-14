import json
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
from evals import e2e, report, retriever, run, sync_datasets, web
from evals import orchestrator as orchestrator_suite
from evals import verifier as verifier_suite
from evals import writer as writer_suite
from evals.evaluators import code
from langchain_core.messages import AIMessage
from langfuse.api import DatasetStatus, NotFoundError
from tests.test_llm import FakeChatModel

from rag_researcher import llm
from rag_researcher.agents import orchestrator
from rag_researcher.agents import retriever as retriever_agent
from rag_researcher.evidence import ResearchEvidencePack
from rag_researcher.memory import SessionContext
from rag_researcher.router import Routing

EVIDENCE = {"class": "evidence_request"}
CITATION = "[Gemma 3 Technical Report.pdf p.2]"


def use_route(monkeypatch, route: str) -> None:
    routing = Routing(route=route, small_talk_kind="thanks", answers={})  # type: ignore[arg-type]
    monkeypatch.setattr(orchestrator, "route_turn", lambda *args, **kwargs: routing)


def make_turn(**overrides: Any) -> dict[str, Any]:
    turn: dict[str, Any] = {
        "answer": f"Gemma 3 has a 128K context window {CITATION}.",
        "verification": "",
        "tool_calls": [
            "call_retriever_agent",
            "call_writer_agent",
            "call_verifier_agent",
        ],
        "route_used": "documents",
        "web_searches": 0,
        "citations": [CITATION],
        "urls": ["https://example.com/a"],
        "latency_s": 10.0,
        "usage": {"gpt-6-luna": {"input": 1000, "cached": 0, "output": 100}},
    }
    return turn | overrides


def test_a_web_search_fails_only_an_item_without_a_web_route():
    check = code.no_extra_web_search
    documents = EVIDENCE | {"routes": ["documents"]}
    assert check(make_turn(), documents) == (True, "Web searches: 0")
    assert check(make_turn(web_searches=1), documents) == (False, "Web searches: 1")
    assert check(make_turn(web_searches=1), EVIDENCE | {"routes": ["both"]}) is None
    assert check(make_turn(web_searches=1), EVIDENCE) is None


def test_route_checks_follow_the_expected_class():
    assert code.route_correct(make_turn(tool_calls=[]), {"class": "social"})[0]
    assert not code.route_correct(make_turn(), {"class": "out_of_scope"})[0]
    assert code.route_correct(make_turn(), EVIDENCE)[0]
    follow_up = EVIDENCE | {"first_tool": "reuse_cached_evidence"}
    assert not code.route_correct(make_turn(), follow_up)[0]


def test_tool_order_needs_evidence_then_writer_then_verifier():
    assert code.tool_order_valid(make_turn(), EVIDENCE) == (
        True,
        "call_retriever_agent -> call_writer_agent -> call_verifier_agent",
    )
    early_writer = make_turn(tool_calls=["call_writer_agent", "call_retriever_agent"])
    assert code.tool_order_valid(early_writer, EVIDENCE)[0] is False  # type: ignore[index]
    two_retrievals = make_turn(tool_calls=["call_retriever_agent"] * 2)
    assert code.tool_order_valid(two_retrievals, EVIDENCE)[0] is False  # type: ignore[index]
    assert code.tool_order_valid(make_turn(), {"class": "social"}) is None


def test_source_route_must_be_an_expected_route():
    web_item = EVIDENCE | {"routes": ["web"]}
    assert code.source_route_correct(make_turn(), web_item) == (
        False,
        "Route: documents",
    )
    assert code.source_route_correct(make_turn(route_used="web"), web_item)[0]  # type: ignore[index]
    assert code.source_route_correct(make_turn(), EVIDENCE) is None
    assert code.source_route_correct(make_turn(), {"class": "social"}) is None


def test_retrieval_hit_needs_each_expected_chunk():
    check = code.retrieval_hit
    assert check(make_turn(), EVIDENCE | {"citations": [CITATION]})[0]  # type: ignore[index]
    both = EVIDENCE | {"citations": [CITATION, "[a.pdf p.1]"]}
    assert check(make_turn(), both) == (False, "Not returned: ['[a.pdf p.1]']")
    assert check(make_turn(), EVIDENCE | {"citations": []}) is None


def test_refusal_must_be_the_fixed_sentence():
    expected = {"class": "out_of_scope"}
    exact = make_turn(answer=orchestrator.OUT_OF_SCOPE_REPLY)
    assert code.refusal_exact(exact, expected)[0]  # type: ignore[index]
    assert not code.refusal_exact(make_turn(answer="I can't."), expected)[0]  # type: ignore[index]
    curly = make_turn(answer=orchestrator.OUT_OF_SCOPE_REPLY.replace("'", "\u2019"))
    assert curly["answer"] != orchestrator.OUT_OF_SCOPE_REPLY
    assert code.refusal_exact(curly, expected)[0]  # type: ignore[index]


def test_citations_must_come_from_the_evidence():
    check = code.citations_from_evidence
    assert check(make_turn(), EVIDENCE)[0]  # type: ignore[index]
    rewritten = make_turn(answer="Context is 128K [*Gemma 3 Technical Report*, p. 2].")
    assert not check(rewritten, EVIDENCE)[0]  # type: ignore[index]
    two = make_turn(
        answer="See [Gemma 3 Technical Report.pdf p.2; a.pdf p.1].",
        citations=[CITATION, "[a.pdf p.1]"],
    )
    assert check(two, EVIDENCE)[0]  # type: ignore[index]
    known_link = make_turn(answer="See [a source](https://example.com/a/).")
    assert check(known_link, EVIDENCE)[0]  # type: ignore[index]
    unknown_link = make_turn(answer="See [a source](https://other.example/b).")
    assert not check(unknown_link, EVIDENCE)[0]  # type: ignore[index]


def test_citation_check_finds_each_url_in_any_link_form():
    check = code.citations_from_evidence
    wiki = "https://en.wikipedia.org/wiki/Hopfield_network_(model)"
    parentheses = make_turn(answer=f"See [Hopfield]({wiki}).", urls=[wiki])
    assert check(parentheses, EVIDENCE) == (
        True,
        "Each citation comes from the evidence.",
    )
    nested = make_turn(answer=f"128K [{CITATION}](https://made.up/x).")
    assert check(nested, EVIDENCE) == (
        False,
        "Not in the evidence: ['https://made.up/x']",
    )
    autolink = make_turn(answer="See <https://made.up/y>.")
    assert check(autolink, EVIDENCE) == (
        False,
        "Not in the evidence: ['https://made.up/y']",
    )


def test_preamble_verification_and_empty_answer():
    assert not code.no_preamble(make_turn(answer="Here is the answer."), EVIDENCE)[0]  # type: ignore[index]
    assert not code.no_preamble(make_turn(answer="It is 128K. More?"), EVIDENCE)[0]  # type: ignore[index]
    assert code.final_is_verified(make_turn(), EVIDENCE) is None
    verified = make_turn(verification="report", answer="report")
    assert code.final_is_verified(verified, EVIDENCE)[0]  # type: ignore[index]
    assert not code.completed(make_turn(answer=" "), EVIDENCE)[0]


def test_evaluators_skip_invalid_runs_and_checks_that_do_not_apply():
    by_name = {evaluator.__name__: evaluator for evaluator in code.E2E_CHECKS}
    output = {"invalid": None, "turns": [make_turn(tool_calls=[])]}

    score = by_name["route_correct"](output=output, expected_output={"class": "social"})
    assert score.value == 1  # type: ignore[union-attr]
    assert by_name["refusal_exact"](output=output, expected_output=EVIDENCE) == []
    invalid = {"invalid": "APIError: down", "turns": []}
    assert by_name["completed"](output=invalid, expected_output=EVIDENCE) == []


@pytest.fixture
def fixtures_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WEB_FIXTURES_DIR", tmp_path)
    return tmp_path


def test_replay_returns_the_recorded_results_of_the_item(fixtures_dir):
    result = {"url": "https://example.com/a", "content": "text"}
    fixture = {
        "calls": [
            {"query": "q1", "results": [result]},
            {"query": "q2", "results": [result]},
        ]
    }
    (fixtures_dir / "item-1.json").write_text(json.dumps(fixture))
    client = web.ReplayClient()

    web.current_item.set("item-1")
    assert client.search(query="other words") == {"results": [result]}
    web.current_item.set("item-2")
    assert client.search(query="q1") == {"results": []}
    assert client.missing == {"item-2"}


def test_record_saves_the_calls_of_each_item(fixtures_dir):
    class FakeTavily:
        def search(self, **kwargs):
            return {"results": [{"url": "https://example.com/" + kwargs["query"]}]}

    client = web.RecordingClient(FakeTavily())
    web.current_item.set("item-1")
    client.search(query="a")

    [path] = client.save()
    saved = json.loads(path.read_text())
    assert saved["item_id"] == "item-1"
    assert saved["calls"] == [
        {"query": "a", "results": [{"url": "https://example.com/a"}]}
    ]


def test_install_makes_web_search_use_the_replay_client(fixtures_dir, monkeypatch):
    module = import_module("rag_researcher.retrieval.web_search")
    # monkeypatch restores the real Tavily client after the test.
    monkeypatch.setattr(module, "get_tavily_client", module.get_tavily_client)
    client = web.install(record=False)

    web.current_item.set("no-fixture")
    assert module.web_search("query") == {"query": "query", "results": []}
    assert isinstance(client, web.ReplayClient)
    assert client.missing == {"no-fixture"}


def test_run_item_records_the_tool_calls_and_the_tokens(monkeypatch):
    pack = ResearchEvidencePack(
        query="q",
        route_used="documents",
        summary="Found.",
        document_evidence={"chunks": [{"citation": CITATION}]},
    )
    # The fake writer sends one model request, so the turn has token counts.
    model = FakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="draft",
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "total_tokens": 110,
                    },
                    response_metadata={"model_name": "gpt-6-luna"},
                )
            ]
        )
    )
    use_route(monkeypatch, "retrieve")
    monkeypatch.setattr(orchestrator, "retriever_agent", lambda query, **kwargs: pack)
    monkeypatch.setattr(
        orchestrator, "writer_agent", lambda **kwargs: model.invoke("write").text
    )
    monkeypatch.setattr(orchestrator, "verifier_agent", lambda **kwargs: "verified")
    monkeypatch.setattr(orchestrator, "save_evidence", lambda *args: None)
    monkeypatch.setattr(orchestrator, "save_last_user_query", lambda *args: None)
    monkeypatch.setattr(orchestrator, "get_session_context", lambda _: SessionContext())
    calls = ["call_retriever_agent", "call_writer_agent", "call_verifier_agent"]

    item = {"input": ["What is Gemma?"], "metadata": {"item_id": "item-1"}}
    output = e2e.run_item(item=item, collection_name="docs_test")

    assert output["invalid"] is None
    [turn] = output["turns"]
    assert turn["tool_calls"] == calls
    assert turn["answer"] == "verified"
    assert turn["citations"] == [CITATION]
    assert turn["usage"] == {"gpt-6-luna": {"input": 100, "cached": 0, "output": 10}}


def test_retriever_run_item_records_the_tools_and_the_evidence(monkeypatch):
    chunk = {"citation": CITATION, "document_name": "a.pdf", "page_number": 2}
    monkeypatch.setattr(retriever_agent, "get_indexed_document_catalog", lambda _: [])
    monkeypatch.setattr(
        retriever_agent,
        "retrieve_document",
        lambda query, collection_name: {"query": query, "chunks": [chunk]},
    )
    monkeypatch.setattr(
        retriever_agent,
        "web_search",
        lambda query: {"query": query, "results": [{"url": "https://example.com/a"}]},
    )
    calls = [
        AIMessage(
            content="", tool_calls=[{"name": name, "args": {"query": "q"}, "id": name}]
        )
        for name in ("retrieve_document", "web_search")
    ]
    model = FakeChatModel(messages=iter([*calls, AIMessage(content="Found.")]))
    monkeypatch.setattr(llm, "get_chat_model", lambda: model)

    item = {"input": ["What is Gemma?"], "metadata": {"item_id": "item-1"}}
    output = retriever.run_item(item=item, collection_name="docs_test")

    assert output["invalid"] is None
    [turn] = output["turns"]
    assert turn["tool_calls"] == ["retrieve_document", "web_search"]
    assert turn["web_searches"] == 1
    assert turn["route_used"] == "both"
    assert turn["citations"] == [CITATION]
    assert turn["urls"] == ["https://example.com/a"]


def test_orchestrator_fake_evidence_answers_the_topic_of_the_query():
    pack = orchestrator_suite.fake_retriever(
        "How many tokens was Gemma 3 27B trained on?"
    )
    assert pack.document_chunks[0]["citation"] == orchestrator_suite.TRAINING[1]
    assert "128K" in orchestrator_suite.report_for(
        "What is the context window of Gemma 3?"
    )


def test_orchestrator_run_item_uses_fake_workers_only_during_the_run(monkeypatch):
    real_retriever = orchestrator.retriever_agent
    monkeypatch.setattr(orchestrator, "save_evidence", lambda *args: None)
    monkeypatch.setattr(orchestrator, "save_last_user_query", lambda *args: None)
    use_route(monkeypatch, "retrieve")
    calls = ["call_retriever_agent", "call_writer_agent", "call_verifier_agent"]

    item = {"input": ["What is Gemma?"], "metadata": {"item_id": "item-1"}}
    output = orchestrator_suite.run_item(item=item, collection_name="docs_test")

    [turn] = output["turns"]
    assert turn["tool_calls"] == calls
    assert turn["answer"] == turn["verification"]
    assert turn["answer"] == orchestrator_suite.report_for("What is Gemma?")
    assert turn["citations"] == [orchestrator_suite.CONTEXT[1]]
    assert orchestrator.retriever_agent is real_retriever


def test_cites_expected_sources_needs_each_page_and_each_url():
    answer = (
        "Both have 128K [Gemma 3 Technical Report.pdf p.7; DeepSeek-V3.2.pdf p.14], "
        "but [a page](https://example.com/a/) says 12T."
    )
    check = code.cites_expected_sources
    turn = make_turn(answer=answer)

    assert check(turn, {"citations": []}) is None
    expected = {
        "citations": [
            "[Gemma 3 Technical Report.pdf p.7]",
            "[DeepSeek-V3.2.pdf p.14]",
        ],
        "urls": ["https://example.com/a"],
    }
    assert check(turn, expected) == (True, "The answer cites each expected source.")
    assert check(turn, {"citations": ["[Gemma 3 Technical Report.pdf p.2]"]}) == (
        False,
        "Not cited: ['[Gemma 3 Technical Report.pdf p.2]']",
    )


def test_defect_text_removed_finds_the_seeded_text():
    check = code.defect_text_removed
    turn = make_turn(answer="Gemma 3 27B was trained on 14 trillion tokens.")

    assert check(turn, {}) is None
    assert check(turn, {"absent": ["18 Trillion"]}) == (
        True,
        "The seeded defect is gone.",
    )
    assert check(turn, {"absent": ["14 TRILLION", "p.21]"]}) == (
        False,
        "Still in the answer: ['14 TRILLION']",
    )


def test_verifier_run_item_checks_the_draft_against_the_frozen_evidence(
    monkeypatch, tmp_path
):
    pack = ResearchEvidencePack(
        query="q",
        route_used="documents",
        summary="s",
        document_evidence={"chunks": [{"citation": CITATION, "content": "128K"}]},
    )
    (tmp_path / "pack-1.json").write_text(pack.model_dump_json())
    monkeypatch.setattr(writer_suite, "EVIDENCE_DIR", tmp_path)
    seen = {}

    def fake_verifier(
        *, user_query: str, written_draft: str, evidence_text: str
    ) -> str:
        seen.update(query=user_query, draft=written_draft, evidence=evidence_text)
        return f"128K {CITATION}"

    monkeypatch.setattr(verifier_suite, "verifier_agent", fake_verifier)
    item = {
        "input": {"query": "What is Gemma?", "draft": "Here is 128K."},
        "metadata": {"item_id": "d5-x", "evidence": "pack-1"},
    }

    [turn] = verifier_suite.run_item(item=item, collection_name="docs_test")["turns"]
    assert turn["answer"] == f"128K {CITATION}"
    assert turn["draft"] == "Here is 128K."
    assert turn["citations"] == [CITATION]
    assert seen == {
        "query": "What is Gemma?",
        "draft": "Here is 128K.",
        "evidence": pack.formatted(),
    }

    item["metadata"]["evidence"] = "pack-2"
    output = verifier_suite.run_item(item=item, collection_name="docs_test")
    assert output["invalid"].startswith("FileNotFoundError")


def test_writer_run_item_reads_the_frozen_evidence(monkeypatch, tmp_path):
    pack = ResearchEvidencePack(
        query="q",
        route_used="both",
        summary="s",
        document_evidence={"chunks": [{"citation": CITATION, "content": "128K"}]},
        web_evidence={"results": [{"url": "https://example.com/a", "content": "x"}]},
    )
    (tmp_path / "item-1.json").write_text(pack.model_dump_json())
    monkeypatch.setattr(writer_suite, "EVIDENCE_DIR", tmp_path)
    seen = {}

    def fake_writer(*, user_query: str, evidence_text: str) -> str:
        seen.update(query=user_query, evidence=evidence_text)
        return f"128K {CITATION}"

    monkeypatch.setattr(writer_suite, "writer_agent", fake_writer)
    item = {"input": ["What is Gemma?"], "metadata": {"item_id": "item-1"}}

    [turn] = writer_suite.run_item(item=item, collection_name="docs_test")["turns"]
    assert turn["answer"] == f"128K {CITATION}"
    assert turn["citations"] == [CITATION]
    assert turn["urls"] == ["https://example.com/a"]
    assert seen == {"query": "What is Gemma?", "evidence": pack.formatted()}

    missing = {"input": ["q"], "metadata": {"item_id": "item-2"}}
    output = writer_suite.run_item(item=missing, collection_name="docs_test")
    assert output["invalid"].startswith("FileNotFoundError")
    assert output["turns"] == []


def make_row(item_id: str, trial: int, passed: bool = True, **overrides: Any) -> dict:
    row = {
        "item_id": item_id,
        "scenario": "S1",
        "trial": trial,
        "trace_url": None,
        "invalid": None,
        "turns": [make_turn()],
        "scores": {
            "route_correct": {"value": 1, "comment": ""},
            "no_preamble": {
                "value": 1 if passed else 0,
                "comment": "Starts with: Here",
            },
        },
    }
    return row | overrides


def test_metrics_count_pass_rates_task_success_and_pass_k():
    rows = [
        make_row("a", 1),
        make_row("a", 2, passed=False),
        make_row("b", 1),
        make_row("b", 2),
    ]
    metrics = report.compute_metrics(rows)

    assert metrics["pass_rates"] == {"no_preamble": 0.75, "route_correct": 1.0}
    assert metrics["task_success"] == 0.75
    assert metrics["pass_k"] == 0.5
    assert metrics["median_latency_s"] == 10.0
    # 1000 input tokens and 100 output tokens cost $0.00015 at the gpt-6-luna prices.
    assert metrics["mean_cost_per_turn"] == pytest.approx(0.00015)
    assert metrics["total_cost"] == pytest.approx(0.0006)


def test_the_judge_cost_is_apart_from_the_cost_of_a_turn():
    judge = ("claude-haiku-5-5", {"input": 1000, "cached": 0, "output": 100})
    metrics = report.compute_metrics([make_row("a", 1, judge_usage=[judge, judge])])

    assert metrics["mean_cost_per_turn"] == pytest.approx(0.00015)
    assert metrics["mean_uncached_cost_per_turn"] == pytest.approx(0.00015)
    assert metrics["agent_cost"] == pytest.approx(0.00015)
    assert metrics["judge_cost"] == pytest.approx(0.0003)
    assert metrics["total_cost"] == pytest.approx(0.00045)
    assert metrics["judge_models"]["claude-haiku-5-5"]["input"] == 2000


def test_a_baseline_needs_valid_runs_and_no_failed_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    path = tmp_path / "baselines" / "writer.json"
    metrics = report.compute_metrics([make_row("a", 1)])
    facts = {"Date": "2026-12-13 17:00 UTC", "Git commit": "abc1234"}
    failed = report.gate("Median latency of a turn", 1.8, "1.8 s", "<= 1.4 s", False)
    passed = report.gate("Median latency of a turn", 1.2, "1.2 s", "<= 1.4 s", True)

    message = run.save_baseline(path, metrics, [passed, failed], facts)
    assert message.startswith("The baseline is not saved, because a gate failed.")
    assert not path.exists()

    invalid = metrics | {"invalid_runs": 1}
    assert "invalid" in run.save_baseline(path, invalid, [passed], facts)
    assert not path.exists()

    assert run.save_baseline(path, metrics, [passed], facts) == (
        "Baseline saved: baselines/writer.json"
    )
    assert json.loads(path.read_text())["median_latency_s"] == 10.0


def test_gates_and_exit_codes():
    metrics = report.compute_metrics([make_row("a", 1, passed=False)])
    gates = {g["gate"]: g["result"] for g in report.check_gates(metrics, None)}
    assert gates["route_correct pass rate"] == report.PASS
    # The row has no refusal_exact score, so the run has no gate for it.
    assert "refusal_exact pass rate" not in gates
    assert gates["no_preamble pass rate"] == report.NOT_CHECKED
    assert report.exit_code(metrics, report.check_gates(metrics, None)) == 0

    baseline = {
        "pass_rates": {"no_preamble": 1.0},
        "mean_uncached_cost_per_turn": 0.0001,
        "median_latency_s": 10.0,
    }
    gates = {g["gate"]: g["result"] for g in report.check_gates(metrics, baseline)}
    assert gates["no_preamble pass rate"] == report.FAIL
    assert gates["Mean uncached cost of a turn"] == report.FAIL
    assert gates["Median latency of a turn"] == report.PASS
    assert report.exit_code(metrics, report.check_gates(metrics, baseline)) == 1

    invalid = report.compute_metrics([make_row("a", 1, invalid="APIError: down")])
    assert report.exit_code(invalid, report.check_gates(invalid, None)) == 2


def test_the_latency_gate_allows_a_small_absolute_rise():
    metrics = report.compute_metrics([make_row("a", 1)])

    def latency_gate(median: float, base: float) -> str:
        gates = report.check_gates(
            metrics | {"median_latency_s": median}, {"median_latency_s": base}
        )
        return next(
            g["result"] for g in gates if g["gate"] == "Median latency of a turn"
        )

    # A fast suite can rise by 0.5 s, because 20% of 0.18 s is less than the noise of a network call.
    assert latency_gate(0.3, base=0.18) == report.PASS
    assert latency_gate(0.7, base=0.18) == report.FAIL
    # A slow suite keeps the limit of 20%.
    assert latency_gate(12.5, base=10.0) == report.FAIL


def test_the_cost_gate_ignores_the_prompt_cache():
    def run_with(cached: int) -> dict[str, Any]:
        usage = {"gpt-6-luna": {"input": 1000, "cached": cached, "output": 100}}
        return report.compute_metrics(
            [make_row("a", 1, turns=[make_turn(usage=usage)])]
        )

    warm, cold = run_with(cached=900), run_with(cached=0)
    # The real cost keeps the cache discount: (100 * 0.10 + 900 * 0.01 + 100 * 0.50) / 1e6.
    assert warm["mean_cost_per_turn"] == pytest.approx(0.000069)
    assert cold["mean_cost_per_turn"] == pytest.approx(0.00015)
    assert warm["mean_uncached_cost_per_turn"] == pytest.approx(0.00015)
    assert cold["mean_uncached_cost_per_turn"] == pytest.approx(0.00015)

    baseline = report.baseline_data(warm, {"Date": "d", "Git commit": "c"})
    gates = {g["gate"]: g["result"] for g in report.check_gates(cold, baseline)}
    assert gates["Mean uncached cost of a turn"] == report.PASS
    assert "Mean cost of a turn" not in gates


def test_report_lists_failed_and_invalid_item_runs():
    rows = [make_row("a", 1, passed=False), make_row("b", 1, invalid="APIError: down")]
    metrics = report.compute_metrics(rows)
    facts = {
        "Suite": "e2e",
        "Date": "2026-12-12 12:00 UTC",
        "Langfuse experiment": "n/a",
    }

    text = report.render(
        facts=facts,
        metrics=metrics,
        gates=report.check_gates(metrics, None),
        rows=rows,
        baseline=None,
        missing_web=["s4-web-item"],
    )

    assert "| a | 1 | S1 | no_preamble | Starts with: Here | n/a |" in text
    assert "| b | 1 | APIError: down | n/a |" in text
    assert "no recorded results exist for them: s4-web-item" in text
    assert "No baseline exists." in text


class FakeLangfuse:
    def __init__(self, existing: list[Any] | None) -> None:
        self.existing = existing
        self.created: list[str] = []
        self.items: dict[str, dict[str, Any]] = {}

    def get_dataset(self, name: str) -> Any:
        if self.existing is None:
            raise NotFoundError(body=None)
        return SimpleNamespace(items=self.existing)

    def create_dataset(self, *, name: str, **_: Any) -> None:
        self.created.append(name)

    def create_dataset_item(self, *, id: str, **fields: Any) -> None:
        self.items[id] = fields


def test_sync_uploads_reviewed_items_and_archives_the_rest(monkeypatch):
    items = [
        {
            "input": ["q"],
            "expected_output": {},
            "metadata": {"item_id": "a", "reviewer": "Owner"},
        },
        {
            "input": ["q"],
            "expected_output": {},
            "metadata": {"item_id": "b", "reviewer": None},
        },
    ]
    monkeypatch.setattr(sync_datasets, "load_items", lambda suite, ids: (None, items))
    gone = SimpleNamespace(
        id="e2e-old", status="ACTIVE", input=["q"], expected_output={}, metadata={}
    )
    client = FakeLangfuse(existing=[gone])

    summary = sync_datasets.sync_suite(client, "e2e")

    assert (
        summary
        == "rag-researcher/e2e: 1 items uploaded, 1 items archived, 1 draft items skipped."
    )
    assert client.items["e2e-a"]["status"] == DatasetStatus.ACTIVE
    assert client.items["e2e-old"]["status"] == DatasetStatus.ARCHIVED
    assert "e2e-b" not in client.items


def test_sync_creates_a_missing_dataset(monkeypatch):
    monkeypatch.setattr(sync_datasets, "load_items", lambda suite, ids: (None, []))
    client = FakeLangfuse(existing=None)
    sync_datasets.sync_suite(client, "e2e")
    assert client.created == ["rag-researcher/e2e"]


def test_each_dataset_file_loads_with_unique_ids():
    for path in (run.EVALS_DIR / "datasets").glob("*.json"):
        _, items = run.load_items(path.stem, None)
        ids = [item["metadata"]["item_id"] for item in items]
        assert ids and len(ids) == len(set(ids)), path.name
        assert all(item["input"] and item["expected_output"] for item in items)
