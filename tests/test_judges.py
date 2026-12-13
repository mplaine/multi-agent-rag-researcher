from types import SimpleNamespace
from typing import Any

import pytest
from evals import calibrate, run
from evals.evaluators import judges
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langfuse import Evaluation


def fake_judge(monkeypatch, *, stop_reason="end_turn", parsed=True, seen=None):
    """Replace the judge model with a fake that gives one fixed reply."""

    def reply(messages: list[tuple[str, str]]) -> dict[str, Any]:
        if seen is not None:
            seen.extend(messages)
        raw = AIMessage(
            content="",
            response_metadata={"stop_reason": stop_reason},
            usage_metadata={
                "input_tokens": 700,
                "output_tokens": 60,
                "total_tokens": 760,
                "input_token_details": {"cache_read": 100},
            },
        )
        verdict = judges.Verdict(reason="Each key fact is there.", passed=True)
        return {
            "raw": raw,
            "parsed": verdict if parsed else None,
            "parsing_error": None if parsed else "Invalid JSON",
        }

    monkeypatch.setattr(judges, "judge_model", lambda: RunnableLambda(reply))


def test_the_judge_returns_the_verdict_and_the_token_counts(monkeypatch):
    seen: list[tuple[str, str]] = []
    fake_judge(monkeypatch, seen=seen)

    verdict, usage = judges.answer_correct(
        query="How long is the context?",
        answer="It is 128K tokens.",
        key_facts=["The context is 128K tokens."],
    )

    assert verdict.passed
    assert usage == {"input": 700, "cached": 100, "output": 60}
    system, human = seen
    assert system == ("system", judges.ANSWER_CORRECT)
    for text in ("How long is the context?", "- The context is 128K tokens.", "128K"):
        assert text in human[1]


def test_the_grounded_judge_reads_the_evidence_of_the_pack(monkeypatch):
    seen: list[tuple[str, str]] = []
    fake_judge(monkeypatch, seen=seen)
    verdict, _ = judges.JUDGES["grounded"](
        answer="Gemma 3 27B was trained on 14 trillion tokens.",
        evidence_pack="s2-gemma3-27b-training-tokens",
    )

    assert verdict.passed
    system, human = seen
    assert system == ("system", judges.GROUNDED)
    assert "Document evidence:" in human[1]
    assert human[1].endswith(
        "<answer>\nGemma 3 27B was trained on 14 trillion tokens.\n</answer>"
    )


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_a_cut_off_or_refused_verdict_is_a_judge_error(monkeypatch, stop_reason):
    fake_judge(monkeypatch, stop_reason=stop_reason)
    with pytest.raises(judges.JudgeError, match=stop_reason):
        judges.run_judge("instructions", "content")


def test_an_output_that_is_not_a_verdict_is_a_judge_error(monkeypatch):
    fake_judge(monkeypatch, parsed=False)
    with pytest.raises(judges.JudgeError, match="Invalid JSON"):
        judges.run_judge("instructions", "content")


def calibration_row(expected: bool, actual: bool | None, **overrides: Any) -> dict:
    row = {
        "item_id": f"item-{expected}-{actual}",
        "expected": expected,
        "actual": actual,
        "reason": "A reason.",
        "invalid": None,
        "usage": {"input": 1000, "cached": 0, "output": 100},
        "reviewed": True,
    }
    return row | overrides


def test_calibration_needs_the_agreement_in_each_class():
    rows = [calibration_row(True, True)] * 9 + [calibration_row(False, False)] * 4
    text, code = calibrate.summarize("answer_correct", judges.JUDGE_MODEL, rows)
    assert code == 0, text
    assert "Judge cost: $0.0019" in text  # 13 calls of $0.00015

    rows.append(calibration_row(False, True))
    text, code = calibrate.summarize("answer_correct", judges.JUDGE_MODEL, rows)
    assert code == 1
    assert "fail labels: 80% (4/5)" in text
    assert "MISMATCH item-False-True: label False, judge True." in text


def test_calibration_needs_reviewed_labels_and_valid_runs():
    rows = [calibration_row(True, True), calibration_row(False, False, reviewed=False)]
    text, code = calibrate.summarize("answer_correct", judges.JUDGE_MODEL, rows)
    assert code == 1
    assert "1 labels are not reviewed" in text

    rows = [calibration_row(True, None, invalid="The judge stopped.", usage=None)]
    _, code = calibrate.summarize("answer_correct", judges.JUDGE_MODEL, rows)
    assert code == 2


def run_output(**overrides: Any) -> dict[str, Any]:
    turn = {"query": "What is the context window of Gemma 3?", "answer": "128K."}
    return {"invalid": None, "turns": [turn]} | overrides


def test_the_evaluator_scores_the_last_turn_with_its_usage(monkeypatch):
    fake_judge(monkeypatch)
    result = judges.answer_correct_evaluator(
        output=run_output(), expected_output={"key_facts": ["128K tokens."]}
    )

    assert isinstance(result, Evaluation)
    assert (result.name, result.value) == ("answer_correct", 1)
    assert result.metadata == {
        "model": "claude-haiku-5-5",
        "usage": {"input": 700, "cached": 100, "output": 60},
    }


@pytest.mark.parametrize(
    ("output", "expected_output"),
    [
        (run_output(), {"class": "social"}),
        (run_output(invalid="The agent failed."), {"key_facts": ["128K tokens."]}),
        (run_output(turns=[]), {"key_facts": ["128K tokens."]}),
    ],
)
def test_the_evaluator_skips_an_item_with_no_answer_to_judge(output, expected_output):
    assert (
        judges.answer_correct_evaluator(output=output, expected_output=expected_output)
        == []
    )


EVIDENCE = {
    "query": "What is the context window of Gemma 3?",
    "route_used": "both",
    "summary": "The report gives 128K tokens.",
    "document_evidence": {
        "chunks": [
            {
                "citation": "[Report.pdf p.2]",
                "content": "Gemma 3 supports 128K tokens.",
            },
            {"citation": "[Report.pdf p.2]", "content": "The 1B model has 32K."},
            {"citation": "[Report.pdf p.9]", "content": "Unrelated text."},
        ]
    },
    "web_evidence": {
        "results": [
            {
                "url": "https://notes.example.com/gemma",
                "title": "Notes",
                "content": "Gemma 3 has a 128K window.",
                "raw_content": "Intro. Gemma 3 has a 128K window. End.",
            }
        ]
    },
}


def evidence_output(answer: str = "128K.") -> dict[str, Any]:
    output = run_output()
    output["turns"][-1] |= {"answer": answer, "evidence": EVIDENCE}
    return output


def test_the_grounded_evaluator_judges_the_answer_on_the_evidence_of_the_turn(
    monkeypatch,
):
    seen: list[tuple[str, str]] = []
    fake_judge(monkeypatch, seen=seen)
    result = judges.grounded_evaluator(output=evidence_output(), expected_output=None)

    assert isinstance(result, Evaluation)
    assert (result.name, result.value) == ("grounded", 1)
    _, human = seen
    assert human[1].startswith("<evidence>\nRetrieval summary:")
    assert '"Gemma 3 supports 128K tokens."' in human[1]


@pytest.mark.parametrize("evidence", ["", None])
def test_the_grounded_evaluator_skips_a_turn_without_evidence(evidence):
    output = run_output()
    if evidence is not None:
        output["turns"][-1]["evidence"] = evidence
    assert judges.grounded_evaluator(output=output, expected_output=None) == []


def test_the_citation_judge_reads_only_the_cited_sources():
    answer = (
        "Gemma 3 supports 128K tokens. [Report.pdf p.2] A web page agrees "
        "([Notes](https://notes.example.com/gemma/)). It also has 1M. [Report.pdf p.5]"
    )
    sources = judges.cited_sources(
        answer, judges.ResearchEvidencePack.model_validate(EVIDENCE)
    )

    assert sources == (
        '<source citation="[Report.pdf p.2]">\n'
        "Gemma 3 supports 128K tokens.\n\nThe 1B model has 32K.\n</source>\n\n"
        '<source citation="[Report.pdf p.5]">\n'
        f"{judges.NO_SOURCE}\n</source>\n\n"
        '<source citation="https://notes.example.com/gemma">\n'
        "Intro. Gemma 3 has a 128K window. End.\n</source>"
    )


def test_the_citation_evaluator_judges_an_answer_with_a_citation(monkeypatch):
    seen: list[tuple[str, str]] = []
    fake_judge(monkeypatch, seen=seen)
    result = judges.citation_supports_claim_evaluator(
        output=evidence_output("Gemma 3 supports 128K tokens. [Report.pdf p.2]"),
        expected_output=None,
    )

    assert isinstance(result, Evaluation)
    assert (result.name, result.value) == ("citation_supports_claim", 1)
    system, human = seen
    assert system == ("system", judges.CITATION_SUPPORTS_CLAIM)
    assert human[1].startswith('<sources>\n<source citation="[Report.pdf p.2]">')


def test_the_citation_evaluator_skips_an_answer_without_a_citation():
    assert (
        judges.citation_supports_claim_evaluator(
            output=evidence_output("128K."), expected_output=None
        )
        == []
    )


def test_a_judge_error_makes_the_item_run_invalid(monkeypatch):
    fake_judge(monkeypatch, stop_reason="max_tokens")
    error = judges.answer_correct_evaluator(
        output=run_output(), expected_output={"key_facts": ["128K tokens."]}
    )
    code_check = Evaluation(name="no_preamble", value=1)
    item_result = SimpleNamespace(
        item={"metadata": {"item_id": "s1", "scenario": "S1", "trial": 1}},
        output=run_output(),
        evaluations=[code_check, error],
    )
    row = run.item_row(item_result, None)

    assert row["invalid"] == (
        "The judge failed: answer_correct: JudgeError: "
        "The judge stopped with the reason max_tokens."
    )
    assert list(row["scores"]) == ["no_preamble"]
    assert row["judge_usage"] == []
