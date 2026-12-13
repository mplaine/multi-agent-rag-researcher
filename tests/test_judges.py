from typing import Any

import pytest
from evals import calibrate
from evals.evaluators import judges
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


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
