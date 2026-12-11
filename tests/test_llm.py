import json
from types import SimpleNamespace
from typing import Any

import pytest

from rag_researcher import llm


def text_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(output=[], output_text=text)


def tool_response(
    name: str, arguments: dict, call_id: str = "call_1"
) -> SimpleNamespace:
    call = SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )
    return SimpleNamespace(output=[call], output_text="")


@pytest.fixture
def fake_model(monkeypatch):
    """Replace the OpenAI call with a list of prepared responses."""
    calls: list[dict] = []
    responses: list[SimpleNamespace] = []

    def run_model(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(llm, "run_model", run_model)
    return SimpleNamespace(calls=calls, responses=responses)


def run_loop(**overrides: Any) -> str | None:
    kwargs: dict[str, Any] = dict(
        name="test-loop",
        instructions="Use the tools.",
        input_data="question",
        tools=[],
        handlers={},
        max_rounds=3,
    )
    return llm.run_tool_loop(**(kwargs | overrides))


def test_text_reply_ends_the_loop(fake_model):
    fake_model.responses.append(text_response("answer"))

    assert run_loop() == "answer"
    assert len(fake_model.calls) == 1
    assert fake_model.calls[0]["input_data"] == [
        {"role": "user", "content": "question"}
    ]


def test_tool_output_goes_back_to_the_model(fake_model):
    fake_model.responses.extend(
        [tool_response("search", {"query": "gemma"}), text_response("answer")]
    )
    received: list[dict] = []

    def search(args: dict) -> str:
        received.append(args)
        return "search output"

    assert run_loop(handlers={"search": search}) == "answer"
    assert received == [{"query": "gemma"}]
    # The second request repeats the full conversation.
    second_input = fake_model.calls[1]["input_data"]
    assert len(second_input) == 3
    assert second_input[0] == {"role": "user", "content": "question"}
    assert second_input[2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "search output",
    }


def test_unknown_tool_gets_an_error_output(fake_model):
    fake_model.responses.extend([tool_response("missing", {}), text_response("answer")])

    assert run_loop() == "answer"
    assert fake_model.calls[1]["input_data"][-1]["output"] == "Unknown tool name."


def test_status_message_follows_the_tool_outputs(fake_model):
    fake_model.responses.extend([tool_response("search", {}), text_response("done")])

    run_loop(handlers={"search": lambda args: "out"}, status_message=lambda: "status")

    assert fake_model.calls[1]["input_data"][-1] == {
        "type": "message",
        "role": "user",
        "content": "status",
    }


def test_loop_returns_none_when_the_model_keeps_calling_tools(fake_model):
    fake_model.responses.extend(tool_response("search", {}) for _ in range(10))
    tool_calls: list[dict] = []

    result = run_loop(
        handlers={"search": lambda args: tool_calls.append(args) or "out"},
        max_rounds=2,
    )

    assert result is None
    assert len(tool_calls) == 2
    # The loop sends no request after the last round, because it cannot use the reply.
    assert len(fake_model.calls) == 2
