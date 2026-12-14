import time
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from rag_researcher import llm


class FakeChatModel(GenericFakeChatModel):
    """Return prepared replies and record each request."""

    requests: list[list[BaseMessage]] = Field(default_factory=list)
    request_names: list[str | None] = Field(default_factory=list)
    bind_kwargs: dict[str, Any] = Field(default_factory=dict)

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        self.bind_kwargs.update(kwargs)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(messages)
        self.request_names.append(self.name)
        return super()._generate(messages, stop, run_manager, **kwargs)


def tool_call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}]
    )


@pytest.fixture
def use_model(monkeypatch):
    """Replace the chat model with a fake model that gives these replies."""

    def install(*replies: AIMessage) -> FakeChatModel:
        model = FakeChatModel(messages=iter(replies))
        monkeypatch.setattr(llm, "get_chat_model", lambda: model)
        return model

    return install


received: list[str] = []


@tool
def search(query: str) -> str:
    """Search for the query.

    Args:
        query: The search text.
    """
    received.append(query)
    return "search output"


@pytest.fixture(autouse=True)
def clear_received():
    received.clear()


def run(**overrides: Any) -> str | None:
    kwargs: dict[str, Any] = dict(
        name="test-agent",
        model_call_name="test-step",
        system_prompt="Use the tools.",
        input_text="question",
    )
    return llm.run_agent(**(kwargs | overrides))


def test_text_reply_ends_the_run(use_model):
    model = use_model(AIMessage(content="answer"))

    assert run() == "answer"
    assert len(model.requests) == 1
    assert model.requests[0][-1].content == "question"
    # Langfuse names the model call with the name of the model.
    assert model.request_names == ["test-step"]


def test_reply_keeps_the_citations_and_loses_the_private_markup(use_model):
    # The markup comes from a real draft of the writer in the e2e run of 2026-12-13.
    reply = (
        "MIT License. \ue200cite\ue202[DeepSeek-V3.2.pdf p.3]\ue202"
        "[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)\ue201"
    )
    use_model(AIMessage(content=reply))

    assert run() == (
        "MIT License. [DeepSeek-V3.2.pdf p.3] "
        "[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)"
    )
    assert llm.strip_private_markup("A \ue200 B\ue201.") == "A  B."


def test_tool_output_goes_back_to_the_model(use_model):
    model = use_model(tool_call("search", {"query": "gemma"}), AIMessage("answer"))

    assert run(tools=[search]) == "answer"
    assert received == ["gemma"]
    # The second request holds the full conversation and ends with the tool output.
    second_request = model.requests[1]
    assert second_request[1].content == "question"
    assert isinstance(second_request[-1], ToolMessage)
    assert second_request[-1].content == "search output"


def test_openai_model_asks_for_one_tool_call_at_a_time(use_model):
    model = use_model(AIMessage("answer"))

    run(tools=[search])

    assert model.bind_kwargs["parallel_tool_calls"] is False


def test_other_providers_run_parallel_tool_calls_one_after_another(
    use_model, monkeypatch
):
    monkeypatch.setattr(llm, "LLM_MODEL", "ollama:llama3.1")
    calls = [{"name": "slow", "args": {"label": x}, "id": x} for x in ("a", "b")]
    model = use_model(AIMessage(content="", tool_calls=calls), AIMessage("answer"))
    events: list[str] = []

    @tool
    def slow(label: str) -> str:
        """Record when the call starts and ends.

        Args:
            label: The name of the call.
        """
        events.append(f"start {label}")
        time.sleep(0.05)
        events.append(f"end {label}")
        return label

    assert run(tools=[slow]) == "answer"
    # Ollama rejects the parallel_tool_calls setting, so the agent does not send it.
    assert "parallel_tool_calls" not in model.bind_kwargs
    assert events == ["start a", "end a", "start b", "end b"]


def test_run_returns_none_when_the_model_keeps_calling_tools(use_model):
    model = use_model(*[tool_call("search", {"query": "q"}) for _ in range(10)])

    assert run(tools=[search], max_model_calls=2) is None
    # The tools of the last request run, and no request follows them.
    assert len(model.requests) == 2
    assert received == ["q", "q"]


def test_stop_when_ends_the_run_before_the_next_request(use_model):
    model = use_model(tool_call("search", {"query": "q"}), AIMessage("answer"))

    assert run(tools=[search], stop_when=lambda: bool(received)) is None
    # The tool runs, and no request follows it.
    assert len(model.requests) == 1
    assert received == ["q"]
