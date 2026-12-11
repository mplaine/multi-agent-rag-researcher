import json
from collections.abc import Callable
from functools import lru_cache
from typing import Any

# Langfuse patches the OpenAI SDK when this module loads.
import langfuse.openai  # noqa: F401
from openai import OpenAI

from rag_researcher.config import LLM_MODEL, REASONING_EFFORT

# A tool handler gets the parsed tool arguments and returns the tool output text.
ToolHandler = Callable[[dict[str, Any]], str]


# Langfuse records each call of this client as a generation in the current trace.
# Without Langfuse keys, the client works as the plain OpenAI client.
@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    return OpenAI()


# Send one request to the OpenAI Responses API.
def run_model(
    *,
    name: str,
    instructions: str,
    input_data: Any,
    tools: list[dict[str, Any]] | None = None,
    model: str = LLM_MODEL,
    reasoning_effort: str | None = REASONING_EFFORT,
    text_format: Any = None,
):
    client = get_openai_client()
    request: dict[str, Any] = dict(
        model=model,
        instructions=instructions,
        input=input_data,
        tools=tools or [],
        tool_choice="auto",
        parallel_tool_calls=False,
        # Langfuse uses this name for the generation. It is not sent to OpenAI.
        name=name,
    )
    if reasoning_effort:
        # The reasoning summary shows in the trace why the model chose a tool.
        request["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
    if text_format is not None:
        return client.responses.parse(**request, text_format=text_format)
    return client.responses.create(**request)


def run_tool_loop(
    *,
    name: str,
    instructions: str,
    input_data: str,
    tools: list[dict[str, Any]],
    handlers: dict[str, ToolHandler],
    max_rounds: int,
    status_message: Callable[[], str] | None = None,
) -> str | None:
    """Let the model call tools until it replies with text.

    Each round runs the requested tools and sends their outputs back to the model.
    If status_message is set, its text follows the tool outputs as a user message.
    Each request sends the full conversation, so each generation in the trace shows all that the model read.
    The function returns the text reply of the model.
    The function returns None if the model still calls tools after max_rounds rounds.
    """
    conversation: list[Any] = [{"role": "user", "content": input_data}]
    response = run_model(
        name=name, instructions=instructions, input_data=[*conversation], tools=tools
    )
    for _ in range(max_rounds):
        function_calls = [
            item for item in response.output if item.type == "function_call"
        ]
        if not function_calls:
            return response.output_text or ""

        # The output items include the reasoning items, which the model needs in the next round.
        conversation.extend(response.output)
        for call in function_calls:
            handler = handlers.get(call.name)
            output = (
                handler(json.loads(call.arguments)) if handler else "Unknown tool name."
            )
            conversation.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": output,
                }
            )
        if status_message:
            conversation.append(
                {"type": "message", "role": "user", "content": status_message()}
            )

        response = run_model(
            name=name,
            instructions=instructions,
            input_data=[*conversation],
            tools=tools,
        )
    return None
