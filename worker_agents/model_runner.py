import os
from functools import lru_cache
from typing import Any

from openai import OpenAI


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


""" helper function to be used by the agents to run the LLM """


def run_model(
    *,
    instructions: str,
    input_data: Any,
    tools: list[dict[str, Any]] | None = None,
    previous_response_id: str | None = None,
    model: str,
    reasoning_effort: str | None = None,
    text_format: Any = None,
):
    client = get_openai_client()
    request: dict[str, Any] = dict(
        model=model,
        instructions=instructions,
        input=input_data,
        tools=tools or [],
        tool_choice="auto",
        previous_response_id=previous_response_id,
        parallel_tool_calls=False,
    )
    if reasoning_effort:
        request["reasoning"] = {"effort": reasoning_effort}
    if text_format is not None:
        return client.responses.parse(**request, text_format=text_format)
    return client.responses.create(**request)
