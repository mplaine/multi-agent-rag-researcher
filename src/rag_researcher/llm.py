import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
    before_model,
    wrap_model_call,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import BaseTool
from langfuse.langchain import CallbackHandler

from rag_researcher.config import LLM_MODEL, REASONING_EFFORT

# The model sometimes wraps citations in its private markup. An example is
# "\ue200cite\ue202[A.pdf p.3]\ue202[Title](https://a.example)\ue201".
# The app shows plain text, so the code keeps the citations and removes the markup.
PRIVATE_MARKUP = re.compile("\ue200[^\ue201\ue202]*\ue202([^\ue201]*)\ue201")
PRIVATE_MARKS = re.compile("[\ue200-\ue202]")


def strip_private_markup(text: str) -> str:
    """Replace each block of private markup with its citations, separated by spaces."""
    text = PRIVATE_MARKUP.sub(lambda block: block[1].replace("\ue202", " "), text)
    return PRIVATE_MARKS.sub("", text)


# Create the chat model on first use. The provider reads its API key from the environment.
@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    if LLM_MODEL.startswith("openai:"):
        # The reasoning summary shows in the trace why the model chose a tool.
        # Only OpenAI models take these reasoning settings.
        return init_chat_model(
            LLM_MODEL, reasoning={"effort": REASONING_EFFORT, "summary": "auto"}
        )
    return init_chat_model(LLM_MODEL)


# OpenAI models ask for one tool call in each request. Other providers, such as Ollama,
# can reject the parallel_tool_calls setting, so they do not get it.
@wrap_model_call
def one_tool_call_at_a_time(
    request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    return handler(
        request.override(
            model_settings={**request.model_settings, "parallel_tool_calls": False}
        )
    )


def run_agent(
    *,
    name: str,
    model_call_name: str,
    system_prompt: str,
    input_text: str,
    tools: Sequence[BaseTool] = (),
    max_model_calls: int | None = None,
    stop_when: Callable[[], bool] | None = None,
) -> str | None:
    """Run one agent on one user message and return the text reply of the model.

    The agent calls its tools until the model replies with text.
    Langfuse shows each model request of the agent with the name model_call_name.
    If the caller gives max_model_calls, the agent sends that number of model requests or fewer.
    If the model still calls tools in the last request, the tools run and the function returns None.

    If the caller gives stop_when, the agent checks it before each model request.
    When stop_when returns True, the agent sends no more requests and the function returns None.
    """
    middleware: list[AgentMiddleware[Any, Any, Any]] = []
    if tools and LLM_MODEL.startswith("openai:"):
        middleware.append(one_tool_call_at_a_time)
    if stop_when:

        @before_model(can_jump_to=["end"])
        def end_when_done(state: AgentState, runtime: Any) -> dict[str, Any] | None:
            return {"jump_to": "end"} if stop_when() else None

        middleware.append(end_when_done)
    if max_model_calls:
        middleware.append(
            ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="error")
        )
    agent = create_agent(
        get_chat_model().model_copy(update={"name": model_call_name}),
        tools=list(tools),
        system_prompt=system_prompt,
        middleware=middleware,
        name=name,
    )
    # Langfuse records the agent steps, the model calls and the tool calls in the current trace.
    # The orchestrator tools change one shared state, so the tool calls run one after another.
    # An agent that runs in a tool of another agent gets these settings from that agent.
    config: RunnableConfig = (
        {}
        if var_child_runnable_config.get()
        else {"callbacks": [CallbackHandler()], "max_concurrency": 1}
    )
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": input_text}]}, config=config
        )
    except ModelCallLimitExceededError:
        return None
    # After stop_when ends the run, the last message is a tool output and not a model reply.
    last_message = result["messages"][-1]
    if not isinstance(last_message, AIMessage):
        return None
    return strip_private_markup(last_message.text)
