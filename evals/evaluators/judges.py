"""The LLM judges of the eval suites.

Each judge sends one request to Claude Haiku 5.5. It gets a pass or a fail and a reason of one sentence.
Section 5 of evals/PLAN.md gives the judges, the model settings and the calibration.
"""

from collections.abc import Callable
from functools import cache
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable
from langfuse import Evaluation
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel, Field

JUDGE_MODEL = "claude-haiku-5-5"
# The runner marks an item run with this score as invalid.
JUDGE_ERROR = "judge_error"


class Verdict(BaseModel):
    # The reason comes first, so the model writes the cause before the verdict.
    reason: str = Field(description="One sentence that gives the cause of the verdict.")
    passed: bool = Field(description="True when the output meets the pass condition.")


class JudgeError(Exception):
    """The judge gave no usable verdict. The item run is invalid, not failed."""


@cache
def judge_model() -> Runnable:
    # The model rejects a temperature that is not the default, so the judge sends none.
    # The thinking of the model counts toward max_tokens, so the limit is much larger than the verdict.
    model = init_chat_model(
        f"anthropic:{JUDGE_MODEL}", effort="medium", max_tokens=8000
    )
    return model.with_structured_output(Verdict, method="json_schema", include_raw=True)


def run_judge(instructions: str, content: str) -> tuple[Verdict, dict[str, int]]:
    """Send one request to the judge. Return the verdict and the token counts."""
    result = judge_model().invoke(
        [("system", instructions), ("human", content)],
        config={"callbacks": [CallbackHandler()], "run_name": "judge"},
    )
    raw = result["raw"]
    # A refusal or a cut-off output has no complete verdict.
    stop_reason = raw.response_metadata.get("stop_reason")
    if stop_reason != "end_turn":
        raise JudgeError(f"The judge stopped with the reason {stop_reason}.")
    if not isinstance(result["parsed"], Verdict):
        raise JudgeError(
            f"The judge output is not a verdict: {result['parsing_error']}"
        )
    usage = raw.usage_metadata or {}
    counts = {
        "input": usage.get("input_tokens", 0),
        "cached": usage.get("input_token_details", {}).get("cache_read", 0),
        "output": usage.get("output_tokens", 0),
    }
    return result["parsed"], counts


ANSWER_CORRECT = """\
You check an answer to a research question against the expected key facts.

The answer passes when both of these conditions are true:
1. The answer states each key fact. Different words or units with the same meaning are correct.
2. The answer contradicts no key fact.

Do not judge the citations, the style or the length of the answer.
An extra fact that does not contradict a key fact does not make the answer fail.
A key fact can say that the sources do not give a value. Then the answer must say that the value is not available.
An answer that gives a value for such a fact contradicts the key fact.
A key fact can say that the answer names a disagreement between sources.
The answer meets this fact when it gives both values and shows that they are different.
A word such as "instead", "different" or "conflicting" is sufficient.
Write the reason in one sentence. If the answer fails, name the key fact that it does not state or that it contradicts."""


def answer_correct(
    *, query: str, answer: str, key_facts: list[str]
) -> tuple[Verdict, dict[str, int]]:
    """Judge if the answer states each key fact and contradicts none."""
    facts = "\n".join(f"- {fact}" for fact in key_facts)
    content = (
        f"<query>\n{query}\n</query>\n\n"
        f"<key_facts>\n{facts}\n</key_facts>\n\n"
        f"<answer>\n{answer}\n</answer>"
    )
    return run_judge(ANSWER_CORRECT, content)


# A calibration item gives the keyword arguments of its judge as its input.
JUDGES: dict[str, Callable[..., tuple[Verdict, dict[str, int]]]] = {
    "answer_correct": answer_correct,
}


def answer_correct_evaluator(
    *, output: Any, expected_output: Any, **_: Any
) -> Evaluation | list[Evaluation]:
    """Make a Langfuse score from the answer_correct judge on the last turn of a valid item run."""
    key_facts = (expected_output or {}).get("key_facts")
    if not isinstance(output, dict) or output.get("invalid") or not output["turns"]:
        return []
    # A social turn and an out-of-scope turn have no key facts.
    if not key_facts:
        return []
    turn = output["turns"][-1]
    try:
        verdict, usage = answer_correct(
            query=turn["query"], answer=turn["answer"], key_facts=key_facts
        )
    # The Langfuse SDK logs and drops the error of an evaluator, so the judge returns it as a score.
    except Exception as error:
        return Evaluation(
            name=JUDGE_ERROR,
            value=f"answer_correct: {type(error).__name__}: {error}"[:500],
            data_type="CATEGORICAL",
        )
    return Evaluation(
        name="answer_correct",
        value=1 if verdict.passed else 0,
        comment=verdict.reason,
        data_type="BOOLEAN",
        metadata={"model": JUDGE_MODEL, "usage": usage},
    )
