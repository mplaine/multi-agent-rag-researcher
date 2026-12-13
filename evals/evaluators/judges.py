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


GROUNDED = """\
You check that an answer to a research question has support in its evidence.

The evidence has a retrieval summary, document evidence and web evidence.
Use only the document evidence and the web evidence as sources. The retrieval summary is not a source.

The answer passes when each factual claim of the answer has support in the sources.
A claim has support when a source states it, or when it follows directly from what the sources state.
Different words or units with the same meaning have support.
A claim can say that the sources do not give a value. That claim has support when no source gives the value.
A claim that two sources disagree has support when the sources give different values.
A claim that is true but that no source states has no support.
A claim that a source states a value has no support when no source gives that value.
A statement about one model, version or checkpoint gives no support to a claim about another one.

Do not judge the citations, the style or the length of the answer.
A sentence without a factual claim, such as a transition, does not make the answer fail.
Write the reason in one sentence. If the answer fails, name the first claim that has no support."""


def grounded(*, answer: str, evidence: str) -> tuple[Verdict, dict[str, int]]:
    """Judge if the document evidence and the web evidence support each factual claim of the answer."""
    content = f"<evidence>\n{evidence}\n</evidence>\n\n<answer>\n{answer}\n</answer>"
    return run_judge(GROUNDED, content)


def grounded_on_pack(
    *, answer: str, evidence_pack: str
) -> tuple[Verdict, dict[str, int]]:
    """Judge an answer on a frozen evidence pack. A calibration item names the pack, not its long text."""
    from evals.writer import load_evidence

    return grounded(answer=answer, evidence=load_evidence(evidence_pack).formatted())


# A calibration item gives the keyword arguments of its judge as its input.
JUDGES: dict[str, Callable[..., tuple[Verdict, dict[str, int]]]] = {
    "answer_correct": answer_correct,
    "grounded": grounded_on_pack,
}


def last_turn(output: Any) -> dict[str, Any] | None:
    """Return the last turn of a valid item run, or None."""
    if not isinstance(output, dict) or output.get("invalid") or not output["turns"]:
        return None
    return output["turns"][-1]


def judge_score(
    name: str, judge: Callable[..., tuple[Verdict, dict[str, int]]], **inputs: Any
) -> Evaluation:
    """Run a judge, and make its Langfuse score."""
    try:
        verdict, usage = judge(**inputs)
    # The Langfuse SDK logs and drops the error of an evaluator, so the judge returns it as a score.
    except Exception as error:
        return Evaluation(
            name=JUDGE_ERROR,
            value=f"{name}: {type(error).__name__}: {error}"[:500],
            data_type="CATEGORICAL",
        )
    return Evaluation(
        name=name,
        value=1 if verdict.passed else 0,
        comment=verdict.reason,
        data_type="BOOLEAN",
        metadata={"model": JUDGE_MODEL, "usage": usage},
    )


# ponytail: the judges read only the last turn. An earlier turn of a multi-turn item gets no judge score.
def answer_correct_evaluator(
    *, output: Any, expected_output: Any, **_: Any
) -> Evaluation | list[Evaluation]:
    """Make a Langfuse score from the answer_correct judge on the last turn of a valid item run."""
    turn = last_turn(output)
    key_facts = (expected_output or {}).get("key_facts")
    # A social turn and an out-of-scope turn have no key facts.
    if turn is None or not key_facts:
        return []
    return judge_score(
        "answer_correct",
        answer_correct,
        query=turn["query"],
        answer=turn["answer"],
        key_facts=key_facts,
    )


def grounded_evaluator(*, output: Any, **_: Any) -> Evaluation | list[Evaluation]:
    """Make a Langfuse score from the grounded judge on the last turn of a valid item run."""
    turn = last_turn(output)
    # A social turn and an out-of-scope turn have no evidence.
    if turn is None or not turn.get("evidence"):
        return []
    return judge_score(
        "grounded", grounded, answer=turn["answer"], evidence=turn["evidence"]
    )
