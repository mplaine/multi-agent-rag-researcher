"""The router selects the route of each user turn.

Jev, the System One model of TypeSafe, answers yes/no questions about the turn.
The code turns the answers into a route. All the question texts and the thresholds are in this file.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from langfuse import get_client, observe
from typesafe_sdk import (
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    NoulCriteria,
    TypeSafeClient,
)

from rag_researcher.evidence import ResearchEvidencePack

JEV_MODEL = "jev-1.14.0"
# A probability of YES or more is a yes. A probability of NO or less is a no.
YES = 0.7
NO = 0.3

Route = Literal["social", "out_of_scope", "reuse_cached_evidence", "retrieve"]

TURN_QUESTIONS = {
    "asks_for_facts": Noul(
        instructions="Does `message` ask for facts that documents or web sources can give?",
        criteria=NoulCriteria(
            true=(
                "The message asks about a named topic, concept, model, paper, product, "
                "company, person or event, or it asks for a web search."
            ),
            false=(
                "The message is small talk, or it asks for code, a calculation, "
                "a translation, a poem, an email or another task that needs no sources."
            ),
        ),
    ),
    "is_small_talk": Noul(
        instructions=(
            "Is `message` only small talk, such as a greeting, thanks, "
            "an acknowledgement or a goodbye?"
        ),
    ),
    "small_talk_kind": Choice(
        instructions="Which kind of small talk is `message`?",
        criteria={
            "greeting": "The user says hello or asks how the assistant is.",
            "thanks": "The user thanks the assistant.",
            "goodbye": "The user ends the conversation.",
            "acknowledgement": "The user says ok, great or another short reply.",
        },
    ),
}
# The code asks this question only when a previous message exists.
FOLLOW_UP_QUESTIONS = {
    "reworks_previous_answer": Noul(
        instructions=(
            "Does `message` ask to summarize, shorten, explain or reformat "
            "the answer to `previous_message`?"
        ),
    ),
}
# The code asks these questions only when cached evidence exists.
CACHE_QUESTIONS = {
    "cached_evidence_answers": Noul(
        instructions="Does `cached_evidence.summary` contain the facts that `message` asks for?",
    ),
    "asks_for_new_search": Noul(
        instructions="Does `message` ask for a new search, more recent information or more sources?",
    ),
}

SMALL_TALK_REPLIES = {
    "greeting": "Hello! What would you like me to research in the documents or on the web?",
    "thanks": "You're welcome!",
    "goodbye": "Goodbye!",
    "acknowledgement": "Okay. Ask me a question about the documents or the web at any time.",
}


@dataclass
class Routing:
    """The route of one turn and the answers that selected it."""

    route: Route
    small_talk_kind: str
    answers: dict[str, Any]


@lru_cache(maxsize=1)
def get_client_for_jev() -> TypeSafeClient:
    # The client reads TYPESAFE_API_KEY from the environment.
    return TypeSafeClient(model=JEV_MODEL, timeout=10)


def build_state(
    message: str,
    previous_message: str,
    cached_query: str,
    cached_evidence: ResearchEvidencePack | None,
) -> dict[str, Any]:
    """Return the state that Jev reads. The state has no empty field, because an empty field can change an answer."""
    state: dict[str, Any] = {"message": message}
    if previous_message:
        state["previous_message"] = previous_message
    if cached_evidence:
        state["cached_evidence"] = {
            "question": cached_query,
            "summary": cached_evidence.summary,
        }
    return state


def decide(answers: dict[str, Any], *, has_cached_evidence: bool) -> Route:
    """Return the route for the answers of Jev."""
    asks_for_facts = answers["asks_for_facts"]
    if asks_for_facts < YES and answers["is_small_talk"] >= YES:
        return "social"
    # A request to rework the previous answer is research about the same evidence.
    reworks_previous_answer = answers.get("reworks_previous_answer", 0.0) >= YES
    # An unclear request goes to research. A refusal of a real question costs more than a search.
    if asks_for_facts <= NO and not reworks_previous_answer:
        return "out_of_scope"
    if (
        has_cached_evidence
        and answers["cached_evidence_answers"] >= YES
        and answers["asks_for_new_search"] < YES
    ):
        return "reuse_cached_evidence"
    return "retrieve"


@observe(
    name="route-turn", as_type="generation", capture_input=False, capture_output=False
)
def route_turn(
    message: str,
    *,
    previous_message: str,
    cached_query: str,
    cached_evidence: ResearchEvidencePack | None,
) -> Routing:
    """Ask Jev about the turn and return its route. An API error goes to the caller."""
    state = build_state(message, previous_message, cached_query, cached_evidence)
    questions = (
        TURN_QUESTIONS
        | (FOLLOW_UP_QUESTIONS if previous_message else {})
        | (CACHE_QUESTIONS if cached_evidence else {})
    )
    response = get_client_for_jev().system_one(state=state, questions=questions)
    # The router asks only Noul and Choice questions.
    answers: dict[str, Any] = {}
    for key, answer in response.answers.items():
        if isinstance(answer, NoulAnswer):
            answers[key] = answer.noul
        elif isinstance(answer, ChoiceAnswer):
            answers[key] = answer.choice
    routing = Routing(
        route=decide(answers, has_cached_evidence=cached_evidence is not None),
        small_talk_kind=answers["small_talk_kind"],
        answers=answers,
    )
    get_client().update_current_generation(
        model=response.model,
        input=state,
        output={"route": routing.route, **answers},
        usage_details={
            "input": response.usage.input_tokens or 0,
            "output": response.usage.output_tokens or 0,
        },
    )
    return routing
