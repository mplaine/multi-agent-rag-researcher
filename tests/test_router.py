from typing import Any

import pytest
from pydantic import ValidationError
from typesafe_sdk import SystemOneResponse, TypeSafeError

from rag_researcher import router
from rag_researcher.evidence import ResearchEvidencePack

PACK = ResearchEvidencePack(
    query="q", route_used="documents", summary="Gemma 3 has 128K tokens."
)


def answers(**values: float) -> dict[str, Any]:
    base = {
        "asks_for_facts": 0.9,
        "is_small_talk": 0.05,
        "reworks_previous_answer": 0.05,
        "cached_evidence_answers": 0.05,
        "asks_for_new_search": 0.05,
    }
    return base | values


@pytest.mark.parametrize(
    ("values", "has_cache", "route"),
    [
        ({"asks_for_facts": 0.05, "is_small_talk": 0.95}, False, "social"),
        # A thanks with a question is a question.
        ({"asks_for_facts": 0.95, "is_small_talk": 0.8}, False, "retrieve"),
        ({"asks_for_facts": 0.05}, False, "out_of_scope"),
        # An unclear request goes to research.
        ({"asks_for_facts": 0.5}, False, "retrieve"),
        ({"cached_evidence_answers": 0.9}, True, "reuse_cached_evidence"),
        (
            {"cached_evidence_answers": 0.9, "asks_for_new_search": 0.9},
            True,
            "retrieve",
        ),
        ({"cached_evidence_answers": 0.5}, True, "retrieve"),
        (
            {
                "asks_for_facts": 0.1,
                "reworks_previous_answer": 0.9,
                "cached_evidence_answers": 0.9,
            },
            True,
            "reuse_cached_evidence",
        ),
    ],
)
def test_decide_follows_the_table(values, has_cache, route):
    assert router.decide(answers(**values), has_cached_evidence=has_cache) == route


def test_state_has_no_empty_field():
    assert router.build_state("hi", "", "", None) == {"message": "hi"}
    assert router.build_state(
        "And 1B?", "What is Gemma 3?", "What is Gemma 3?", PACK
    ) == {
        "message": "And 1B?",
        "previous_message": "What is Gemma 3?",
        "cached_evidence": {"question": "What is Gemma 3?", "summary": PACK.summary},
    }


class FakeJev:
    """Record the questions and answer each Noul with 0.9 and each Choice with its first option."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    def system_one(self, *, state: Any, questions: dict[str, Any]) -> SystemOneResponse:
        self.questions = list(questions)
        return SystemOneResponse.model_validate(
            {
                "model": "jev-1.14.0",
                "usage": {"input_tokens": 100, "output_tokens": 10},
                "answers": {
                    key: {"type": "noul", "noul": 0.9}
                    if question.type == "noul"
                    else {
                        "type": "choice",
                        "choice": next(iter(question.criteria)),
                        "confidence": 1.0,
                        "probabilities": {next(iter(question.criteria)): 1.0},
                    }
                    for key, question in questions.items()
                },
            }
        )


def test_route_turn_asks_the_follow_up_and_cache_questions_only_when_needed(
    monkeypatch,
):
    jev = FakeJev()
    monkeypatch.setattr(router, "get_client_for_jev", lambda: jev)

    first = router.route_turn(
        "What is Gemma 3?", previous_message="", cached_query="", cached_evidence=None
    )
    assert jev.questions == list(router.TURN_QUESTIONS)
    assert first.route == "retrieve"

    follow_up = router.route_turn(
        "And 1B?",
        previous_message="What is Gemma 3?",
        cached_query="What is Gemma 3?",
        cached_evidence=PACK,
    )
    assert jev.questions == [
        *router.TURN_QUESTIONS,
        *router.FOLLOW_UP_QUESTIONS,
        *router.CACHE_QUESTIONS,
    ]
    # Each Noul answers 0.9, so the new-search question sends the turn to retrieval.
    assert follow_up.route == "retrieve"
    assert follow_up.small_talk_kind == "greeting"


def fail_jev() -> Any:
    raise TypeSafeError("No API key was provided.")


def test_the_llm_answers_the_same_questions_when_jev_fails(monkeypatch):
    requests: list[dict[str, Any]] = []
    llm_answers = {
        "asks_for_facts": False,
        "is_small_talk": True,
        "small_talk_kind": "thanks",
        "reworks_previous_answer": False,
        "cached_evidence_answers": True,
        "asks_for_new_search": False,
    }

    def fake_ask_model(*, name: str, schema: Any, prompt: str) -> Any:
        requests.append({"name": name, "schema": schema, "prompt": prompt})
        return schema(**llm_answers)

    monkeypatch.setattr(router, "get_client_for_jev", fail_jev)
    monkeypatch.setattr(router, "ask_model", fake_ask_model)

    routing = router.route_turn(
        "Thanks!",
        previous_message="What is Gemma 3?",
        cached_query="What is Gemma 3?",
        cached_evidence=PACK,
    )

    assert routing.route == "social"
    assert routing.small_talk_kind == "thanks"
    # A yes becomes 1.0 and a no becomes 0.0, so decide() reads the two kinds of answers in the same way.
    assert routing.answers["is_small_talk"] == 1.0
    assert routing.answers["asks_for_facts"] == 0.0
    [request] = requests
    assert request["name"] == "route-turn-fallback"
    # The prompt holds each question, the criteria and the state.
    questions = (
        router.TURN_QUESTIONS | router.FOLLOW_UP_QUESTIONS | router.CACHE_QUESTIONS
    )
    for question in questions.values():
        assert question.instructions in request["prompt"]
    assert "No: The message is small talk" in request["prompt"]
    assert "thanks: The user thanks the assistant." in request["prompt"]
    assert PACK.summary in request["prompt"]
    # The schema accepts only the options of the Choice question.
    with pytest.raises(ValidationError):
        request["schema"](**llm_answers | {"small_talk_kind": "farewell"})
