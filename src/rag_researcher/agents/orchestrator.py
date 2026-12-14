from dataclasses import dataclass, field

from langfuse import get_client, observe, propagate_attributes

from rag_researcher.agents.retriever import retriever_agent
from rag_researcher.agents.verifier import verifier_agent
from rag_researcher.agents.writer import writer_agent
from rag_researcher.evidence import ResearchEvidencePack
from rag_researcher.memory import (
    get_session_context,
    save_evidence,
    save_last_user_query,
)
from rag_researcher.router import SMALL_TALK_REPLIES, route_turn

"""
Orchestrator
=====================================================================================
The router selects the route of each user turn. See rag_researcher/router.py.
A social turn gets a fixed short reply, and an out-of-scope turn gets the fixed refusal.
A research turn uses the cached evidence again or gets new evidence from the retriever agent.
Then the writer agent writes the report, and the verifier agent checks it against the evidence.
The code runs these steps in a fixed order, so no model plans the steps.
"""

# The fixed replies. The evals compare the answers with these strings.
OUT_OF_SCOPE_REPLY = "I'm a research assistant focused on answering questions about the active documents and on researching the web when needed."
NO_EVIDENCE_REPLY = "I couldn't find enough evidence to answer that."

# The step names. The first_tool labels of the eval datasets use the same names.
REUSE_STEP = "reuse_cached_evidence"
RETRIEVER_STEP = "call_retriever_agent"
WRITER_STEP = "call_writer_agent"
VERIFIER_STEP = "call_verifier_agent"


@dataclass
class OrchestratorState:
    """The state of one orchestrator turn."""

    session_id: str
    collection_name: str
    user_query: str
    last_user_query: str
    cached_query: str
    cached_evidence: ResearchEvidencePack | None
    route: str = ""
    # The steps that ran, in their order. The evals read them.
    steps: list[str] = field(default_factory=list)
    evidence: ResearchEvidencePack | None = None
    written_draft: str = ""
    verification: str = ""
    final_answer: str = ""


def gather_evidence(state: OrchestratorState, *, verbose: bool) -> None:
    """Activate the cached evidence or the evidence of a new retrieval."""
    if state.route == REUSE_STEP:
        if verbose:
            print("[ORCHESTRATOR] Reusing cached evidence.")
        state.steps.append(REUSE_STEP)
        state.evidence = state.cached_evidence
        return
    if verbose:
        print("[ORCHESTRATOR] Initializing Retriever Agent...")
    state.steps.append(RETRIEVER_STEP)
    # The retriever makes a follow-up question self-contained with the last user query.
    evidence_pack = retriever_agent(
        state.user_query,
        collection_name=state.collection_name,
        last_user_query=state.last_user_query,
        verbose=verbose,
    )
    if evidence_pack.has_evidence:
        state.evidence = evidence_pack
        save_evidence(state.session_id, state.user_query, evidence_pack)
    else:
        state.final_answer = evidence_pack.summary or NO_EVIDENCE_REPLY


def write_and_verify(
    state: OrchestratorState, evidence: ResearchEvidencePack, *, verbose: bool
) -> str:
    """Write the report from the evidence, verify it and return the verified report."""
    if verbose:
        print("[ORCHESTRATOR] Initializing Writer Agent...")
    state.steps.append(WRITER_STEP)
    state.written_draft = writer_agent(
        user_query=state.user_query,
        evidence_text=evidence.formatted(),
        verbose=verbose,
    )
    if verbose:
        print("[ORCHESTRATOR] Initializing Verifier Agent...")
    state.steps.append(VERIFIER_STEP)
    report = verifier_agent(
        user_query=state.user_query,
        written_draft=state.written_draft,
        evidence_text=evidence.formatted(),
        verbose=verbose,
    )
    # The prompts cannot stop a made-up URL, so the code removes each link that is not a web result.
    state.verification = evidence.unlink_unknown_urls(report)
    return state.verification


def run_orchestration(state: OrchestratorState, *, verbose: bool) -> str:
    """Route the turn, run its steps and return the answer."""
    routing = route_turn(
        state.user_query,
        previous_message=state.last_user_query,
        cached_query=state.cached_query,
        cached_evidence=state.cached_evidence,
    )
    state.route = routing.route
    if verbose:
        print(f"[ORCHESTRATOR] Route: {routing.route}")
    if routing.route == "social":
        return SMALL_TALK_REPLIES[routing.small_talk_kind]
    if routing.route == "out_of_scope":
        return OUT_OF_SCOPE_REPLY
    gather_evidence(state, verbose=verbose)
    if state.evidence is None:
        return state.final_answer
    return write_and_verify(state, state.evidence, verbose=verbose)


# Each call is one Langfuse trace. The session id groups the traces of one chat.
@observe(
    name="answer-query", as_type="agent", capture_input=False, capture_output=False
)
def orchestrator_agent(
    user_query: str,
    *,
    collection_name: str,
    session_id: str = "default",
    verbose: bool = True,
) -> OrchestratorState:
    langfuse = get_client()
    langfuse.update_current_span(
        input=user_query, metadata={"collection_name": collection_name}
    )
    with propagate_attributes(session_id=session_id, trace_name="answer-query"):
        # Load session context for follow-up questions and cached evidence reuse.
        session_context = get_session_context(session_id)

        state = OrchestratorState(
            session_id=session_id,
            collection_name=collection_name,
            user_query=user_query,
            last_user_query=session_context.last_user_query,
            cached_query=session_context.cached_query,
            cached_evidence=session_context.cached_evidence,
        )
        state.final_answer = run_orchestration(state, verbose=verbose)
        save_last_user_query(session_id, user_query)

    langfuse.update_current_span(
        output=state.final_answer, metadata={"route": state.route}
    )
    return state
