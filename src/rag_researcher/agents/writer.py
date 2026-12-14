from rag_researcher.llm import run_agent

"""
Writer Agent 
=====================================================================================
It used by the Orchestrator to write a report on the retrieved information
from the retriever agent.
Main role is to draft a clear, grounded response from the evidence it receives.
"""


def writer_agent(user_query: str, evidence_text: str, verbose: bool = False) -> str:
    if verbose:
        print("[Writer Agent] Writing report...")

    instructions = """
        Answer the user using only the evidence.
        Start with the answer.
        Be clear, complete, and concise.
        Include the key supporting details needed to fully answer the question.
        When the evidence supports it, include the most important comparisons, caveats, or specific facts rather than giving a minimal summary.
        For judgments, comparisons, recommendations, or conclusions state the best-supported conclusion clearly.
        For short follow-ups, answer briefly and directly.
        Do not add unsupported facts.
        Take each fact from the Document evidence and the Web evidence. The retrieval summary is not a source.
        Give each value for the items that the evidence gives it for, such as each model size.
        If the sources disagree about a fact, say that they disagree.
        Give the value of each source, also when one source seems more reliable.
        Cite each value with the exact citation field of its source.
        Use the exact citation field from Document evidence for PDF citations.
        If web evidence is present, synthesize it into a concise, self-contained answer and include explicit web citations with the exact title and exact URL from Web evidence.
        For web citations, use the exact citation field from Web evidence. It is a Markdown link.
        Do not omit web source URLs when web evidence is used.
        If the evidence is weak or incomplete, say so.
        Do not end with a question, a suggestion for the user to ask a follow-up, or an offer for more help.
        """

    # Pass the user query together with the retrieval context for drafting.
    input_text = f"User query: {user_query}\n\nEvidence:\n{evidence_text}"

    return (
        run_agent(
            name="writer-agent",
            model_call_name="draft-report",
            system_prompt=instructions,
            input_text=input_text,
        )
        or ""
    )
