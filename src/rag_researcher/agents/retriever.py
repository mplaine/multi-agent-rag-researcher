import json
from typing import Any

from langfuse import get_client, observe

from rag_researcher.evidence import ResearchEvidencePack, infer_route_used
from rag_researcher.llm import run_tool_loop
from rag_researcher.retrieval import (
    get_indexed_document_catalog,
    similarity_search,
    web_search,
)

"""
Retriever Agent 
=====================================================================================
It used by the Orchestrator for information retrieval. 
It uses two tools: document retrieval and web search.

Given a query, it decides whether to retrieve evidence from the indexed PDFs,
search the web for up-to-date information or use both tools.

If local document evidence is weak or missing, it can fall back to web search
to gather broader context.
"""


# Retrieve relevant document evidence for a query.
@observe(name="search-documents", as_type="retriever", capture_input=False)
def retrieve_document(
    query: str,
    collection_name: str,
    per_doc_topk: int = 4,
    score_threshold: float | None = 0.2,
) -> dict[str, Any]:
    get_client().update_current_span(
        input=query, metadata={"collection_name": collection_name}
    )
    try:
        results = similarity_search(
            query=query,
            collection_name=collection_name,
            per_doc_topk=per_doc_topk,
            score_threshold=score_threshold,
        )
    except Exception as exc:
        return {
            "query": query,
            "summary": f"Document retrieval failed: {type(exc).__name__}",
            "chunks": [],
        }
    return {
        "query": query,
        "summary": (
            "Retrieved relevant evidence from the uploaded PDFs."
            if results
            else "No sufficiently relevant evidence was found in the uploaded PDFs."
        ),
        "chunks": [
            {
                "document_name": item["document_name"],
                "document_title": item.get("document_title") or item["document_name"],
                "page_number": int(item["page_number"]),
                "chunk_id": item["chunk_id"],
                "citation": item["citation"],
                "content": item["content"],
                "score": float(item["score"]),
            }
            for item in results
        ],
    }


# Guides the retriever agent on how to interact with the available tools
# (document retrieval and web search).
RETRIEVER_TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "retrieve_document",
        "description": (
            """Search the indexed PDF corpus and return the most relevant chunks with
            document names, titles, page numbers, exact citation strings, and
            scores. Preserve the returned document names, titles, page numbers, and
            citation strings because they are needed downstream for accurate PDF
            citations in the final answer. Prefer this when the query is plausibly
            covered by the uploaded PDFs, is closely related to the indexed document
            titles or topics, when the user explicitly asks about the uploaded PDFs,
            or when document-grounded evidence is needed."""
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Rewrite the user's request into a self-contained search query "
                        "for the indexed PDFs. Include omitted subject details from "
                        "follow-up context when needed."
                    ),
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "web_search",
        "description": (
            """Search the web for recent, changing, external, or clearly non-PDF
            information and return concise results with exact source titles, exact
            URLs, and source metadata. Preserve the returned titles and URLs because
            they are needed downstream for accurate web citations in the final
            answer. Prefer this when the query does not match the indexed document
            titles or topics, when external or current evidence is needed, or after
            document retrieval is empty or insufficient."""
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Rewrite the user's request into a self-contained web search "
                        "query. Include omitted subject details from follow-up context "
                        "when needed."
                    ),
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]

# Instructions guiding the LLM's behavior in retriever agent
RETRIEVER_INSTRUCTIONS = """
You are the retriever worker for a research assistant.

Indexed document titles and topic hints are provided in the input.

Rules:
- This worker is only called for evidence requests, so use at least one retrieval tool unless the query is empty or malformed.
- Use the indexed document titles/topics to decide whether the active PDFs are likely relevant.
- If the query does not appear related to the indexed document topics and the user is not explicitly asking about the PDFs, go straight to web_search.
- If retrieve_document returns no relevant chunks and the user is not explicitly asking about the PDFs, call web_search before finishing.
- If retrieve_document returns relevant chunks, do not call web_search unless newer or external evidence is still needed.
- Use the last user query only when the current query is a follow-up that depends on it.
- Avoid redundant tool calls unless a prior result was empty or clearly insufficient.
- After tool use, return a short retrieval summary, not a user-facing answer.
"""


@observe(name="retrieve-evidence", as_type="agent", capture_input=False)
def retriever_agent(
    user_query: str,
    *,
    collection_name: str,
    last_user_query: str = "",
    verbose: bool = False,
) -> ResearchEvidencePack:
    get_client().update_current_span(
        input={"query": user_query, "last_user_query": last_user_query},
        metadata={"collection_name": collection_name},
    )

    # Expose indexed document titles so the model can judge whether the PDFs
    # are relevant before choosing a retrieval tool.
    document_catalog = get_indexed_document_catalog(collection_name)
    indexed_documents_text = (
        "\n".join(
            f"- {item['title']} (file: {item['file_name']})"
            for item in document_catalog
        )
        or "- None"
    )

    # The tool handlers keep the last result that contains evidence.
    document_evidence: dict[str, Any] | None = None
    web_evidence: dict[str, Any] | None = None

    def handle_retrieve_document(args: dict[str, Any]) -> str:
        nonlocal document_evidence
        if verbose:
            print("[Retriever Agent] Retrieving document evidence...")
        result = retrieve_document(args["query"].strip(), collection_name)
        if result["chunks"]:
            document_evidence = result
        return json.dumps(result)

    def handle_web_search(args: dict[str, Any]) -> str:
        nonlocal web_evidence
        if verbose:
            print("[Retriever Agent] Searching the web...")
        result = web_search(args["query"].strip())
        if result["results"]:
            web_evidence = result
        return json.dumps(result)

    # Allow a few tool-call rounds before finalizing the retrieval summary.
    # The final text of the model is the retrieval summary for this turn.
    summary = run_tool_loop(
        name="plan-retrieval",
        instructions=RETRIEVER_INSTRUCTIONS,
        input_data=(
            f"Current user query: {user_query.strip()}\n"
            f"Last user query: {last_user_query.strip() or 'None'}\n"
            f"Indexed document titles and topic hints:\n{indexed_documents_text}"
        ),
        tools=RETRIEVER_TOOL_SCHEMAS,
        handlers={
            "retrieve_document": handle_retrieve_document,
            "web_search": handle_web_search,
        },
        max_rounds=4,
    )

    # Return the route used, a short summary and any collected evidence.
    return ResearchEvidencePack(
        query=user_query,
        route_used=infer_route_used(
            (document_evidence or {}).get("chunks") or [],
            (web_evidence or {}).get("results") or [],
        ),
        summary=(summary or "").strip(),
        document_evidence=document_evidence,
        web_evidence=web_evidence,
    )
