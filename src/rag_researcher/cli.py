from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from rag_researcher.agents import orchestrator_agent
from rag_researcher.config import DOCS_DIR, ENV_FILE
from rag_researcher.memory import init_memory
from rag_researcher.retrieval import close_qdrant_client, ingest_documents


# Prepare the memory and the document index. Return the collection name.
def initialize_app(pdf_dir: Path) -> str:
    init_memory()
    print("Ingesting documents...")
    info = ingest_documents(pdf_dir)
    if info["reused"]:
        print(
            f"{info['num_pdfs']} PDFs are already in Qdrant collection {info['collection_name']}"
        )
    else:
        print(
            f"{info['num_pdfs']} PDFs ingested to Qdrant collection {info['collection_name']}"
        )
    return info["collection_name"]


def chat_with_supervisor(collection_name: str, session_id: str | None = None) -> None:
    if session_id is None:
        session_id = str(uuid4())

    print("Analyze your pdfs!! \n")
    print("Use 'q', 'exit', or 'exist' to end chat. \n")
    while True:
        user_query = input("User: ").strip()

        if not user_query:
            continue

        if user_query.lower() in {"q", "exit", "exist"}:
            print("Exiting chat loop.")
            break

        result = orchestrator_agent(
            user_query,
            collection_name=collection_name,
            session_id=session_id,
            verbose=True,
        )
        print("Assistant:", result.final_answer)
        print()


def main() -> None:
    load_dotenv(ENV_FILE)
    try:
        collection_name = initialize_app(DOCS_DIR)
        chat_with_supervisor(collection_name)
    finally:
        close_qdrant_client()


if __name__ == "__main__":
    main()
