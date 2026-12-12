"""Settings that more than one module uses: file paths and model names."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# This file is src/rag_researcher/config.py, so the project root is two folders up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DOCS_DIR = PROJECT_ROOT / "docs"

# RAG_RESEARCHER_DATA_DIR moves the memory and the index to another folder, for example for an eval run.
# Python reads this variable before the app loads .env, so set it in the shell.
DATA_DIR = Path(os.environ.get("RAG_RESEARCHER_DATA_DIR") or PROJECT_ROOT / "data")
MEMORY_DB_PATH = DATA_DIR / "memory.db"
QDRANT_STORAGE_PATH = DATA_DIR / "qdrant_storage"

# All agents use the same chat model and reasoning effort.
# The model string is "<provider>:<model>". For another provider, install its LangChain package,
# for example langchain-anthropic, and set the API key in .env.
LLM_MODEL = "openai:gpt-6-luna"
REASONING_EFFORT = "low"

# The vector size must match the embedding model.
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_VECTOR_SIZE = 1536


# Load .env into the environment. A variable that the shell sets has priority.
def load_environment() -> None:
    load_dotenv(ENV_FILE)
    # Without keys, the Langfuse SDK logs a warning for each traced call.
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        logging.getLogger("langfuse").setLevel(logging.ERROR)
        print("Langfuse tracing is off because LANGFUSE_PUBLIC_KEY is not set.")
