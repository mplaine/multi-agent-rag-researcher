"""Settings that more than one module uses: file paths and model names."""

from pathlib import Path

# This file is src/rag_researcher/config.py, so the project root is two folders up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DOCS_DIR = PROJECT_ROOT / "docs"

DATA_DIR = PROJECT_ROOT / "data"
MEMORY_DB_PATH = DATA_DIR / "memory.db"
QDRANT_STORAGE_PATH = DATA_DIR / "qdrant_storage"
INDEXED_DOCUMENTS_PATH = DATA_DIR / "indexed_documents.json"

# All agents use the same chat model and reasoning effort.
LLM_MODEL = "gpt-6-luna"
REASONING_EFFORT = "low"

# The vector size must match the embedding model.
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_VECTOR_SIZE = 1536
