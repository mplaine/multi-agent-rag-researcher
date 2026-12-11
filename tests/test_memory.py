import pytest

from rag_researcher import memory
from rag_researcher.evidence import ResearchEvidencePack


@pytest.fixture(autouse=True)
def temp_memory_db(tmp_path, monkeypatch):
    # The tests use a new database, so they do not change data/memory.db.
    monkeypatch.setattr(memory, "DATA_DIR", tmp_path)
    monkeypatch.setattr(memory, "MEMORY_DB_PATH", tmp_path / "memory.db")
    memory.init_memory()


def make_pack(query: str, chunks: list[dict]) -> ResearchEvidencePack:
    return ResearchEvidencePack(
        query=query,
        route_used="documents" if chunks else "none",
        summary="",
        document_evidence={"chunks": chunks},
    )


def test_unknown_session_has_empty_context():
    assert memory.get_session_context("new") == memory.SessionContext()


def test_last_user_query_is_replaced():
    memory.save_last_user_query("s1", "first question")
    memory.save_last_user_query("s1", "second question")

    assert memory.get_session_context("s1").last_user_query == "second question"


def test_saved_evidence_is_cached():
    pack = make_pack("what is gemma", [{"citation": "[a.pdf p.1]"}])
    memory.save_last_user_query("s1", "what is gemma")
    memory.save_evidence("s1", "what is gemma", pack)

    context = memory.get_session_context("s1")

    assert context.cached_query == "what is gemma"
    assert context.cached_evidence == pack


def test_sessions_are_separate():
    memory.save_evidence("s1", "q", make_pack("q", [{"citation": "[a.pdf p.1]"}]))

    assert memory.get_session_context("s2").cached_evidence is None


def test_evidence_without_results_is_not_cached():
    memory.save_evidence("s1", "q", make_pack("q", []))

    assert memory.get_session_context("s1").cached_evidence is None


def test_invalid_evidence_row_is_not_cached():
    with memory.get_memory_connection() as conn:
        conn.execute(
            "INSERT INTO evidence_memory (session_id, query, evidence_json) VALUES (?, ?, ?)",
            ("s1", "q", '{"old": "format"}'),
        )

    assert memory.get_session_context("s1").cached_evidence is None
