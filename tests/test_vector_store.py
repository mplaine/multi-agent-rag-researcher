from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from rag_researcher.config import EMBEDDING_VECTOR_SIZE
from rag_researcher.retrieval import vector_store


def page(text: str, title: str = "") -> SimpleNamespace:
    return SimpleNamespace(page_content=text, metadata={"title": title})


@pytest.mark.parametrize(
    ("pages", "title"),
    [
        ([page("Body text", "Metadata Title")], "Metadata Title"),
        # A metadata title that repeats the file name gives no new information.
        (
            [page("A Long First Line Title\nBody", "my paper")],
            "A Long First Line Title",
        ),
        (
            [page("Short\narXiv:2501.00001\nThe Real Paper Title")],
            "The Real Paper Title",
        ),
        ([], "my paper"),
    ],
)
def test_extract_document_title(pages, title):
    assert vector_store.extract_document_title(Path("my_paper.pdf"), pages) == title


def test_chunk_documents_adds_citations():
    docs = [
        Document(
            page_content="word " * 3000, metadata={"page": 0, "document_name": "a.pdf"}
        ),
        Document(
            page_content="short page", metadata={"page": 4, "document_name": "b.pdf"}
        ),
    ]

    chunks = vector_store.chunk_documents(docs)

    assert len(chunks) > 2
    assert [chunk.metadata["chunk_id"] for chunk in chunks] == [
        f"chunk_{index}" for index in range(len(chunks))
    ]
    assert chunks[0].metadata["citation"] == "[a.pdf p.1]"
    assert chunks[-1].metadata["page_number"] == 5
    assert chunks[-1].metadata["citation"] == "[b.pdf p.5]"


def write_pdfs(folder: Path, contents: dict[str, bytes]) -> list[Path]:
    folder.mkdir(exist_ok=True)
    for name, data in contents.items():
        (folder / name).write_bytes(data)
    return list(folder.glob("*.pdf"))


def test_collection_name_depends_on_names_and_contents(tmp_path):
    base = vector_store.corpus_collection_name(
        write_pdfs(tmp_path / "base", {"a.pdf": b"1", "b.pdf": b"2"})
    )

    assert base.startswith("docs_")
    assert base == vector_store.corpus_collection_name(
        list(reversed(write_pdfs(tmp_path / "same", {"a.pdf": b"1", "b.pdf": b"2"})))
    )
    assert base != vector_store.corpus_collection_name(
        write_pdfs(tmp_path / "edited", {"a.pdf": b"1", "b.pdf": b"changed"})
    )
    assert base != vector_store.corpus_collection_name(
        write_pdfs(tmp_path / "renamed", {"a.pdf": b"1", "c.pdf": b"2"})
    )


@pytest.fixture
def qdrant(monkeypatch):
    """Replace the disk storage and the OpenAI embeddings with local fakes."""
    client = QdrantClient(":memory:")
    monkeypatch.setattr(vector_store, "get_qdrant_client", lambda: client)
    embeddings = SimpleNamespace(
        embed_documents=lambda texts: [[1.0] * EMBEDDING_VECTOR_SIZE for _ in texts],
    )
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: embeddings)
    yield client
    client.close()


@pytest.fixture
def pdf_dir(tmp_path, monkeypatch):
    """Make a folder of PDF files and count the calls that load them."""
    write_pdfs(tmp_path, {"a.pdf": b"1", "b.pdf": b"2"})
    loads: list[list[Path]] = []

    def load_documents(pdf_paths):
        loads.append(pdf_paths)
        return [
            Document(
                page_content=f"Text of {path.name}",
                metadata={
                    "page": 0,
                    "document_name": path.name,
                    "document_title": path.stem,
                },
            )
            for path in pdf_paths
        ]

    monkeypatch.setattr(vector_store, "load_documents", load_documents)
    return SimpleNamespace(path=tmp_path, loads=loads)


def test_ingest_reuses_a_full_collection(qdrant, pdf_dir):
    first = vector_store.ingest_documents(pdf_dir.path)
    second = vector_store.ingest_documents(pdf_dir.path)

    assert first["reused"] is False
    assert second == {**first, "reused": True}
    assert first["num_chunks"] == 2
    assert len(pdf_dir.loads) == 1
    assert vector_store.get_indexed_document_catalog(first["collection_name"]) == [
        {"file_name": "a.pdf", "title": "a"},
        {"file_name": "b.pdf", "title": "b"},
    ]


def test_ingest_deletes_the_collection_when_upsert_fails(qdrant, pdf_dir, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("upsert failed")

    monkeypatch.setattr(qdrant, "upsert", fail)

    with pytest.raises(RuntimeError):
        vector_store.ingest_documents(pdf_dir.path)

    assert qdrant.get_collections().collections == []


def test_ingest_rejects_a_folder_without_pdfs(qdrant, tmp_path):
    with pytest.raises(ValueError, match="No PDFs found"):
        vector_store.ingest_documents(tmp_path)


def test_similarity_search_limits_results_per_document(qdrant, monkeypatch):
    monkeypatch.setattr(vector_store, "embed_texts", lambda texts: [[1.0, 0.0]])
    qdrant.create_collection(
        "test",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    # The query vector is [1, 0], so the cosine score of each point is its first value.
    points = [
        ("a.pdf", 1.0),
        ("a.pdf", 0.9),
        ("a.pdf", 0.8),
        ("b.pdf", 0.7),
        ("b.pdf", 0.1),
    ]
    qdrant.upsert(
        "test",
        points=[
            models.PointStruct(
                id=index,
                vector=[score, (1 - score**2) ** 0.5],
                payload={"document_name": name, "chunk_id": f"chunk_{index}"},
            )
            for index, (name, score) in enumerate(points)
        ],
    )

    results = vector_store.similarity_search(
        "query", "test", per_doc_topk=2, score_threshold=0.5
    )

    assert [result["chunk_id"] for result in results] == [
        "chunk_0",
        "chunk_1",
        "chunk_3",
    ]
    assert results[0]["score"] == pytest.approx(1.0)
    assert (
        vector_store.similarity_search("query", "test", per_doc_topk=2, max_results=1)[
            0
        ]["chunk_id"]
        == "chunk_0"
    )
    assert vector_store.similarity_search("query", "missing") == []
