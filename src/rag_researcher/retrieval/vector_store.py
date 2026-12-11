import atexit
import contextlib
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import tiktoken
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langfuse import get_client, observe, propagate_attributes
from qdrant_client import QdrantClient, models

from rag_researcher.config import (
    EMBEDDING_MODEL,
    EMBEDDING_VECTOR_SIZE,
    QDRANT_STORAGE_PATH,
)

"""
Qdrant Vector Database
=====================================================================================
Handles document ingestion and similarity search for the retriever agent.

PDF documents are loaded, titles are extracted, pages are chunked, embeddings are
created, and the chunk vectors are stored in Qdrant. The same module also exposes
similarity search and the indexed document catalog used by the retriever.

Each set of PDFs has its own collection. The collection name is a hash of the PDFs
and the index settings, so the app embeds a set of PDFs only once.
"""


# get shared qdrant client for local vector storage
@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(path=str(QDRANT_STORAGE_PATH))


# close cached qdrant client on shutdown
def close_qdrant_client() -> None:
    if get_qdrant_client.cache_info().currsize == 0:
        return

    client = get_qdrant_client()
    with contextlib.suppress(Exception):
        client.close()

    with contextlib.suppress(AttributeError):
        delattr(client, "_client")

    get_qdrant_client.cache_clear()


atexit.register(close_qdrant_client)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
OVERSAMPLE_FACTOR = 8
MIN_FETCH_LIMIT = 20


# extract document title from metadata, first page, or file name
def extract_document_title(pdf_path: Path, pages: list[Any]) -> str:
    file_name_title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
    if pages:
        metadata_title = " ".join(
            ((pages[0].metadata or {}).get("title") or "").split()
        ).strip()
        if metadata_title and metadata_title.casefold() != file_name_title.casefold():
            return metadata_title
        for line in pages[0].page_content.splitlines():
            candidate = " ".join(line.split()).strip()
            if len(candidate) < 12:
                continue
            if candidate.casefold().startswith(("arxiv:", "http://", "https://")):
                continue
            return candidate
    return file_name_title


# load the pdf pages and add the document name and title to each page
def load_documents(pdf_paths: list[Path]) -> list[Any]:
    docs = []
    for pdf_path in sorted(pdf_paths):
        pages = PyPDFLoader(str(pdf_path)).load()
        document_title = extract_document_title(pdf_path, pages)
        for page in pages:
            page.metadata["document_name"] = pdf_path.name
            page.metadata["document_title"] = document_title
        docs.extend(pages)
    return docs


# split loaded documents into chunks with citations
def chunk_documents(docs: list[Any]) -> list[Any]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    for index, chunk in enumerate(chunks):
        page_num = int(chunk.metadata.get("page", 0)) + 1
        document_name = chunk.metadata.get("document_name", "unknown.pdf")
        chunk.metadata.update(
            {
                "chunk_id": f"chunk_{index}",
                "page_number": page_num,
                "citation": f"[{document_name} p.{page_num}]",
            }
        )
    return chunks


# get the file names and titles of the documents in a collection
def get_indexed_document_catalog(collection_name: str) -> list[dict[str, str]]:
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return []

    document_catalog: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=["document_name", "document_title"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            document_name = payload.get("document_name")
            if document_name:
                document_catalog.setdefault(
                    document_name,
                    payload.get("document_title")
                    or extract_document_title(Path(document_name), []),
                )
        if offset is None:
            break

    return [
        {"file_name": document_name, "title": title}
        for document_name, title in sorted(document_catalog.items())
    ]


# Create the embedding model on first use. It reads OPENAI_API_KEY from the environment.
@lru_cache(maxsize=1)
def get_embedding_model() -> OpenAIEmbeddings:
    # The chunks and the queries are shorter than the token limit, so LangChain can send the text.
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, check_embedding_ctx_length=False)


# LangChain sends no callbacks for embeddings, so this function records them in Langfuse.
def embed_texts(texts: list[str]) -> list[list[float]]:
    # Langfuse uses the token count to calculate the cost of the request.
    encoding = tiktoken.encoding_for_model(EMBEDDING_MODEL)
    with get_client().start_as_current_observation(
        name="embed-texts",
        as_type="embedding",
        model=EMBEDDING_MODEL,
        input=texts,
        usage_details={"input": sum(len(encoding.encode(text)) for text in texts)},
    ):
        return get_embedding_model().embed_documents(texts)


# create vector embeddings and qdrant payloads for chunks
def create_document_embeddings(chunks: list[Any]) -> list[models.PointStruct]:
    texts = [chunk.page_content for chunk in chunks]
    vectors = embed_texts(texts)
    return [
        models.PointStruct(
            id=str(uuid4()),
            vector=vector,
            payload={
                "content": chunk.page_content,
                "document_name": chunk.metadata.get("document_name", "unknown.pdf"),
                "document_title": chunk.metadata.get("document_title", ""),
                "page_number": chunk.metadata.get("page_number", 0),
                "chunk_id": chunk.metadata.get("chunk_id", ""),
                "citation": chunk.metadata.get("citation", ""),
                "source": chunk.metadata.get("source", ""),
            },
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


# Return a collection name that changes when the PDFs or the index settings change.
def corpus_collection_name(pdf_paths: list[Path]) -> str:
    digest = hashlib.sha256(f"{EMBEDDING_MODEL}:{CHUNK_SIZE}:{CHUNK_OVERLAP}".encode())
    for pdf_path in sorted(pdf_paths, key=lambda path: path.name):
        digest.update(f"{pdf_path.name}\0".encode())
        digest.update(hashlib.sha256(pdf_path.read_bytes()).digest())
    return f"docs_{digest.hexdigest()[:16]}"


# Ingest the pdfs of a folder into their own collection.
# ponytail: Old collections stay in data/qdrant_storage, because no code deletes them.
# Delete that folder to free the disk space. Add a clean-up step if uploads become frequent.
@observe(name="ingest-documents", capture_input=False)
def ingest_documents(pdf_dir: Path) -> dict[str, Any]:
    get_client().update_current_span(input=str(pdf_dir))
    # Each observation of the ingest gets the trace name, so Langfuse can filter them by that name.
    with propagate_attributes(trace_name="ingest-documents"):
        return index_documents(pdf_dir)


def index_documents(pdf_dir: Path) -> dict[str, Any]:
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise ValueError(f"No PDFs found in {pdf_dir}")

    collection_name = corpus_collection_name(pdf_paths)
    info: dict[str, Any] = {
        "num_pdfs": len(pdf_paths),
        "collection_name": collection_name,
    }
    client = get_qdrant_client()

    # The name depends on the PDF contents, so a collection with points is up to date.
    if client.collection_exists(collection_name):
        num_chunks = client.count(collection_name).count
        if num_chunks:
            return {**info, "num_chunks": num_chunks, "reused": True}
        client.delete_collection(collection_name)

    documents = load_documents(pdf_paths)
    if not documents:
        raise ValueError(f"Unable to load PDFs from {pdf_dir}")

    document_chunks = chunk_documents(documents)
    document_embeddings = create_document_embeddings(document_chunks)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=EMBEDDING_VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )
    try:
        for index in range(0, len(document_embeddings), 128):
            client.upsert(
                collection_name=collection_name,
                points=document_embeddings[index : index + 128],
                wait=True,
            )
    except BaseException:
        # Delete the incomplete collection, so that the next run builds it again.
        client.delete_collection(collection_name)
        raise

    return {**info, "num_chunks": len(document_chunks), "reused": False}


# run similarity search and return grouped chunk results
def similarity_search(
    query: str,
    collection_name: str,
    per_doc_topk: int = 3,
    max_results: int | None = None,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return []

    query_vector = embed_texts([query])[0]
    fetch_limit = max(
        max_results or 0, per_doc_topk * OVERSAMPLE_FACTOR, MIN_FETCH_LIMIT
    )
    points = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=fetch_limit,
        with_payload=True,
    ).points

    merged: list[dict[str, Any]] = []
    counts_by_document: dict[str, int] = {}

    for point in points:
        point_score = float(point.score or 0.0)
        if score_threshold is not None and point_score < score_threshold:
            continue

        payload = point.payload or {}
        document_name = payload.get("document_name", "unknown.pdf")
        current_count = counts_by_document.get(document_name, 0)
        if current_count >= per_doc_topk:
            continue

        counts_by_document[document_name] = current_count + 1
        merged.append(
            {
                "document_name": document_name,
                "document_title": payload.get("document_title", ""),
                "page_number": payload.get("page_number", 0),
                "chunk_id": payload.get("chunk_id", ""),
                "citation": payload.get("citation", ""),
                "content": payload.get("content", ""),
                "score": point_score,
            }
        )

    merged.sort(key=lambda item: item["score"], reverse=True)
    return merged[:max_results] if max_results else merged
