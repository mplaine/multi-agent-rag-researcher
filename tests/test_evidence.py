import pytest

from rag_researcher.evidence import ResearchEvidencePack, infer_route_used

CHUNK = {"citation": "[a.pdf p.1]", "content": "Document text."}
RESULT = {"url": "https://example.com", "content": "Web text."}


@pytest.mark.parametrize(
    ("document_chunks", "web_results", "route"),
    [
        ([CHUNK], [RESULT], "both"),
        ([CHUNK], [], "documents"),
        ([], [RESULT], "web"),
        ([], [], "none"),
    ],
)
def test_infer_route_used(document_chunks, web_results, route):
    assert infer_route_used(document_chunks, web_results) == route


def test_pack_without_evidence():
    pack = ResearchEvidencePack(query="q", route_used="none", summary="")

    assert not pack.has_evidence
    assert pack.document_chunks == []
    assert pack.web_results == []
    assert "Summary: None" in pack.status_summary()
    assert "Document evidence" not in pack.formatted()
    assert "Web evidence" not in pack.formatted()


def test_pack_with_both_sources():
    pack = ResearchEvidencePack(
        query="q",
        route_used="both",
        summary="Found both.",
        document_evidence={"chunks": [CHUNK, CHUNK]},
        web_evidence={"results": [RESULT]},
    )

    assert pack.has_evidence
    assert "Document chunk count: 2" in pack.status_summary()
    assert "Web result count: 1" in pack.status_summary()
    formatted = pack.formatted()
    assert "Document evidence:" in formatted
    assert "[a.pdf p.1]" in formatted
    assert "Web evidence:" in formatted
    assert "https://example.com" in formatted


def test_pack_ignores_empty_evidence_dicts():
    pack = ResearchEvidencePack(
        query="q",
        route_used="none",
        summary="",
        document_evidence={"chunks": []},
        web_evidence={"results": None},
    )

    assert not pack.has_evidence
