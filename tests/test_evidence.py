import pytest

from rag_researcher.evidence import ResearchEvidencePack, infer_route_used

CHUNK = {"citation": "[a.pdf p.1]", "content": "Document text."}
RESULT = {"title": "Example", "url": "https://example.com", "content": "Web text."}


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
    # The Writer copies the citation field of a web result, as it does for a PDF chunk.
    assert '"citation": "[Example](https://example.com)"' in formatted
    assert "citation" not in pack.web_results[0]


def test_pack_ignores_empty_evidence_dicts():
    pack = ResearchEvidencePack(
        query="q",
        route_used="none",
        summary="",
        document_evidence={"chunks": []},
        web_evidence={"results": None},
    )

    assert not pack.has_evidence


def test_unlink_unknown_urls_keeps_only_web_result_links():
    pack = ResearchEvidencePack(
        query="q",
        route_used="both",
        summary="",
        document_evidence={"chunks": [CHUNK]},
        web_evidence={
            "results": [RESULT, {"url": "https://en.wikipedia.org/wiki/Foo_(bar)"}]
        },
    )
    text = (
        "Known [Example](https://example.com/). "
        "Parentheses [Foo](https://en.wikipedia.org/wiki/Foo_(bar)). "
        "Made up ([DeepSeek-V3.2 paper, p. 3](https://huggingface.co/papers/2512.02556)). "
        "Linked PDF [[a.pdf p.1]](https://arxiv.org/abs/1). "
        "Plain PDF [a.pdf p.1]."
    )

    assert pack.unlink_unknown_urls(text) == (
        "Known [Example](https://example.com/). "
        "Parentheses [Foo](https://en.wikipedia.org/wiki/Foo_(bar)). "
        "Made up (DeepSeek-V3.2 paper, p. 3). "
        "Linked PDF [a.pdf p.1]. "
        "Plain PDF [a.pdf p.1]."
    )
