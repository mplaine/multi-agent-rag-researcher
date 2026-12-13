"""The evidence that the Retriever collects and the other agents read."""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel

RouteUsed = Literal["documents", "web", "both", "none"]

# The pattern finds an inline Markdown link. The text can hold one pair of brackets, and the URL can hold one pair of parentheses.
# ponytail: A link with a title, a reference link and an autolink do not match. Add them when a model writes them.
MARKDOWN_LINK = re.compile(
    r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(((?:[^\s()]|\([^\s()]*\))+)\)"
)


# Find which sources supplied evidence.
def infer_route_used(document_chunks: list[Any], web_results: list[Any]) -> RouteUsed:
    if document_chunks and web_results:
        return "both"
    if document_chunks:
        return "documents"
    if web_results:
        return "web"
    return "none"


class ResearchEvidencePack(BaseModel):
    """The structured output of the Retriever agent."""

    query: str
    route_used: RouteUsed
    summary: str
    document_evidence: dict[str, Any] | None = None
    web_evidence: dict[str, Any] | None = None

    @property
    def document_chunks(self) -> list[dict[str, Any]]:
        return (self.document_evidence or {}).get("chunks") or []

    @property
    def web_results(self) -> list[dict[str, Any]]:
        return (self.web_evidence or {}).get("results") or []

    @property
    def has_evidence(self) -> bool:
        return bool(self.document_chunks or self.web_results)

    def status_summary(self) -> str:
        """Return the short evidence status that the orchestrator prompt shows."""
        return "\n".join(
            [
                f"Route used: {self.route_used}",
                f"Summary: {self.summary or 'None'}",
                f"Document chunk count: {len(self.document_chunks)}",
                f"Web result count: {len(self.web_results)}",
            ]
        )

    def formatted(self) -> str:
        """Return the evidence text that the Writer and the Verifier read."""
        sections = [
            f"Retrieval summary:\nRoute used: {self.route_used}\nSummary: {self.summary or 'None'}"
        ]
        if self.document_chunks:
            sections.append(
                f"Document evidence:\n{json.dumps(self.document_evidence, indent=2)}"
            )
        if self.web_results:
            # A PDF chunk has a citation field that the Writer copies. A web result gets one too.
            # Without it, the Writer must build each link, and it can omit the link.
            results = [
                {
                    **result,
                    "citation": f"[{result.get('title', '')}]({result.get('url', '')})",
                }
                for result in self.web_results
            ]
            web_evidence = {**(self.web_evidence or {}), "results": results}
            sections.append(f"Web evidence:\n{json.dumps(web_evidence, indent=2)}")
        return "\n\n".join(sections)

    def unlink_unknown_urls(self, text: str) -> str:
        """Replace each Markdown link whose URL is not a web result URL with the text of the link.

        The models can make up a URL, for example from the arXiv ID in a PDF.
        """
        urls = {result.get("url", "").rstrip("/") for result in self.web_results}
        return MARKDOWN_LINK.sub(
            lambda link: link[0] if link[2].rstrip("/") in urls else link[1], text
        )
