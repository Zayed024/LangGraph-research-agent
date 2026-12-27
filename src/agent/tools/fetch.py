from __future__ import annotations

import html
import re
from dataclasses import dataclass

from agent.tools.search import load_corpus

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class FetchedDoc:
    url: str
    title: str
    text: str
    source: str
    ok: bool
    error: str | None = None

    def to_evidence(self) -> dict:
        return {
            "doc_id": self.url,
            "title": self.title,
            "url": self.url,
            "source": self.source,
            "text": self.text,
            "retrieved_by": "fetch",
        }


def _fetch_local(url: str) -> FetchedDoc:
    doc_id = url.removeprefix("doc://")
    for doc in load_corpus():
        if doc["id"] == doc_id:
            return FetchedDoc(
                url=url,
                title=doc["title"],
                text=doc["text"],
                source=doc["source"],
                ok=True,
            )
    return FetchedDoc(url=url, title="", text="", source="", ok=False, error=f"unknown doc id: {doc_id}")


def _fetch_http(url: str, timeout: float) -> FetchedDoc:
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return FetchedDoc(url=url, title="", text="", source="", ok=False, error="httpx not installed")

    try:
        response = httpx.get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "langgraph-agent-lab/0.1"},
        )
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - converted into a tool result
        return FetchedDoc(url=url, title="", text="", source="", ok=False, error=f"{type(exc).__name__}: {exc}")

    body = SCRIPT_RE.sub(" ", response.text)
    title_match = TITLE_RE.search(body)
    title = html.unescape(WS_RE.sub(" ", title_match.group(1)).strip()) if title_match else url
    text = html.unescape(TAG_RE.sub(" ", body))
    text = WS_RE.sub(" ", text).strip()[:4000]
    source = response.url.host or ""
    return FetchedDoc(url=str(response.url), title=title, text=text, source=source, ok=True)


def fetch(url: str, *, allow_network: bool = False, timeout: float = 5.0) -> FetchedDoc:
    """Fetch a local corpus document or, when explicitly enabled, a URL."""
    if url.startswith("doc://"):
        return _fetch_local(url)
    if not allow_network:
        return FetchedDoc(
            url=url,
            title="",
            text="",
            source="",
            ok=False,
            error="network disabled (set AGENT_ALLOW_NETWORK=1 to enable)",
        )
    if not url.startswith(("http://", "https://")):
        return FetchedDoc(url=url, title="", text="", source="", ok=False, error="unsupported URL scheme")
    return _fetch_http(url, timeout)
