"""The agent's two tools: local document retrieval and web search.

Each tool returns two things (LangChain's "content_and_artifact" format): readable text
for the LLM, and structured passages that the graph stores as evidence.
"""

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from langchain_core.tools import BaseTool, tool

from .text import BM25, coverage, keywords

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPO = "https://github.com/mazenlasheen/langgraph-research-agent"  # Wikipedia asks for a contact
WebBackend = Callable[[str], list[dict]]


class SearchUnavailable(Exception):
    """The search provider failed. Not the same thing as "no results"."""


# --- Web search backends ---------------------------------------------------------------


def live_web(query: str) -> list[dict]:
    """Real web search with no API key: ddgs first, then Wikipedia's official API.

    ddgs reads public search pages. When the engines block it, it reports "No results
    found", exactly as for a query with no matches. An empty reply is therefore not
    trusted: Wikipedia gets a try, and only its reply can confirm that nothing exists.
    """
    try:
        hits = _ddgs(query)
    except Exception:
        hits = []
    if hits:
        return hits
    try:
        return _wikipedia(query)
    except Exception as exc:
        raise SearchUnavailable(f"ddgs gave nothing and Wikipedia failed: {type(exc).__name__}") from exc


def _ddgs(query: str) -> list[dict]:
    from ddgs import DDGS

    hits = DDGS(timeout=10).text(query, max_results=4)
    # Some engines return relative redirect links, which are useless as a citation.
    return [
        {"title": h["title"], "source": h["href"], "text": h["body"]}
        for h in hits
        if h["href"].startswith(("http://", "https://"))
    ]


def _wikipedia(query: str) -> list[dict]:
    """Introductions of the best matching articles, in rank order."""
    request = {
        "url": "https://en.wikipedia.org/w/api.php",
        "params": {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": " ".join(keywords(query)),
            "gsrlimit": 4,
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": "max",
            "inprop": "url",
        },
        "headers": {"User-Agent": f"langgraph-research-agent/1.0 ({REPO})"},
        "timeout": 10,
    }
    reply = httpx.get(**request)
    if reply.status_code == 429:  # searches run in parallel, which can hit the rate limit
        time.sleep(2)
        reply = httpx.get(**request)
    reply.raise_for_status()
    pages = sorted(reply.json().get("query", {}).get("pages", {}).values(), key=lambda p: p["index"])
    return [
        {"title": p["title"], "source": p["fullurl"], "text": p["extract"][:1500]}
        for p in pages
        if p.get("extract")
    ]


def simulated_web(query: str) -> list[dict]:
    """Canned results from data/simulated_web.json: repeatable, and works offline."""
    pages = json.loads((DATA_DIR / "simulated_web.json").read_text(encoding="utf-8"))
    scored = [(coverage(query, f"{p['title']} {p['text']}"), p) for p in pages]
    hits = sorted((s for s in scored if s[0] >= 0.4), key=lambda s: -s[0])
    return [{**p, "title": f"{p['title']} (simulated)"} for _, p in hits[:3]]


def broken_web(query: str) -> list[dict]:
    """Always fails. Used to demonstrate error handling."""
    raise SearchUnavailable("simulated outage: connection timed out")


WEB_BACKENDS: dict[str, WebBackend] = {
    "live": live_web,
    "simulated": simulated_web,
    "down": broken_web,
}


# --- Local documents -------------------------------------------------------------------


def load_passages(folder: Path) -> list[dict]:
    """Split every .md/.txt file into one passage per '## ' section."""
    passages = []
    for path in sorted([*folder.glob("*.md"), *folder.glob("*.txt")]):
        intro, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
        lines = intro.strip().splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        body = "\n".join(lines[1:]).strip()
        if body:
            passages.append({"title": title, "source": path.name, "text": body})
        for section in sections:
            heading, _, text = section.partition("\n")
            passages.append(
                {
                    "title": f"{title}: {heading.strip()}",
                    "source": f"{path.name}#{heading.strip().lower().replace(' ', '-')}",
                    "text": text.strip(),
                }
            )
    return passages


# --- Tool definitions ------------------------------------------------------------------


def _format(hits: list[dict]) -> str:
    if not hits:
        return "No results."
    return "\n\n".join(f"{h['title']} <{h['source']}>\n{h['text']}" for h in hits)


def build_tools(web: str | WebBackend = "live", docs_dir: Path | None = None) -> list[BaseTool]:
    """Create the tools. `web` is a WEB_BACKENDS name, or a function (used by the tests)."""
    if isinstance(web, str):
        if web not in WEB_BACKENDS:
            raise ValueError(f"WEB_SEARCH must be one of {', '.join(WEB_BACKENDS)}, not {web!r}")
        web = WEB_BACKENDS[web]
    passages = load_passages(docs_dir or Path(os.getenv("DOCS_DIR") or DATA_DIR / "docs"))
    index = BM25([f"{p['title']} {p['text']}" for p in passages])

    @tool(response_format="content_and_artifact")
    def search_documents(query: str, sub_question_id: int) -> tuple[str, list[dict]]:
        """Search the local document library (manufacturing systems: ERP, MES, WMS, OEE).

        Fast and curated. Prefer it for definitions and established concepts.

        Args:
            query: Search keywords.
            sub_question_id: Number of the sub-question that this search is for.
        """
        hits = [passages[i] for i, _ in index.rank(query)[:4]]
        return _format(hits), hits

    @tool(response_format="content_and_artifact")
    def web_search(query: str, sub_question_id: int) -> tuple[str, list[dict]]:
        """Search the web. Use it for recent information, or for what the documents lack.

        Args:
            query: Search keywords.
            sub_question_id: Number of the sub-question that this search is for.
        """
        hits = web(query)
        return _format(hits), hits

    return [search_documents, web_search]
