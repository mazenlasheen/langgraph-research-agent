"""Live search logic, with the network calls replaced."""

from types import SimpleNamespace

import pytest

from research_agent import tools

HIT = [{"title": "T", "source": "https://example.com", "text": "text"}]


def fail(query):
    raise RuntimeError("No results found.")


def test_blocked_search_engine_falls_back_to_wikipedia(monkeypatch):
    monkeypatch.setattr(tools, "_ddgs", fail)
    monkeypatch.setattr(tools, "_wikipedia", lambda query: HIT)
    assert tools.live_web("x") == HIT


def test_outage_is_not_reported_as_an_empty_result(monkeypatch):
    monkeypatch.setattr(tools, "_ddgs", fail)
    monkeypatch.setattr(tools, "_wikipedia", fail)
    with pytest.raises(tools.SearchUnavailable):
        tools.live_web("x")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="WEB_SEARCH"):
        tools.build_tools("bing")


def test_results_without_a_usable_link_are_dropped(monkeypatch):
    links = ["/go/v1/abc", "https://example.com"]
    rows = [{"title": "T", "href": link, "body": "text"} for link in links]
    fake = SimpleNamespace(text=lambda query, **kwargs: rows)
    monkeypatch.setattr("ddgs.DDGS", lambda **kwargs: fake)
    assert [hit["source"] for hit in tools._ddgs("x")] == ["https://example.com"]
