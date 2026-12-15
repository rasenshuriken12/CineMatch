"""Poster resolution: caching, fallbacks, and the throttling contract."""

from __future__ import annotations

import pytest

from database import database
from services import poster_service as ps

DARK_KNIGHT = 155


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every test here runs offline; the network is stubbed explicitly."""
    def fail(*_a, **_k):
        raise AssertionError("unexpected network call")

    monkeypatch.setattr(ps.urllib.request, "urlopen", fail)


def test_cached_poster_is_served_without_network(monkeypatch):
    payload = b"\xff\xd8\xff" + b"x" * 64  # not a real jpeg; never decoded on read
    database.cache_poster(DARK_KNIGHT, payload, "wikipedia")

    uri = ps.get_poster(DARK_KNIGHT, "The Dark Knight")
    assert uri is not None and uri.startswith("data:image/jpeg;base64,")


def test_miss_is_remembered_and_not_retried(monkeypatch):
    database.cache_poster(DARK_KNIGHT, b"", "miss")
    calls = []
    monkeypatch.setattr(ps, "_tmdb_poster", lambda *a: calls.append(1) or None)

    assert ps.get_poster(DARK_KNIGHT, "The Dark Knight") is None
    assert calls == [], "a recorded miss must not trigger another lookup"


def test_throttled_lookup_is_not_cached(monkeypatch):
    """A 429 must leave no trace, so the film is retried later."""
    monkeypatch.setattr(ps, "_tmdb_poster", lambda *a: None)

    def throttled(*_a, **_k):
        ps._LAST_TRANSIENT = True
        return None

    monkeypatch.setattr(ps, "_wiki_poster", throttled)
    assert ps.get_poster(999_001, "Some Film") is None
    assert database.poster_for(999_001) is None, "must not be stored as a miss"


def test_failed_download_is_not_cached(monkeypatch):
    monkeypatch.setattr(ps, "_tmdb_poster", lambda *a: None)
    monkeypatch.setattr(ps, "_wiki_poster", lambda *a: "https://example.invalid/x.jpg")
    monkeypatch.setattr(ps, "_download", lambda url: (ps.TRANSIENT, None))

    assert ps.get_poster(999_002, "Some Film") is None
    assert database.poster_for(999_002) is None


def test_successful_download_is_cached(monkeypatch, tmp_path):
    from PIL import Image

    buffer = tmp_path / "p.png"
    Image.new("RGB", (60, 90), (20, 30, 40)).save(buffer)

    monkeypatch.setattr(ps, "_tmdb_poster", lambda *a: None)
    monkeypatch.setattr(ps, "_wiki_poster", lambda *a: "https://example.invalid/x.png")
    monkeypatch.setattr(ps, "_download", lambda url: (ps.OK, (buffer.read_bytes(), "image/png")))

    uri = ps.get_poster(999_003, "Some Film")
    assert uri and uri.startswith("data:image/jpeg;base64,")
    assert database.poster_for(999_003), "compressed bytes should be stored"


def test_ensure_posters_returns_only_resolved(monkeypatch):
    database.cache_poster(DARK_KNIGHT, b"\xff\xd8\xffjunk", "wikipedia")
    rows = [
        {"movie_id": DARK_KNIGHT, "title": "The Dark Knight", "year": None},
        {"movie_id": 999_004, "title": "Nothing", "year": None},
    ]
    monkeypatch.setattr(ps, "_tmdb_poster", lambda *a: None)
    monkeypatch.setattr(ps, "_wiki_poster", lambda *a: None)

    out = ps.ensure_posters(rows)
    assert DARK_KNIGHT in out
    assert 999_004 not in out


def test_ensure_posters_deduplicates(monkeypatch):
    database.cache_poster(DARK_KNIGHT, b"\xff\xd8\xffjunk", "wikipedia")
    rows = [{"movie_id": DARK_KNIGHT, "title": "X", "year": None}] * 3
    assert list(ps.ensure_posters(rows)) == [DARK_KNIGHT]


def test_clear_misses_allows_retry():
    database.cache_poster(999_005, b"", "miss")
    assert ps.clear_misses() >= 1
    assert database.poster_for(999_005) is None


def test_wiki_candidates_cover_film_suffixes():
    assert ps._candidates("Avatar", 2009)[0] == "Avatar (2009 film)"
    assert "Avatar (film)" in ps._candidates("Avatar", None)
    assert "Avatar" in ps._candidates("Avatar", None)


def test_non_film_article_is_rejected():
    """The bare "Avatar" page is the Hindu concept, not the film."""
    summary = {"description": "Incarnation of a god on Earth in Hinduism", "extract": "Avatar is a concept."}
    assert ps._looks_like_film(summary, "Avatar", explicit=False) is False
    assert ps._looks_like_film(summary, "Avatar", explicit=True) is True


def test_film_article_is_accepted():
    summary = {"description": "2009 film by James Cameron", "extract": "Avatar is a 2009 film."}
    assert ps._looks_like_film(summary, "Avatar", explicit=False) is True


def test_thumbnail_url_is_upscaled_to_card_size():
    summary = {
        "thumbnail": {
            "source": "https://upload.wikimedia.org/wikipedia/en/1/13/Toy_Story.jpg/220px-Toy_Story.jpg?x=1"
        }
    }
    url = ps._image_from_summary(summary)
    assert "/400px-" in url and "?x=1" not in url
