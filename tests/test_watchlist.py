"""Watchlist persistence, deduplication, collections and flags."""

from __future__ import annotations

import pytest

import config
from config import COLLECTIONS
from database import database


def test_add_and_read_back():
    assert database.add(155, "The Dark Knight") is True
    assert database.is_saved(155)
    assert database.counts()["total"] == 1


def test_duplicate_add_is_rejected_by_schema():
    assert database.add(155, "The Dark Knight") is True
    assert database.add(155, "The Dark Knight") is False
    assert database.counts()["total"] == 1


def test_duplicate_add_with_different_title_still_rejected():
    database.add(155, "The Dark Knight")
    assert database.add(155, "Dark Knight, The") is False
    assert database.counts()["total"] == 1


def test_remove():
    database.add(155, "The Dark Knight")
    assert database.remove(155) is True
    assert not database.is_saved(155)
    assert database.remove(155) is False


def test_default_collection_is_want_to_watch():
    database.add(155, "The Dark Knight")
    assert database.get(155)["collection"] == COLLECTIONS[0]


def test_set_collection():
    database.add(155, "The Dark Knight")
    database.set_collection(155, "Favorites")
    assert database.get(155)["collection"] == "Favorites"


def test_invalid_collection_raises():
    database.add(155, "The Dark Knight")
    with pytest.raises(ValueError):
        database.set_collection(155, "Nonsense")


def test_flags_toggle():
    database.add(155, "The Dark Knight")
    database.set_flag(155, "watched", True)
    database.set_flag(155, "favorite", True)
    row = database.get(155)
    assert row["watched"] == 1 and row["favorite"] == 1
    database.set_flag(155, "watched", False)
    assert database.get(155)["watched"] == 0


def test_invalid_flag_raises():
    database.add(155, "The Dark Knight")
    with pytest.raises(ValueError):
        database.set_flag(155, "bogus", True)


def test_list_items_filters_by_collection():
    database.add(1, "A")
    database.add(2, "B")
    database.set_collection(2, "Watched")
    assert len(database.list_items()) == 2
    assert len(database.list_items("Watched")) == 1
    assert len(database.list_items("All")) == 2


def test_counts_shape():
    database.add(1, "A")
    database.add(2, "B")
    database.set_flag(1, "favorite", True)
    counts = database.counts()
    assert counts["total"] == 2
    assert counts["favorite"] == 1
    assert counts["by_collection"] == {"Want to Watch": 2}


def test_persistence_across_connections(tmp_db):
    database.add(42, "Hitchhiker")
    # A brand new connection must see the same row.
    assert database.is_saved(42)
    assert tmp_db.exists(), "database file should have been created on disk"


def test_reset_clears_everything():
    database.add(1, "A")
    database.log_interaction(1, "view")
    database.reset()
    assert database.counts()["total"] == 0
    assert database.interactions() == []


def test_interactions_are_logged():
    database.add(7, "Seven")
    actions = database.interaction_counts()
    assert actions.get("watchlist_add") == 1
    database.log_interaction(7, "view")
    assert database.interaction_counts()["view"] == 1


def test_meta_cache_roundtrip():
    database.cache_meta(155, '{"vote_average": 8.5}')
    assert database.cached_meta()[155] == '{"vote_average": 8.5}'
    database.cache_meta(155, '{"vote_average": 9.0}')
    assert "9.0" in database.cached_meta()[155]


def test_db_path_override_is_honoured(tmp_db, monkeypatch):
    assert config.DB_PATH == tmp_db
    database.add(1, "A")
    assert tmp_db.exists()
