"""Search, filters, sorting, pagination and metadata derivation."""

from __future__ import annotations

import pandas as pd
import pytest

from services.movie_service import (
    apply_filters,
    available_sort_keys,
    derive_fields,
    derive_genres,
    derive_overview,
    load_catalogue,
    paginate,
    search_movies,
    sort_movies,
)


# ── Derivation ───────────────────────────────────────────────────────────────
def test_derive_genres_from_tag_block():
    tags = (
        "in the 22nd century, a marine is dispatched to pandora. "
        "action adventure fantasy sciencefiction cultureclash spacewar samworthington jamescameron"
    )
    genres = derive_genres(tags)
    assert genres[:3] == ["Action", "Adventure", "Fantasy"]
    assert "Science Fiction" in genres


def test_genre_word_in_prose_is_not_a_tag():
    """“war on crime” in an overview must not create a War genre."""
    tags = (
        "the dark knight begins his war on crime. "
        "action crime drama thriller gotham vigilante batman christianbale"
    )
    genres = derive_genres(tags)
    assert "War" not in genres
    assert {"Action", "Crime"} <= set(genres)


def test_derive_overview_stops_before_genre_block():
    tags = (
        "a cryptic message from bond's past sends him on a trail. "
        "action adventure crime spy danielcraig"
    )
    overview = derive_overview(tags)
    assert overview.startswith("A cryptic message")
    assert "action adventure" not in overview


def test_derive_fields_handles_empty_and_missing():
    assert derive_fields("") == ([], "")
    assert derive_fields(None) == ([], "")
    assert derive_fields("no genres here at all")[0] == []


def test_catalogue_is_deduplicated_and_typed():
    cat = load_catalogue()
    assert cat.df["movie_id"].is_unique
    assert len(cat) == cat.df["movie_id"].nunique()
    assert cat.df["title"].notna().all()


# ── Search ───────────────────────────────────────────────────────────────────
def test_search_is_case_insensitive_and_partial():
    cat = load_catalogue()
    lower = search_movies(cat, "batman")
    upper = search_movies(cat, "BATMAN")
    assert len(lower) > 0
    assert set(lower["movie_id"]) == set(upper["movie_id"])


def test_search_ranks_prefix_matches_first():
    cat = load_catalogue()
    hits = search_movies(cat, "toy story")
    assert hits.iloc[0]["title"].lower().startswith("toy story")


def test_search_no_results_is_empty():
    cat = load_catalogue()
    assert search_movies(cat, "zzzzz-not-a-movie").empty


def test_search_empty_query_returns_nothing():
    cat = load_catalogue()
    assert search_movies(cat, "   ").empty


# ── Filters ──────────────────────────────────────────────────────────────────
def test_genre_filter_returns_only_matching(engine):
    out = apply_filters(engine.df, genres=["Horror"])
    assert len(out) > 0
    assert all("Horror" in g for g in out["genres"])


def test_multiple_genres_are_ored(engine):
    horror = set(apply_filters(engine.df, genres=["Horror"])["movie_id"])
    comedy = set(apply_filters(engine.df, genres=["Comedy"])["movie_id"])
    both = set(apply_filters(engine.df, genres=["Horror", "Comedy"])["movie_id"])
    assert both == horror | comedy


def test_combined_query_and_genre(engine):
    out = apply_filters(engine.df, query="toy", genres=["Animation"])
    assert len(out) > 0
    assert all("Animation" in g for g in out["genres"])
    assert all("toy" in t.lower() for t in out["title"])


def _frame_without_metadata(monkeypatch):
    """A catalogue built the way it looks when the raw TMDB files are absent."""
    from services import local_metadata
    from services.movie_service import _build_frame

    monkeypatch.setattr(local_metadata, "load_metadata", lambda: None)
    return _build_frame(
        pd.DataFrame(
            {
                "movie_id": [1, 2, 3],
                "title": ["Alpha", "Beta", "Gamma"],
                "tags": ["action space", "comedy romance", "horror slasher"],
            }
        )
    )


def test_unavailable_year_filter_is_ignored(monkeypatch):
    """No year data -> the filter must not silently empty the catalogue."""
    df = _frame_without_metadata(monkeypatch)
    assert df["year"].isna().all()
    assert len(apply_filters(df, year_range=(1950, 1960))) == len(df)


def test_unavailable_rating_filter_is_ignored(monkeypatch):
    df = _frame_without_metadata(monkeypatch)
    assert df["rating"].isna().all()
    assert len(apply_filters(df, min_rating=9.5)) == len(df)


def test_year_filter_applies_when_metadata_exists(engine):
    if engine.df["year"].isna().all():
        pytest.skip("no metadata in this checkout")
    out = apply_filters(engine.df, year_range=(2000, 2010))
    assert len(out) > 0
    assert out["year"].between(2000, 2010).all()


def test_rating_filter_applies_when_metadata_exists(engine):
    if engine.df["rating"].isna().all():
        pytest.skip("no metadata in this checkout")
    out = apply_filters(engine.df, min_rating=8.0)
    assert len(out) > 0
    assert (out["rating"] >= 8.0).all()


def test_empty_result_set(engine):
    out = apply_filters(engine.df, query="zzzzz-not-a-movie")
    assert out.empty


# ── Sorting & pagination ─────────────────────────────────────────────────────
def test_sort_by_title(engine):
    """Ascending title order, compared against pandas' own collation."""
    out = sort_movies(engine.df, "Title", descending=False)
    expected = engine.df["title"].sort_values(ascending=True, kind="stable").tolist()
    assert out["title"].tolist() == expected


def test_sort_descending_reverses_title_order(engine):
    asc = sort_movies(engine.df, "Title", descending=False)["title"].tolist()
    desc = sort_movies(engine.df, "Title", descending=True)["title"].tolist()
    assert desc == list(reversed(asc))


def test_unsupported_sort_falls_back_to_title(engine):
    """An unknown sort key must degrade to title order, not raise."""
    by_bogus = sort_movies(engine.df, "Nonexistent key", descending=False)
    by_title = sort_movies(engine.df, "Title", descending=False)
    assert by_bogus["movie_id"].tolist() == by_title["movie_id"].tolist()


def test_sort_by_rating_when_metadata_exists(engine):
    """With the TMDB metadata merged, rating is a real sort key."""
    if engine.df["rating"].isna().all():
        pytest.skip("no metadata in this checkout")
    out = sort_movies(engine.df, "Rating", descending=True)
    ratings = out["rating"].dropna().tolist()
    assert ratings == sorted(ratings, reverse=True)


def test_available_sort_keys_with_metadata(engine):
    """The shipped metadata cache provides year, rating and popularity."""
    if engine.df["rating"].isna().all():
        pytest.skip("no metadata in this checkout")
    assert set(available_sort_keys(engine)) == {"Title", "Release year", "Rating", "Popularity"}


def test_available_sort_keys_without_metadata(monkeypatch):
    """No raw files and no cache: only title sorting is offered."""
    df = _frame_without_metadata(monkeypatch)
    frame = type("C", (), {"df": df})
    assert available_sort_keys(frame) == ["Title"]


def test_pagination_slices_correctly(engine):
    first = paginate(engine.df, 1, 12)
    second = paginate(engine.df, 2, 12)
    assert len(first) == 12
    assert first.iloc[0]["movie_id"] != second.iloc[0]["movie_id"]
    assert set(first["movie_id"]).isdisjoint(set(second["movie_id"]))


def test_pagination_beyond_end_is_empty(engine):
    assert paginate(engine.df, 10_000, 12).empty


def test_pagination_page_zero_is_clamped(engine):
    assert len(paginate(engine.df, 0, 12)) == 12
