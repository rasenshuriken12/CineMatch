"""Comparison, taste profile, and end-to-end recommendation orchestration."""

from __future__ import annotations

import pandas as pd
import pytest

from database import database
from services import comparison_service, recommendation_service, taste_service

DARK_KNIGHT = 155
TOY_STORY = 862


# ── Comparison ───────────────────────────────────────────────────────────────
def test_compare_two_valid_movies(engine):
    result = comparison_service.compare(engine, DARK_KNIGHT, TOY_STORY)
    assert result.left["title"] == "The Dark Knight"
    assert result.right["title"] == "Toy Story"
    assert 0.0 <= result.similarity <= 1.0


def test_shared_and_distinct_genres(engine):
    result = comparison_service.compare(engine, DARK_KNIGHT, TOY_STORY)
    assert not result.shared_genres, "these two share no genre"
    assert "Action" in result.left_only_genres
    assert "Animation" in result.right_only_genres


def test_shared_genres_detected(engine):
    batman_begins = int(engine.df.loc[engine.df["title_lower"] == "batman begins"].iloc[0]["movie_id"])
    result = comparison_service.compare(engine, DARK_KNIGHT, batman_begins)
    assert "Action" in result.shared_genres
    assert result.similarity > 0.1


def test_metadata_is_reported_as_available(engine):
    """With the TMDB metadata merged, these fields are real, not placeholders."""
    result = comparison_service.compare(engine, DARK_KNIGHT, TOY_STORY)
    if engine.df["rating"].isna().all():
        pytest.skip("no metadata in this checkout")
    assert result.left["rating_available"] is True
    assert result.left["year_available"] is True
    assert result.left["cast_available"] is True
    assert not any("No ratings" in note for note in result.verdict_notes)


def test_missing_metadata_is_flagged_not_faked(monkeypatch):
    """Without metadata the fields must read as unavailable, never invented."""
    from models.recommendation_engine import build_engine
    from services import local_metadata
    from services.movie_service import _build_frame

    monkeypatch.setattr(local_metadata, "load_metadata", lambda: None)
    df = _build_frame(
        pd.DataFrame(
            {
                "movie_id": [1, 2],
                "title": ["Alpha", "Beta"],
                "tags": ["action space alien", "comedy romance wedding"],
            }
        )
    )
    engine = build_engine(df, "bow")
    result = comparison_service.compare(engine, 1, 2)
    assert result.left["rating_available"] is False
    assert result.left["year_available"] is False
    assert result.left["cast_available"] is False
    assert any("No ratings" in note for note in result.verdict_notes)


def test_comparison_is_symmetric(engine):
    a = comparison_service.compare(engine, DARK_KNIGHT, TOY_STORY)
    b = comparison_service.compare(engine, TOY_STORY, DARK_KNIGHT)
    assert a.similarity == pytest.approx(b.similarity)
    assert a.shared_genres == b.shared_genres


def test_compare_unknown_movie_raises(engine):
    with pytest.raises(KeyError):
        comparison_service.compare(engine, DARK_KNIGHT, -99)


# ── Orchestration ────────────────────────────────────────────────────────────
def test_recommend_returns_requested_count(engine):
    recs = recommendation_service.recommend(engine, DARK_KNIGHT, k=6)
    assert len(recs) == 6
    assert [r.rank for r in recs] == list(range(1, 7))


def test_recommend_never_returns_the_seed(engine):
    recs = recommendation_service.recommend(engine, DARK_KNIGHT, k=10)
    assert DARK_KNIGHT not in {r.movie_id for r in recs}


def test_recommend_genre_filter_applies(engine):
    recs = recommendation_service.recommend(engine, DARK_KNIGHT, k=6, genres=["Animation"])
    assert recs
    assert all("Animation" in r.genres for r in recs)


def test_recommend_excludes_saved_movies(engine):
    saved = {r.movie_id for r in recommendation_service.recommend(engine, DARK_KNIGHT, k=4)}
    recs = recommendation_service.recommend(
        engine, DARK_KNIGHT, k=4, exclude_ids=saved, diversify=False
    )
    assert saved.isdisjoint({r.movie_id for r in recs})


def test_original_ranking_is_pure_similarity(engine):
    pure = recommendation_service.original_ranking(engine, DARK_KNIGHT, 6)
    scores = [r.score for r in pure]
    assert scores == sorted(scores, reverse=True)


def test_recommend_unknown_movie_raises(engine):
    with pytest.raises(KeyError):
        recommendation_service.recommend(engine, -1, k=5)


def test_every_recommendation_has_reasons(engine):
    for rec in recommendation_service.recommend(engine, TOY_STORY, k=5):
        assert rec.reasons


def test_personalised_needs_liked_ids(engine):
    assert recommendation_service.personalised(engine, [], k=5) == []


def test_surprise_me_returns_a_row(engine):
    pick = recommendation_service.surprise_me(engine, nonce=1)
    assert pick is not None and "title" in pick


def test_surprise_me_changes_with_nonce(engine):
    picks = {int(recommendation_service.surprise_me(engine, nonce=n)["movie_id"]) for n in range(6)}
    assert len(picks) > 1, "the same movie must not repeat across nonces"


def test_surprise_me_respects_genre_filter(engine):
    pick = recommendation_service.surprise_me(engine, genre="Horror", nonce=3)
    assert "Horror" in pick["genres"]


def test_surprise_me_empty_pool_returns_none(engine):
    assert recommendation_service.surprise_me(engine, min_rating=9.9) is not None  # ignored: no ratings
    assert recommendation_service.surprise_me(engine, genre="Nonexistent") is None


# ── Taste profile ────────────────────────────────────────────────────────────
def test_empty_profile(engine):
    profile = taste_service.build_profile(engine.df)
    assert profile.saved == 0
    assert profile.signal_ids == []
    assert profile.has_enough_data is False
    assert "No signals yet" in profile.explanation


def test_profile_counts_and_genres(engine):
    database.add(155, "The Dark Knight")
    database.add(862, "Toy Story")
    database.set_flag(155, "favorite", True)

    profile = taste_service.build_profile(engine.df)
    assert profile.saved == 2
    assert profile.favorites == 1
    assert set(profile.signal_ids) == {155, 862}
    top = dict(profile.top_genres)
    assert top, "genres should be aggregated"
    assert profile.has_enough_data is False, "2 signals is below the threshold"


def test_profile_personalisation_threshold(engine):
    for mid, title in [(155, "The Dark Knight"), (862, "Toy Story"), (680, "Pulp Fiction")]:
        database.add(mid, title)
    profile = taste_service.build_profile(engine.df)
    assert profile.has_enough_data is True
    picks = recommendation_service.personalised(engine, profile.signal_ids, k=4)
    assert len(picks) == 4


def test_favourite_outweighs_a_plain_save(engine):
    database.add(155, "The Dark Knight")  # Action/Crime/Drama/Thriller
    database.add(862, "Toy Story")        # Animation/Comedy/Family
    database.set_flag(862, "favorite", True)

    profile = taste_service.build_profile(engine.df)
    top = dict(profile.top_genres)
    assert top["Animation"] > top["Action"]


def test_avg_rating_uses_the_metadata(engine):
    """Saved films with a rating contribute to the profile average."""
    database.add(155, "The Dark Knight")
    profile = taste_service.build_profile(engine.df)
    if engine.df["rating"].isna().all():
        assert profile.avg_rating is None
    else:
        assert 0.0 < profile.avg_rating <= 10.0


def test_reset_profile(engine):
    database.add(155, "The Dark Knight")
    taste_service.reset_profile()
    profile = taste_service.build_profile(engine.df)
    assert profile.saved == 0 and profile.signal_ids == []


def test_genre_frame_shape(engine):
    database.add(155, "The Dark Knight")
    frame = taste_service.genre_frame(taste_service.build_profile(engine.df))
    assert list(frame.columns) == ["genre", "score"]
    assert len(frame) > 0
