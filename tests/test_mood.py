"""Mood mapping: rules, coverage, scoring and empty states."""

from __future__ import annotations

import re

import pandas as pd

from services import mood_service


def test_all_ten_moods_exist():
    assert len(mood_service.mood_names()) == 10


def test_every_keyword_exists_in_the_catalogue(engine):
    """A keyword that never occurs is dead weight — catch typos in the rules."""
    corpus = " ".join(engine.df["tags"].tolist())
    missing = {
        mood: [kw for kw in rule["keywords"] if not re.search(rf"\b{re.escape(kw)}\b", corpus)]
        for mood, rule in mood_service.MOOD_RULES.items()
    }
    missing = {m: k for m, k in missing.items() if k}
    assert not missing, f"unreachable mood keywords: {missing}"


def test_every_mood_has_results(engine):
    for mood in mood_service.mood_names():
        assert mood_service.discover(engine.df, mood, k=5), mood


def test_mood_cards_have_copy():
    for mood in mood_service.mood_names():
        assert mood_service.mood_blurb(mood)


def test_unknown_mood_returns_empty(engine):
    assert mood_service.discover(engine.df, "Nonexistent Mood") == []


def test_scores_are_bounded_and_sorted(engine):
    results = mood_service.discover(engine.df, "Mind-Bending", k=15)
    scores = [m.score for m in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_matches_always_carry_a_reason(engine):
    for match in mood_service.discover(engine.df, "Romantic", k=10):
        assert match.matched_genres or match.matched_keywords
        assert match.reason() != "weak overall match"


def test_genre_only_match_is_excluded_by_threshold():
    """A film that merely touches one low-weight genre must not pass."""
    tags = "a quiet story. drama"
    score, genres, kws = mood_service.score_movie(tags, ["Drama"], "Romantic")
    assert score < 0.35
    assert genres == ["Drama"] and kws == []


def test_strong_match_scores_high():
    tags = (
        "two strangers fall in love. romance comedy love romance wedding "
        "relationship dating kiss couple"
    )
    score, genres, kws = mood_service.score_movie(tags, ["Romance", "Comedy"], "Romantic")
    assert score > 0.85
    assert "love" in kws


def test_allowed_ids_restricts_pool(engine):
    allowed = {155, 862, 680}
    results = mood_service.discover(engine.df, "Suspenseful", k=20, allowed_ids=allowed)
    assert {m.movie_id for m in results} <= allowed


def test_coverage_counts_are_positive(engine):
    coverage = mood_service.coverage(engine.df)
    assert set(coverage) == set(mood_service.mood_names())
    assert all(v > 0 for v in coverage.values())


def test_mood_discovery_is_deterministic(engine):
    first = [m.movie_id for m in mood_service.discover(engine.df, "Feel Good", k=8)]
    second = [m.movie_id for m in mood_service.discover(engine.df, "Feel Good", k=8)]
    assert first == second


def test_empty_dataframe_yields_no_results():
    empty = pd.DataFrame(columns=["movie_id", "title", "tags", "genres", "overview"])
    assert mood_service.discover(empty, "Feel Good") == []


def test_cached_scores_match_the_reference_formula(engine):
    """The fast path and `score_movie` must agree exactly, or reasons drift."""
    matrix = mood_service.score_matrix(engine.df)
    worst = 0.0
    for mood in mood_service.mood_names():
        for i in range(0, len(engine.df), 250):
            row = engine.df.iloc[i]
            expected, _g, _k = mood_service.score_movie(
                str(row["tags"]), list(row["genres"]), mood
            )
            worst = max(worst, abs(expected - matrix[mood].iloc[i]))
    assert worst < 1e-9, f"cached scores drift from the formula by {worst}"


def test_coverage_agrees_with_discover(engine):
    """A mood's coverage count must equal what discover() can actually return."""
    coverage = mood_service.coverage(engine.df)
    for mood in mood_service.mood_names():
        results = mood_service.discover(engine.df, mood, k=100_000)
        assert len(results) == coverage[mood], mood


def test_score_matrix_is_cached(engine):
    first = mood_service.score_matrix(engine.df)
    second = mood_service.score_matrix(engine.df)
    assert first is second, "the matrix should be computed once per catalogue"
