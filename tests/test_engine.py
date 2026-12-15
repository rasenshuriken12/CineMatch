"""Recommendation engine: ranking, filtering, diversity, explainability."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import model_loader
from models.recommendation_engine import build_engine

DARK_KNIGHT = 155
TOY_STORY = 862


def _movie_id(engine, title: str) -> int:
    return int(engine.df.loc[engine.df["title_lower"] == title.lower()].iloc[0]["movie_id"])


# ── Loading ──────────────────────────────────────────────────────────────────
def test_engine_loads_full_catalogue(engine):
    assert len(engine) > 4000
    assert engine.df["movie_id"].is_unique
    assert engine.source in {"bow", "tfidf", "legacy-similarity"}


def test_default_engine_is_the_notebook_recipe(engine):
    """The shipped default must be the trained configuration, not a replacement."""
    assert engine.source == "bow"
    assert engine.matrix.shape[1] == 5000


def test_bow_matches_notebook_cosine_exactly(engine):
    """Parity check against the notebook's literal cosine_similarity call."""
    df = engine.df
    cv = CountVectorizer(max_features=5000, stop_words="english")
    dense = cv.fit_transform(df["tags"].astype(str)).toarray()

    for movie_id in (155, 862):
        pos = engine.by_id[movie_id]
        expected = cosine_similarity(dense[pos : pos + 1], dense).ravel()
        assert np.allclose(engine.scores(movie_id), expected, atol=1e-9)


def test_tfidf_engine_is_available_and_differs(engine):
    alt = build_engine(engine.df, "tfidf")
    assert alt.source == "tfidf"
    a = {r.movie_id for r in engine.similar(862, k=10)}
    b = {r.movie_id for r in alt.similar(862, k=10)}
    assert a != b, "the two weightings should not be identical"
    assert len(a & b) >= 3, "but they should still be the same model family"


def test_unknown_method_raises(engine):
    with pytest.raises(ValueError):
        build_engine(engine.df, "word2vec")


def test_similarity_row_is_self_one(engine):
    sims = engine.scores(DARK_KNIGHT)
    pos = engine.by_id[DARK_KNIGHT]
    assert sims[pos] == pytest.approx(1.0, abs=1e-5)
    assert sims.max() <= 1.0 + 1e-5


def test_similarity_is_symmetric(engine):
    a = engine.similarity(DARK_KNIGHT, TOY_STORY)
    b = engine.similarity(TOY_STORY, DARK_KNIGHT)
    assert a == pytest.approx(b, abs=1e-6)


# ── Neighbours ───────────────────────────────────────────────────────────────
def test_similar_returns_requested_count_and_excludes_self(engine):
    recs = engine.similar(DARK_KNIGHT, k=10)
    assert len(recs) == 10
    assert all(r.movie_id != DARK_KNIGHT for r in recs)
    assert len({r.movie_id for r in recs}) == len(recs)


def test_similar_scores_are_descending(engine):
    scores = [r.score for r in engine.similar(TOY_STORY, k=15)]
    assert scores == sorted(scores, reverse=True)


def test_similar_ids_all_exist_in_catalogue(engine):
    for rec in engine.similar(TOY_STORY, k=12):
        assert engine.has_movie(rec.movie_id)


def test_sequel_is_top_recommendation_for_toy_story(engine):
    titles = [r.title for r in engine.similar(TOY_STORY, k=3)]
    assert any("Toy Story" in t for t in titles), titles


def test_unknown_movie_raises(engine):
    with pytest.raises(KeyError):
        engine.similar(-1, k=5)
    with pytest.raises(KeyError):
        engine.similarity(-1, DARK_KNIGHT)


def test_exclude_ids_are_respected(engine):
    first = engine.similar(DARK_KNIGHT, k=5)
    banned = {first[0].movie_id}
    recs = engine.similar(DARK_KNIGHT, k=5, exclude_ids=banned)
    assert banned.isdisjoint({r.movie_id for r in recs})
    assert len(recs) == 5


def test_allowed_ids_restricts_results(engine):
    pool = {r.movie_id for r in engine.similar(TOY_STORY, k=30)}
    allowed = set(list(pool)[:4])
    recs = engine.similar(TOY_STORY, k=10, allowed_ids=allowed)
    assert {r.movie_id for r in recs} <= allowed


def test_min_score_filters_weak_matches(engine):
    recs = engine.similar(TOY_STORY, k=50, min_score=0.2)
    assert all(r.score > 0.2 for r in recs)


# ── Diversity ────────────────────────────────────────────────────────────────
def test_diversify_keeps_anchor_and_length(engine):
    base = engine.similar(TOY_STORY, k=12)
    div = engine.diversify(base, k=8)
    assert len(div) == 8
    assert div[0].movie_id == base[0].movie_id, "top match must stay first"
    assert len({d.movie_id for d in div}) == len(div)


def test_diversify_never_invents_movies(engine):
    base = engine.similar(DARK_KNIGHT, k=10)
    allowed = {r.movie_id for r in base}
    assert {d.movie_id for d in engine.diversify(base, 6)} <= allowed


def test_diversify_with_lam_one_is_identity(engine):
    base = engine.similar(TOY_STORY, k=8)
    same = engine.diversify(base, 8, lam=1.0, max_per_genre=None, relevance_floor=0.0)
    assert [r.movie_id for r in same] == [r.movie_id for r in base]


def test_diversify_handles_empty_input(engine):
    assert engine.diversify([], 5) == []


def test_diversify_reduces_genre_repetition(engine):
    """On a franchise-heavy seed the diversified list should vary more."""
    base = engine.similar(DARK_KNIGHT, k=12)
    div = engine.diversify(base, 6)

    def top_genre_share(items):
        counts: dict[str, int] = {}
        for item in items:
            for g in item.genres:
                counts[g] = counts.get(g, 0) + 1
        return max(counts.values()) / max(1, len(items))

    assert top_genre_share(div) <= top_genre_share(base[:6]) + 1e-9


# ── Explainability ───────────────────────────────────────────────────────────
def test_shared_terms_are_real_tag_tokens(engine):
    rec = engine.similar(DARK_KNIGHT, k=1)[0]
    terms = engine.shared_terms(DARK_KNIGHT, rec.movie_id, n=3)
    assert terms, "expected overlapping tag vocabulary between sequels"
    tags = engine.row(rec.movie_id)["tags"]
    assert all(term in tags for term in terms)


def test_explain_mentions_genres_and_score(engine):
    rec = engine.similar(DARK_KNIGHT, k=1)[0]
    reasons = engine.explain(DARK_KNIGHT, rec)
    assert any("genre" in r.lower() for r in reasons)
    assert any("similarity" in r.lower() for r in reasons)


def test_shared_genres_are_symmetric(engine):
    rec = engine.similar(TOY_STORY, k=1)[0]
    assert engine.shared_genres(TOY_STORY, rec.movie_id) == engine.shared_genres(
        rec.movie_id, TOY_STORY
    )


# ── Profile ranking ──────────────────────────────────────────────────────────
def test_rank_for_profile_excludes_liked_movies(engine):
    liked = [TOY_STORY, _movie_id(engine, "Toy Story 2")]
    recs = engine.rank_for_profile(liked, k=6)
    assert len(recs) == 6
    assert not ({r.movie_id for r in recs} & set(liked))


def test_rank_for_profile_empty_profile(engine):
    assert engine.rank_for_profile([], k=5) == []


def test_rank_for_profile_ignores_unknown_ids(engine):
    recs = engine.rank_for_profile([-5, -6], k=3)
    assert recs == []


# ── Legacy artifact compatibility ────────────────────────────────────────────
def test_legacy_pickles_are_loaded_when_present(tmp_path, monkeypatch):
    """The original app's movies.pkl + similarity.pkl must still work."""
    df = pd.DataFrame(
        {
            "title": ["Alpha", "Beta", "Gamma"],
            "tags": ["space action", "space adventure", "romance comedy"],
        }
    )
    sim = np.array(
        [[1.0, 0.8, 0.1], [0.8, 1.0, 0.05], [0.1, 0.05, 1.0]], dtype=np.float32
    )
    (tmp_path / "movies.pkl").write_bytes(pickle.dumps(df))
    (tmp_path / "similarity.pkl").write_bytes(pickle.dumps(sim))

    engine = model_loader._load_legacy(tmp_path)
    assert engine is not None
    assert engine.source == "legacy-similarity"
    assert len(engine) == 3

    recs = engine.similar(0, k=2)
    assert recs[0].title == "Beta"
    assert recs[0].score == pytest.approx(0.8)
    assert engine.similarity(0, 1) == pytest.approx(0.8)


def test_legacy_loader_returns_none_without_artifacts(tmp_path):
    assert model_loader._load_legacy(tmp_path) is None


def test_legacy_loader_rejects_mismatched_matrix(tmp_path):
    df = pd.DataFrame({"title": ["A", "B"], "tags": ["x", "y"]})
    (tmp_path / "movies.pkl").write_bytes(pickle.dumps(df))
    (tmp_path / "similarity.pkl").write_bytes(pickle.dumps(np.eye(5)))
    assert model_loader._load_legacy(tmp_path) is None
