"""Recommendation orchestration.

One place where the engine, the user's filters and the watchlist meet, so no
page re-implements ranking. The engine keeps its own ordering; filters are
applied to the candidate list before truncation, and diversity re-ranking is an
explicit, optional step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from config import DEFAULT_TOP_N
from models.recommendation_engine import RecommendationEngine, Scored


@dataclass
class Recommendation:
    movie_id: int
    title: str
    score: float
    genres: list[str] = field(default_factory=list)
    overview: str = ""
    reasons: list[str] = field(default_factory=list)
    year: int | None = None
    rating: float | None = None
    poster_path: str | None = None
    rank: int = 0


def _row_facts(engine: RecommendationEngine, movie_id: int) -> dict:
    row = engine.row(movie_id)
    return {
        "genres": list(row["genres"]),
        "overview": str(row["overview"]),
        "year": row["year"] if pd.notna(row["year"]) else None,
        "rating": row["rating"] if pd.notna(row["rating"]) else None,
        "poster_path": row["poster_path"] if pd.notna(row["poster_path"]) else None,
    }


def recommend(
    engine: RecommendationEngine,
    movie_id: int,
    k: int = DEFAULT_TOP_N,
    *,
    genres: list[str] | None = None,
    min_rating: float | None = None,
    diversify: bool = True,
    exclude_ids: set[int] | None = None,
) -> list[Recommendation]:
    """Return up to `k` recommendations for `movie_id`.

    Candidates are over-sampled (4x) before filtering so that a genre or rating
    filter still leaves a full page of results.
    """
    if not engine.has_movie(movie_id):
        raise KeyError(f"Unknown movie_id {movie_id!r}")

    wanted = [g for g in (genres or []) if g]
    oversample = max(k * 4, 40)
    candidates = engine.similar(movie_id, k=oversample, exclude_ids=exclude_ids)

    if wanted:
        candidates = [c for c in candidates if any(g in c.genres for g in wanted)]

    if min_rating is not None:
        rated = []
        for c in candidates:
            rating = engine.row(c.movie_id)["rating"]
            if pd.notna(rating) and float(rating) >= float(min_rating):
                rated.append(c)
        candidates = rated

    if diversify:
        candidates = engine.diversify(candidates, k)

    out: list[Recommendation] = []
    for rank, cand in enumerate(candidates[:k], start=1):
        facts = _row_facts(engine, cand.movie_id)
        out.append(
            Recommendation(
                movie_id=cand.movie_id,
                title=cand.title,
                score=cand.score,
                reasons=engine.explain(movie_id, cand),
                rank=rank,
                **facts,
            )
        )
    return out


def original_ranking(
    engine: RecommendationEngine, movie_id: int, k: int = DEFAULT_TOP_N
) -> list[Recommendation]:
    """The untouched similarity ordering, for the before/after comparison view."""
    return recommend(engine, movie_id, k, diversify=False)


def personalised(
    engine: RecommendationEngine,
    liked_ids: list[int],
    k: int = DEFAULT_TOP_N,
    *,
    exclude_ids: set[int] | None = None,
) -> list[Recommendation]:
    """Rank by affinity to a set of liked movies (used by My Taste and Home)."""
    scored: list[Scored] = engine.rank_for_profile(liked_ids, k=k, exclude_ids=exclude_ids)
    out: list[Recommendation] = []
    for rank, cand in enumerate(scored, start=1):
        facts = _row_facts(engine, cand.movie_id)
        reasons = []
        shared = engine.shared_terms(liked_ids[0], cand.movie_id, n=3) if liked_ids else []
        if shared:
            reasons.append("Close to your saved titles on: " + ", ".join(shared))
        reasons.append(f"Affinity {cand.score:.3f} to the average of {len(liked_ids)} saved titles")
        out.append(
            Recommendation(
                movie_id=cand.movie_id,
                title=cand.title,
                score=cand.score,
                reasons=reasons,
                rank=rank,
                **facts,
            )
        )
    return out


def resolve(engine: RecommendationEngine, query: str, limit: int = 20) -> pd.DataFrame:
    """Case-insensitive partial-title lookup used by every search box."""
    q = (query or "").strip().lower()
    if not q:
        return engine.df.head(0)
    df = engine.df
    mask = df["title_lower"].str.contains(q, regex=False, na=False)
    hits = df.loc[mask]
    if hits.empty:
        return hits
    starts = hits["title_lower"].str.startswith(q)
    return hits.assign(_s=starts).sort_values(["_s", "title"], ascending=[False, True]).drop(columns="_s").head(limit)


def surprise_me(
    engine: RecommendationEngine,
    *,
    genre: str | None = None,
    min_rating: float | None = None,
    exclude_ids: set[int] | None = None,
    nonce: int = 0,
) -> pd.Series | None:
    """Pick one movie pseudo-randomly from the filtered catalogue.

    The nonce comes from the caller's session state, so pressing "Surprise me"
    again moves to a different movie instead of returning the same one. The
    choice is deterministic for a given (nonce, filters) pair, which makes it
    testable.
    """
    df = engine.df
    mask = pd.Series(True, index=df.index)

    if genre:
        mask &= df["genres"].map(lambda gs: genre in gs)
    if min_rating is not None and df["rating"].notna().any():
        mask &= df["rating"] >= float(min_rating)

    pool = df.loc[mask]
    if exclude_ids:
        pool = pool.loc[~pool["movie_id"].isin(list(exclude_ids))]

    # A short, plot-bearing overview makes a better "surprise" card.
    rich = pool.loc[pool["overview"].str.len() >= 80]
    if len(rich) >= 20:
        pool = rich

    if pool.empty:
        return None

    import hashlib

    seed = int(hashlib.md5(f"{nonce}|{genre}|{min_rating}".encode()).hexdigest()[:8], 16)
    return pool.iloc[seed % len(pool)]
