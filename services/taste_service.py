"""Taste profile built from explicit user actions.

Signals and their weights (documented in the UI as well):

    favourite flag on a saved movie   2.0
    watched flag on a saved movie     1.5
    saved in the watchlist            1.0
    a movie opened (view) event       0.5

Nothing is inferred from a single click. Personalised recommendations stay off
until the profile holds at least ``MIN_SIGNALS`` distinct movies.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from database import database

WEIGHTS = {"favorite": 2.0, "watched": 1.5, "saved": 1.0, "view": 0.5}
MIN_SIGNALS = 3


@dataclass
class TasteProfile:
    saved: int = 0
    favorites: int = 0
    watched: int = 0
    explored: int = 0
    genre_scores: dict[str, float] = field(default_factory=dict)
    top_genres: list[tuple[str, float]] = field(default_factory=list)
    avg_rating: float | None = None
    top_directors: list[tuple[str, int]] = field(default_factory=list)
    top_actors: list[tuple[str, int]] = field(default_factory=list)
    signal_ids: list[int] = field(default_factory=list)
    by_collection: dict[str, int] = field(default_factory=dict)

    @property
    def has_enough_data(self) -> bool:
        return len(self.signal_ids) >= MIN_SIGNALS

    @property
    def explanation(self) -> str:
        if not self.signal_ids:
            return (
                "No signals yet. Save a few movies (or mark some as watched/favourite) "
                "and this profile will build itself."
            )
        return (
            f"Built from {len(self.signal_ids)} distinct movies you interacted with. "
            "Each movie contributes its genres, weighted as: favourite 2.0, watched 1.5, "
            "saved 1.0, opened 0.5. No demographic data is used or stored."
        )


def build_profile(df: pd.DataFrame) -> TasteProfile:
    """Aggregate the SQLite watchlist and interaction log into a profile."""
    items = database.list_items()
    actions = database.interactions(limit=5000)

    genre_scores: Counter[str] = Counter()
    ratings: list[float] = []
    directors: Counter[str] = Counter()
    actors: Counter[str] = Counter()
    signals: dict[int, float] = {}

    index = df.set_index("movie_id")

    def add_movie(movie_id: int, weight: float) -> None:
        if movie_id not in index.index:
            return
        row = index.loc[movie_id]
        if isinstance(row, pd.DataFrame):  # duplicated id safety net
            row = row.iloc[0]
        for g in row["genres"]:
            genre_scores[g] += weight
        signals[movie_id] = max(signals.get(movie_id, 0.0), weight)
        rating = row["rating"]
        if pd.notna(rating):
            ratings.append(float(rating))
        director = row["director"] if "director" in row.index else None
        if isinstance(director, str) and director:
            directors[director] += 1
        cast = row["cast"] if "cast" in row.index else None
        if isinstance(cast, (list, tuple)):
            for actor in list(cast)[:3]:
                actors[str(actor)] += 1

    for item in items:
        weight = WEIGHTS["saved"]
        if item.get("favorite"):
            weight = max(weight, WEIGHTS["favorite"])
        if item.get("watched"):
            weight = max(weight, WEIGHTS["watched"])
        add_movie(int(item["movie_id"]), weight)

    for event in actions:
        if event["action"] == "view":
            add_movie(int(event["movie_id"]), WEIGHTS["view"])

    counts = database.counts()
    explored = len({int(e["movie_id"]) for e in actions})

    return TasteProfile(
        saved=counts["total"],
        favorites=counts["favorite"],
        watched=counts["watched"],
        explored=explored,
        genre_scores=dict(genre_scores),
        top_genres=genre_scores.most_common(10),
        avg_rating=(sum(ratings) / len(ratings)) if ratings else None,
        top_directors=directors.most_common(5),
        top_actors=actors.most_common(5),
        signal_ids=list(signals),
        by_collection=counts["by_collection"],
    )


def reset_profile() -> None:
    database.reset()


def genre_frame(profile: TasteProfile) -> pd.DataFrame:
    """Tidy frame for the genre charts (empty frame when no signals exist)."""
    if not profile.top_genres:
        return pd.DataFrame({"genre": [], "score": []})
    return pd.DataFrame(profile.top_genres, columns=["genre", "score"])


def timeline_frame() -> pd.DataFrame:
    """Saved-per-day counts, for the activity chart."""
    items = database.list_items()
    if not items:
        return pd.DataFrame({"date": [], "saved": []})
    frame = pd.DataFrame({"date": [str(i["added_at"])[:10] for i in items]})
    return frame.groupby("date").size().reset_index(name="saved")
