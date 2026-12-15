"""Mood-based discovery.

Moods are mapped to the metadata this dataset actually has — genres (derived
from `tags`) and plot keywords (present as tokens inside `tags`) — through
explicit, documented rules. There is no ML mood classifier here and the UI
never claims one.

Each mood is a weighted genre set plus a keyword set. A movie scores:

    genre_score   = sum(weight for genres present) / sum(all weights)
    keyword_score = min(1.0, matched_keywords / keyword_target)
    score         = 0.65 * genre_score + 0.35 * keyword_score

Both halves are reported to the user, so a recommendation is always traceable
to a rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import GENRES

# Keywords are written the way the `tags` column stores them: multi-word phrases
# are joined ("timetravel"). Only tokens that actually occur in the catalogue are
# kept here — see tests/test_mood.py, which asserts every keyword is reachable.
MOOD_RULES: dict[str, dict] = {
    "Feel Good": {
        "genres": {"Comedy": 1.0, "Family": 0.8, "Music": 0.5},
        "keywords": ["friendship", "feelgood", "holiday", "summer", "teenager",
                     "highschool", "reunion", "friends", "smalltown", "wedding"],
        "blurb": "Warm, easy-going stories that leave you lighter than they found you.",
    },
    "Mind-Bending": {
        "genres": {"Science Fiction": 1.0, "Mystery": 0.9, "Thriller": 0.6},
        "keywords": ["timetravel", "virtualreality", "artificialintelligence",
                     "memory", "dream", "identity", "simulation", "alternate",
                     "twist", "subconscious"],
        "blurb": "Reality-bending plots that reward a second watch.",
    },
    "Suspenseful": {
        "genres": {"Thriller": 1.0, "Mystery": 0.7, "Crime": 0.7},
        "keywords": ["kidnapping", "investigation", "hostage", "chase", "stalker",
                     "conspiracy", "interrogation", "murder", "police", "fbi", "escape"],
        "blurb": "Tight, tense pacing that keeps the pressure on.",
    },
    "Emotional": {
        "genres": {"Drama": 1.0, "Romance": 0.6},
        "keywords": ["grief", "loss", "illness", "cancer", "sacrifice", "tragedy",
                     "mourning", "divorce", "friendship", "family", "death", "memory"],
        "blurb": "Character-first films built to move you.",
    },
    "Adventurous": {
        "genres": {"Adventure": 1.0, "Action": 0.6, "Fantasy": 0.5},
        "keywords": ["journey", "quest", "expedition", "treasure", "island",
                     "jungle", "exploration", "voyage", "mountain", "desert", "survival"],
        "blurb": "Big journeys, distant places, high stakes.",
    },
    "Inspirational": {
        "genres": {"Drama": 0.8, "History": 0.7, "Documentary": 0.6},
        "keywords": ["underdog", "biography", "coach", "teacher", "sport", "boxing",
                     "team", "triumph", "redemption", "mentor", "dream", "basedonnovel"],
        "blurb": "Stories about people who refuse to stay down.",
    },
    "Dark and Intense": {
        "genres": {"Horror": 1.0, "Thriller": 0.8, "Crime": 0.6, "War": 0.5},
        "keywords": ["serialkiller", "revenge", "violence", "drug", "gang", "torture",
                     "dystopia", "survival", "murder", "darkness", "abuse", "prison"],
        "blurb": "Heavy, unsettling material for a serious evening.",
    },
    "Lighthearted": {
        "genres": {"Comedy": 1.0, "Family": 0.7, "Animation": 0.6},
        "keywords": ["parody", "silly", "vacation", "party", "wedding", "comedy",
                     "slapstick", "satire", "teenager", "summer", "friends"],
        "blurb": "Low stakes, high spirits, zero homework.",
    },
    "Romantic": {
        "genres": {"Romance": 1.0, "Comedy": 0.5, "Drama": 0.4},
        "keywords": ["love", "romance", "wedding", "relationship", "dating", "kiss",
                     "couple", "valentine", "affair", "lovetriangle", "marriage"],
        "blurb": "Love stories from meet-cute to slow burn.",
    },
    "Mystery": {
        "genres": {"Mystery": 1.0, "Thriller": 0.6, "Crime": 0.5},
        "keywords": ["detective", "whodunit", "missing", "clue", "secret", "puzzle",
                     "investigation", "murder", "disappearance", "conspiracy"],
        "blurb": "Clues, suspects and a reveal you did not see coming.",
    },
}

_KEYWORD_TARGET = 4


@dataclass
class MoodMatch:
    movie_id: int
    title: str
    score: float
    genres: list[str] = field(default_factory=list)
    overview: str = ""
    matched_genres: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)

    def reason(self) -> str:
        bits = []
        if self.matched_genres:
            bits.append("genre match on " + ", ".join(self.matched_genres))
        if self.matched_keywords:
            bits.append("plot metadata mentions " + ", ".join(self.matched_keywords))
        return "; ".join(bits) if bits else "weak overall match"


def mood_names() -> list[str]:
    return list(MOOD_RULES)


def mood_blurb(mood: str) -> str:
    return MOOD_RULES.get(mood, {}).get("blurb", "")


def _keyword_hits(tags: str, keywords: list[str]) -> list[str]:
    hits = []
    for kw in keywords:
        if re.search(r"\b" + re.escape(kw) + r"\b", tags):
            hits.append(kw)
    return hits


def score_movie(tags: str, genres: list[str], mood: str) -> tuple[float, list[str], list[str]]:
    """Return (score, matched_genres, matched_keywords) for one movie."""
    rule = MOOD_RULES.get(mood)
    if not rule:
        return 0.0, [], []

    weights: dict[str, float] = rule["genres"]
    present = [g for g in genres if g in weights]
    genre_score = sum(weights[g] for g in present) / sum(weights.values()) if weights else 0.0

    kw_hits = _keyword_hits(tags, rule["keywords"])
    keyword_score = min(1.0, len(kw_hits) / _KEYWORD_TARGET)

    score = 0.65 * genre_score + 0.35 * keyword_score
    return score, present, kw_hits


# ── Precomputed scoring ──────────────────────────────────────────────────────
# Scoring 4,800 movies x 10 moods row-by-row costs ~8.5 s, which is unusable on a
# page with sliders. The same arithmetic is done once, vectorised, and cached per
# process: genre membership becomes a boolean matrix and each keyword becomes a
# single `str.contains` pass.
_SCORE_CACHE: dict[tuple[int, int], pd.DataFrame] = {}

_KEYWORD_TARGET = _KEYWORD_TARGET  # keep the constant defined above


def _keyword_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per keyword used by any mood.

    Built from an inverted index instead of one regex pass per keyword: 110
    `str.contains` scans cost ~5.5 s, while tokenising once and recording which
    rows each token appears in costs ~0.2 s. Tokens are matched exactly, which is
    what `\b<keyword>\b` did for this (alphanumeric, single-token) keyword list.
    """
    keywords = sorted({kw for rule in MOOD_RULES.values() for kw in rule["keywords"]})
    cleaned = (
        df["tags"].fillna("").astype(str).str.lower().str.replace(r"[^\w\s]", " ", regex=True)
    )

    postings: dict[str, list[int]] = {}
    for pos, text in enumerate(cleaned):
        for token in set(text.split()):
            postings.setdefault(token, []).append(pos)

    n = len(df)
    data = {}
    for kw in keywords:
        column = np.zeros(n, dtype=bool)
        rows = postings.get(kw)
        if rows:
            column[rows] = True
        data[kw] = column
    return pd.DataFrame(data, index=df.index)


def _genre_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per canonical genre."""
    return pd.DataFrame(
        [{g: g in gs for g in GENRES} for gs in df["genres"]], index=df.index
    )


def score_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Mood scores for every movie, computed once and cached per process."""
    key = (id(df), len(df))
    cached = _SCORE_CACHE.get(key)
    if cached is not None:
        return cached

    genres = _genre_matrix(df)
    keywords = _keyword_matrix(df)
    n = len(df)

    out: dict[str, np.ndarray] = {}
    for mood, rule in MOOD_RULES.items():
        weights: dict[str, float] = rule["genres"]
        total = sum(weights.values()) or 1.0
        genre_score = np.zeros(n, dtype=float)
        for genre, weight in weights.items():
            if genre in genres.columns:
                genre_score += genres[genre].to_numpy(dtype=float) * weight
        genre_score /= total

        hits = np.zeros(n, dtype=float)
        for kw in rule["keywords"]:
            if kw in keywords.columns:
                hits += keywords[kw].to_numpy(dtype=float)
        keyword_score = np.minimum(1.0, hits / _KEYWORD_TARGET)

        out[mood] = 0.65 * genre_score + 0.35 * keyword_score

    matrix = pd.DataFrame(out, index=df.index)
    _SCORE_CACHE[key] = matrix
    return matrix


def clear_cache() -> None:
    """Drop cached scores (used by tests after swapping catalogues)."""
    _SCORE_CACHE.clear()


def discover(
    df: pd.DataFrame,
    mood: str,
    *,
    k: int = 12,
    min_score: float = 0.35,
    allowed_ids: set[int] | None = None,
) -> list[MoodMatch]:
    """Rank the catalogue for one mood.

    `min_score` keeps genuinely weak matches out: a movie that touches a single
    low-weight genre should not appear just to fill the grid. Reasons are built
    for the selected rows only, from the same rule that produced the score.
    """
    if mood not in MOOD_RULES:
        return []

    scores = score_matrix(df)[mood]
    mask = scores >= min_score
    if allowed_ids is not None:
        mask &= df["movie_id"].isin(list(allowed_ids))

    top = scores[mask].sort_values(ascending=False, kind="stable").head(k)
    if top.empty:
        return []

    out: list[MoodMatch] = []
    for index, score in top.items():
        row = df.loc[index]
        _score, present, kws = score_movie(str(row["tags"]), list(row["genres"]), mood)
        out.append(
            MoodMatch(
                movie_id=int(row["movie_id"]),
                title=str(row["title"]),
                score=round(float(score), 4),
                genres=list(row["genres"]),
                overview=str(row["overview"]),
                matched_genres=present,
                matched_keywords=kws,
            )
        )
    return out


def coverage(df: pd.DataFrame, min_score: float = 0.35) -> dict[str, int]:
    """How many movies each mood can serve — used to hide dead mood cards."""
    matrix = score_matrix(df)
    return {mood: int((matrix[mood] >= min_score).sum()) for mood in MOOD_RULES}
