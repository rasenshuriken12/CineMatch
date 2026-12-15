"""Side-by-side movie comparison.

Only comparable facts are compared. Where the catalogue has no value (year,
rating, runtime, language, cast, director) the field is reported as
`available: False` and the UI renders "Not in dataset" rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from models.recommendation_engine import RecommendationEngine


@dataclass
class ComparisonResult:
    left: dict
    right: dict
    shared_genres: list[str] = field(default_factory=list)
    left_only_genres: list[str] = field(default_factory=list)
    right_only_genres: list[str] = field(default_factory=list)
    similarity: float = 0.0
    shared_terms: list[str] = field(default_factory=list)
    shared_cast: list[str] = field(default_factory=list)
    verdict_notes: list[str] = field(default_factory=list)


def _present(value) -> bool:
    """True when a metadata value is genuinely available."""
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    if isinstance(value, (list, tuple)) and not len(value):
        return False
    return True


def _facts(row: pd.Series) -> dict:
    """Extract one movie's comparable facts, flagging what is unavailable."""
    facts = {
        "movie_id": int(row["movie_id"]),
        "title": str(row["title"]),
        "genres": list(row["genres"]),
        "overview": str(row["overview"]),
    }
    for key in ("year", "rating", "runtime", "language", "cast", "director", "poster_path"):
        value = row[key] if key in row.index else None
        facts[key] = value
        facts[f"{key}_available"] = _present(value)
    return facts


def compare(engine: RecommendationEngine, left_id: int, right_id: int) -> ComparisonResult:
    """Build the comparison payload for two movie ids."""
    left_row = engine.row(left_id)
    right_row = engine.row(right_id)

    left = _facts(left_row)
    right = _facts(right_row)

    lg, rg = set(left["genres"]), set(right["genres"])
    shared = sorted(lg & rg)
    left_only = sorted(lg - rg)
    right_only = sorted(rg - lg)

    similarity = engine.similarity(left_id, right_id)
    terms = engine.shared_terms(left_id, right_id, n=6)

    # Cast comparison is only meaningful when enrichment supplied real names.
    shared_cast: list[str] = []
    if left["cast_available"] and right["cast_available"]:
        lc = {str(c).strip().lower() for c in (left["cast"] or [])}
        rc = {str(c).strip().lower() for c in (right["cast"] or [])}
        shared_cast = sorted(c for c in (lc & rc) if c)

    notes: list[str] = []
    if similarity >= 0.25:
        notes.append("Very close neighbours in the tag space — expect overlapping themes.")
    elif similarity >= 0.10:
        notes.append("Moderately related: some shared themes, different execution.")
    else:
        notes.append("Distant in the tag space: these films share little metadata.")
    if not shared:
        notes.append("No shared genres — the similarity comes from plot keywords and cast.")
    if not left["rating_available"] or not right["rating_available"]:
        notes.append("No ratings in this dataset, so no 'better' verdict is offered.")

    return ComparisonResult(
        left=left,
        right=right,
        shared_genres=shared,
        left_only_genres=left_only,
        right_only_genres=right_only,
        similarity=similarity,
        shared_terms=terms,
        shared_cast=shared_cast,
        verdict_notes=notes,
    )
