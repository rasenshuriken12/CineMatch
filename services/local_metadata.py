"""Rich metadata extracted from the raw TMDB files.

`movies_clean.csv` only carries `movie_id`, `title` and the `tags` soup, so the
app could not show a rating, a year or a runtime. The raw files that produced it
— `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` — hold all of that, and
they are already in the project (`data/raw/`).

This module extracts the useful columns once, writes a small cache next to the
dataset, and returns a frame keyed by `movie_id` that the catalogue merges in.
Everything downstream (year/rating/language filters, sorting, "Top rated" rows,
budget-vs-revenue, cast and director) is already written to use these columns
when they exist — they were simply always null before.

The credits file is 39 MB of JSON. Parsing it with `ast.literal_eval` takes
~15 s; `json.loads` on the same rows takes ~2 s and is exact. Either way the
result is cached, so this runs once per dataset.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import DATA_DIR, ROOT
from services import dataset_locator

CACHE_NAME = "metadata.csv"

COLUMNS = [
    "movie_id",
    "year",
    "release_date",
    "rating",
    "votes",
    "runtime",
    "language",
    "budget",
    "revenue",
    "popularity",
    "tagline",
    "status",
    "director",
    "cast",
    "keywords",
]


def _parse(value) -> list:
    """Decode a TMDB list column (JSON, occasionally Python repr)."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except ValueError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
    return parsed if isinstance(parsed, list) else []


def _names(value, limit: int | None = None) -> list[str]:
    """First `limit` names from a TMDB list column."""
    names = [
        str(item["name"])
        for item in _parse(value)
        if isinstance(item, dict) and item.get("name")
    ]
    return names[:limit] if limit else names


def _director(crew) -> str | None:
    for item in _parse(crew):
        if isinstance(item, dict) and item.get("job") == "Director" and item.get("name"):
            return str(item["name"])
    return None


def _read_credits(path: Path) -> pd.DataFrame:
    """Stream the credits file, keeping only id, top cast and director.

    `pd.read_csv` on this file peaks above a gigabyte (two columns of thousands
    of JSON objects each), which is enough to fail on a small machine.
    """
    ids: list[int] = []
    cast: list[str] = []
    directors: list[str | None] = []

    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                movie_id = int(row["movie_id"])
            except (KeyError, TypeError, ValueError):
                continue
            ids.append(movie_id)
            cast.append(", ".join(_names(row.get("cast"), limit=5)))
            directors.append(_director(row.get("crew")))

    frame = pd.DataFrame({"movie_id": ids, "cast": cast, "director": directors})
    return frame.drop_duplicates("movie_id")


def build(movies_path: Path, credits_path: Path) -> pd.DataFrame:
    """Extract the metadata frame from the two raw TMDB files."""
    movies = pd.read_csv(
        movies_path,
        usecols=[
            "id", "budget", "revenue", "runtime", "release_date",
            "original_language", "popularity", "vote_average", "vote_count",
            "tagline", "status", "keywords",
        ],
    )
    movies = movies.rename(columns={"id": "movie_id"})

    release = pd.to_datetime(movies["release_date"], errors="coerce")
    frame = pd.DataFrame(
        {
            "movie_id": pd.to_numeric(movies["movie_id"], errors="coerce"),
            "year": release.dt.year,
            "release_date": release.dt.strftime("%Y-%m-%d"),
            "rating": pd.to_numeric(movies["vote_average"], errors="coerce").round(1),
            "votes": pd.to_numeric(movies["vote_count"], errors="coerce"),
            "runtime": pd.to_numeric(movies["runtime"], errors="coerce"),
            "language": movies["original_language"].astype("string").str.lower(),
            "budget": pd.to_numeric(movies["budget"], errors="coerce"),
            "revenue": pd.to_numeric(movies["revenue"], errors="coerce"),
            "popularity": pd.to_numeric(movies["popularity"], errors="coerce").round(2),
            "tagline": movies["tagline"].astype("string"),
            "status": movies["status"].astype("string"),
            "keywords": movies["keywords"].map(lambda v: ", ".join(_names(v, limit=8))),
        }
    )

    credits = _read_credits(credits_path)
    merged = frame.merge(credits, on="movie_id", how="left")
    merged = merged.dropna(subset=["movie_id"])
    merged["movie_id"] = merged["movie_id"].astype(int)

    # Zero budget/revenue means "unknown" in TMDB, not "free".
    for column in ("budget", "revenue"):
        merged.loc[merged[column] <= 0, column] = pd.NA

    return merged[COLUMNS]


def _cache_path() -> Path:
    return DATA_DIR / "processed" / CACHE_NAME


def _is_stale(cache: Path, sources: tuple[Path, Path]) -> bool:
    if not cache.is_file():
        return True
    built = cache.stat().st_mtime
    return any(src.is_file() and src.stat().st_mtime > built for src in sources)


def _read_cache(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in ("language", "tagline", "status", "release_date"):
        if column in frame.columns:
            frame[column] = frame[column].astype("string")
    return frame


@st.cache_resource
def load_metadata() -> pd.DataFrame | None:
    """The metadata frame, or None when the raw files are not available.

    None is a supported state: the app falls back to the three columns in
    `movies_clean.csv` and hides the fields it cannot fill.
    """
    cache = _cache_path()
    raw = dataset_locator.find_raw_tmdb(ROOT)

    # A shipped cache is enough on its own: the raw files are only needed to
    # (re)build it. That is what lets the app carry ratings and runtimes without
    # the 44 MB of raw CSVs.
    if raw is None:
        if cache.is_file():
            try:
                return _read_cache(cache)
            except (OSError, ValueError):
                return None
        return None

    if not _is_stale(cache, raw):
        try:
            return _read_cache(cache)
        except (OSError, ValueError):
            pass  # unreadable cache: rebuild below

    try:
        frame = build(*raw)
    except (OSError, ValueError, KeyError, MemoryError):
        return None

    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
    except OSError:
        pass  # read-only checkout: keep the in-memory frame

    return frame


def availability(frame: pd.DataFrame | None) -> dict[str, bool]:
    """Which columns actually carry data, for the UI to gate on."""
    if frame is None or frame.empty:
        return {}
    return {
        column: bool(frame[column].notna().any())
        for column in COLUMNS
        if column != "movie_id"
    }
