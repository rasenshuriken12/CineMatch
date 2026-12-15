"""Movie catalogue: loading, cleaning, and metadata derivation.

The shipped dataset (`data/movies_clean.csv`) has exactly three columns:

    movie_id : int    TMDB identifier
    title    : str    display title
    tags     : str    the classic "soup": <overview> <genres> <keywords> <cast> <director>

Because only `title` and `tags` carry human-readable information, structured
fields are *derived*, never invented:

* genres   -> matched against the canonical TMDB genre vocabulary inside `tags`
* overview -> the prose that precedes the genre block inside `tags`

Fields that cannot be recovered from this dataset (release year, rating,
runtime, language, poster, cast names, director names) are left as `None` and
surfaced in the UI only when optional TMDB enrichment is enabled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

from config import GENRES, MOVIES_CSV, ROOT
from services import dataset_locator, local_metadata

# ── Genre matching ───────────────────────────────────────────────────────────
# "Science Fiction" is stored as "sciencefiction"; single words stay as-is.
_GENRE_TOKENS: dict[str, str] = {g.lower().replace(" ", ""): g for g in GENRES}
# One alternation regex instead of 19 separate scans: a full catalogue pass costs
# ~0.4 s rather than ~9 s.
_ANY_GENRE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(t) for t in _GENRE_TOKENS), key=len, reverse=True)) + r")\b"
)

# In `tags` the genre block is written as "action adventure fantasy sciencefiction":
# consecutive genre names separated by a single space. Prose, by contrast, puts
# real words between them. That gap width is what separates a genuine genre block
# from a genre word that merely occurs in the overview (e.g. "his war on crime").
_MAX_GAP = 2
_BLOCK_SPAN = 150


def _genre_hits(tags: str) -> list[tuple[int, int, str]]:
    """All (start, end, genre) matches of the genre vocabulary in `tags`."""
    return [(m.start(), m.end(), _GENRE_TOKENS[m.group(1)]) for m in _ANY_GENRE.finditer(tags)]


def _genre_block_start(hits: list[tuple[int, int, str]]) -> int | None:
    """Position of the first token of the densest contiguous genre run."""
    if not hits:
        return None
    best_start, best_len, best_rank = None, 0, -1
    for i in range(len(hits)):
        run = [hits[i]]
        for nxt in hits[i + 1:]:
            if nxt[0] - run[-1][1] <= _MAX_GAP:
                run.append(nxt)
        if len(run) > best_len or (len(run) == best_len and i > best_rank):
            best_start, best_len, best_rank = hits[i][0], len(run), i
    return best_start


def derive_fields(tags: str, fallback_chars: int = 320) -> tuple[list[str], str]:
    """Return ``(genres, overview)`` from one pass over a `tags` string.

    Genres are the only structured tokens recoverable from `tags` with high
    confidence: they come from a closed vocabulary of 19 values and they are
    written as a contiguous run. Genres that also appear among the keywords
    immediately after the block are picked up by the span window.
    """
    if not isinstance(tags, str) or not tags.strip():
        return [], ""

    hits = _genre_hits(tags)
    block_start = _genre_block_start(hits)

    if block_start is None:
        return [], _tidy(tags[:fallback_chars].strip())

    found = {name for start, _e, name in hits if block_start <= start <= block_start + _BLOCK_SPAN}
    genres = [g for g in GENRES if g in found]

    prose = tags[:block_start].strip()
    overview = _tidy(prose) if len(prose) >= 40 else _tidy(tags[:fallback_chars].strip())
    return genres, overview


def derive_genres(tags: str) -> list[str]:
    """Canonical genres present in a `tags` string, in canonical order."""
    return derive_fields(tags)[0]


def derive_overview(tags: str, fallback_chars: int = 320) -> str:
    """The prose overview that precedes the genre block in `tags`."""
    return derive_fields(tags, fallback_chars)[1]


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] not in ".!?":
        cut = text.rfind(". ")
        if cut > 60:
            text = text[: cut + 1]
    return text[:1].upper() + text[1:] if text else text


# ── Catalogue loading ────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Catalogue:
    """Immutable view over the movie catalogue used by every service."""

    df: pd.DataFrame                     # one row per unique movie_id
    by_id: dict[int, int]                # movie_id -> positional index
    titles: list[str]                    # sorted titles for pickers
    genre_index: dict[str, list[int]]    # genre -> positional indices

    def __len__(self) -> int:
        return len(self.df)

    def row(self, movie_id: int) -> pd.Series | None:
        pos = self.by_id.get(int(movie_id))
        return None if pos is None else self.df.iloc[pos]

    def title_of(self, movie_id: int) -> str:
        row = self.row(movie_id)
        return "" if row is None else str(row["title"])

    def ids_for_genre(self, genre: str) -> list[int]:
        return [int(self.df.iloc[i]["movie_id"]) for i in self.genre_index.get(genre, [])]

    def resolve_title(self, title: str) -> list[int]:
        """All movie_ids whose title matches `title` (case-insensitive, exact)."""
        if not title:
            return []
        mask = self.df["title_lower"] == title.strip().lower()
        return [int(v) for v in self.df.loc[mask, "movie_id"].tolist()]


# Columns the three-column CSV cannot provide but the raw TMDB files can.
METADATA_COLUMNS = (
    "year", "release_date", "rating", "vote_count", "runtime", "language",
    "budget", "revenue", "popularity", "tagline", "status", "director",
    "cast", "keywords", "poster_path",
)


def attach_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Join the rich TMDB fields onto the catalogue, if the raw files exist.

    Every column is created even when there is no metadata, so downstream code
    can check `isna()` instead of guarding for missing keys. Poster resolution
    also benefits: a known year disambiguates titles like "Avatar".
    """
    meta = local_metadata.load_metadata()
    if meta is not None and not meta.empty:
        rename = {"votes": "vote_count"}
        prepared = meta.rename(columns=rename)
        keep = ["movie_id", *[c for c in METADATA_COLUMNS if c in prepared.columns]]
        df = df.merge(prepared[keep], on="movie_id", how="left", suffixes=("", "_meta"))

    for column in METADATA_COLUMNS:
        if column not in df.columns:
            df[column] = None
    return df


def _build_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in ("movie_id", "title", "tags"):
        if col not in df.columns:
            raise ValueError(f"movies_clean.csv is missing the required column '{col}'.")

    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"])
    df["movie_id"] = df["movie_id"].astype(int)

    # The source file contains repeated (movie_id, title, tags) rows.
    df = df.drop_duplicates(subset=["movie_id"], keep="first")

    df["title"] = df["title"].astype(str).str.strip()
    df["tags"] = df["tags"].fillna("").astype(str)
    df["title_lower"] = df["title"].str.lower()

    derived = df["tags"].map(derive_fields)
    df["genres"] = derived.map(lambda pair: pair[0])
    df["overview"] = derived.map(lambda pair: pair[1])
    df["genres_str"] = df["genres"].map(lambda g: ", ".join(g) if g else "Unclassified")
    df["primary_genre"] = df["genres"].map(lambda g: g[0] if g else "Unclassified")

    df = attach_metadata(df)

    df = df.reset_index(drop=True)
    return df


# cache_resource, not cache_data: the catalogue is a large read-only object, and
# cache_data pickles it on every call (tens of MB) just to hand back a copy.
@st.cache_resource
def load_catalogue(csv_path: str | None = None) -> Catalogue:
    """Load and cache the catalogue, searching for the dataset if needed."""
    if csv_path:
        path = Path(csv_path)
    else:
        path = MOVIES_CSV if MOVIES_CSV.is_file() else dataset_locator.find_dataset(ROOT)
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(dataset_locator.missing_dataset_message(ROOT))
    raw = pd.read_csv(path)
    df = _build_frame(raw)

    by_id = {int(mid): pos for pos, mid in enumerate(df["movie_id"])}
    genre_index: dict[str, list[int]] = {}
    for pos, genres in enumerate(df["genres"]):
        for g in genres:
            genre_index.setdefault(g, []).append(pos)

    return Catalogue(
        df=df,
        by_id=by_id,
        titles=sorted(df["title"].tolist()),
        genre_index=genre_index,
    )


# ── Queries used across pages ────────────────────────────────────────────────
def search_movies(cat: Catalogue, query: str, limit: int = 50) -> pd.DataFrame:
    """Case-insensitive partial-title search, exact-prefix matches first."""
    q = (query or "").strip().lower()
    if not q:
        return cat.df.head(0)
    mask = cat.df["title_lower"].str.contains(re.escape(q), regex=True, na=False)
    hits = cat.df.loc[mask]
    if hits.empty:
        return hits
    hits = hits.assign(_starts=hits["title_lower"].str.startswith(q))
    return hits.sort_values(["_starts", "title"], ascending=[False, True]).drop(columns="_starts").head(limit)


def apply_filters(
    cat: "Catalogue | pd.DataFrame",
    *,
    genres: Iterable[str] | None = None,
    year_range: tuple[int, int] | None = None,
    min_rating: float | None = None,
    languages: Iterable[str] | None = None,
    query: str = "",
) -> pd.DataFrame:
    """Apply every filter that the catalogue can actually support.

    Filters backed by unavailable columns (year / rating / language) are
    ignored rather than silently returning empty results. Accepts either a
    `Catalogue` or a plain DataFrame.
    """
    df = cat.df if isinstance(cat, Catalogue) else cat
    mask = pd.Series(True, index=df.index)

    if query and query.strip():
        mask &= df["title_lower"].str.contains(re.escape(query.strip().lower()), na=False)

    wanted = [g for g in (genres or []) if g]
    if wanted:
        mask &= df["genres"].map(lambda gs: any(g in gs for g in wanted))

    if year_range and df["year"].notna().any():
        mask &= df["year"].between(*year_range)

    if min_rating is not None and df["rating"].notna().any():
        mask &= df["rating"] >= min_rating

    langs = [l for l in (languages or []) if l]
    if langs and df["language"].notna().any():
        mask &= df["language"].isin(langs)

    return df.loc[mask]


def sort_movies(df: pd.DataFrame, key: str, descending: bool = False) -> pd.DataFrame:
    """Sort by a supported key; falls back to title when data is unavailable."""
    if key == "Release year" and df["year"].notna().any():
        return df.sort_values("year", ascending=not descending, na_position="last")
    if key == "Rating" and df["rating"].notna().any():
        return df.sort_values("rating", ascending=not descending, na_position="last")
    if key == "Popularity" and df["vote_count"].notna().any():
        return df.sort_values("vote_count", ascending=not descending, na_position="last")
    return df.sort_values("title", ascending=not descending)


def paginate(df: pd.DataFrame, page: int, per_page: int) -> pd.DataFrame:
    page = max(1, int(page))
    start = (page - 1) * per_page
    return df.iloc[start : start + per_page]


def available_sort_keys(cat: Catalogue) -> list[str]:
    keys = ["Title"]
    if cat.df["year"].notna().any():
        keys.append("Release year")
    if cat.df["rating"].notna().any():
        keys.append("Rating")
    if cat.df["vote_count"].notna().any():
        keys.append("Popularity")
    return keys
