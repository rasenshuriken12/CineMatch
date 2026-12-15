"""Rebuild `data/movies_clean.csv` from the raw TMDB files.

This reproduces the pipeline in `movie-recommender-system.ipynb` exactly, so the
output is interchangeable with the file the notebook exported:

    merge movies + credits on title
    → keep movie_id, title, overview, genres, keywords, cast, crew
    → drop rows with any null in those columns
    → genres/keywords/cast names with spaces removed, top-3 cast, first director
    → tags = overview + genres + keywords + cast + crew
    → write movie_id, title, tags

Usage
-----
    python tools/build_dataset.py
    python tools/build_dataset.py --raw path/to/data/raw --out data/movies_clean.csv

The raw folder must contain `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`.
If `--raw` is omitted, the usual locations are searched.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.dataset_locator import find_raw_tmdb  # noqa: E402


def _names(value, limit: int | None = None) -> list[str]:
    """Parse a TMDB JSON-ish column and return names with spaces removed."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    names = []
    for item in items:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]).replace(" ", ""))
        if limit and len(names) >= limit:
            break
    return names


def _director(crew) -> list[str]:
    if not isinstance(crew, str) or not crew.strip():
        return []
    try:
        items = ast.literal_eval(crew)
    except (ValueError, SyntaxError):
        return []
    for item in items:
        if isinstance(item, dict) and item.get("job") == "Director" and item.get("name"):
            return [str(item["name"]).replace(" ", "")]
    return []


def build(movies_path: Path, credits_path: Path) -> pd.DataFrame:
    """Return the cleaned catalogue (movie_id, title, tags)."""
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # `tmdb_5000_movies.csv` keys the film as `id`; the credits file as
    # `movie_id`. The notebook merged on title and then used the credits column,
    # so the id is normalised here rather than assumed.
    merged = movies.merge(credits, on="title")
    if "movie_id" not in merged.columns:
        # movies keys the film as `id`; if both files carried `movie_id` the
        # merge suffixes them. Any of these is the same identifier.
        for candidate in ("movie_id_x", "id", "movie_id_y"):
            if candidate in merged.columns:
                merged = merged.rename(columns={candidate: "movie_id"})
                break

    keep = ["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]
    missing = [c for c in keep if c not in merged.columns]
    if missing:
        raise ValueError(
            f"raw files are missing expected columns: {missing}\n"
            f"movies columns: {list(movies.columns)}\n"
            f"credits columns: {list(credits.columns)}"
        )

    frame = merged[keep].dropna().copy()

    frame["genres"] = frame["genres"].apply(lambda v: " ".join(_names(v)))
    frame["keywords"] = frame["keywords"].apply(lambda v: " ".join(_names(v)))
    frame["cast"] = frame["cast"].apply(lambda v: " ".join(_names(v, limit=3)))
    frame["crew"] = frame["crew"].apply(lambda v: " ".join(_director(v)))
    frame["overview"] = frame["overview"].apply(lambda v: " ".join(str(v).split()))

    frame["tags"] = (
        frame["overview"]
        + " "
        + frame["genres"]
        + " "
        + frame["keywords"]
        + " "
        + frame["cast"]
        + " "
        + frame["crew"]
    )

    out = frame[["movie_id", "title", "tags"]].copy()
    out["tags"] = out["tags"].str.lower()
    return out.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=None, help="folder with the raw TMDB files")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "movies_clean.csv")
    args = parser.parse_args()

    if args.raw:
        movies_path = args.raw / "tmdb_5000_movies.csv"
        credits_path = args.raw / "tmdb_5000_credits.csv"
        if not (movies_path.is_file() and credits_path.is_file()):
            print(f"Could not find both TMDB files in {args.raw}")
            return 1
    else:
        found = find_raw_tmdb(ROOT)
        if not found:
            print(
                "No raw TMDB files found. Pass --raw <folder> containing\n"
                "  tmdb_5000_movies.csv and tmdb_5000_credits.csv"
            )
            return 1
        movies_path, credits_path = found

    print(f"movies : {movies_path}")
    print(f"credits: {credits_path}")

    frame = build(movies_path, credits_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)

    print(f"\nwrote {args.out}")
    print(f"  rows          : {len(frame):,}")
    print(f"  unique ids    : {frame['movie_id'].nunique():,}")
    print(f"  mean tag chars: {frame['tags'].str.len().mean():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
