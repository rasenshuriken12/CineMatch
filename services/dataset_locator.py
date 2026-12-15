"""Locate the dataset, wherever the user's project keeps it.

CineMatch ships with `data/movies_clean.csv`, but a real checkout often has the
file somewhere else — next to the notebook, in `data/raw/`, or in a parent
folder that holds several projects. Rather than failing with a bare
`FileNotFoundError`, this module searches a documented list of places and, if it
finds nothing, reports every path it tried.

Order
-----
1. `CINEMATCH_DATA` — an explicit override, wins over everything.
2. `<project>/data/movies_clean.csv`      (the shipped layout)
3. `<project>/data/processed/movies_clean.csv` — the usual `raw/` → `processed/`
   split that most notebooks use, and `data/clean/` for the same idea
4. `<project>/movies_clean.csv`           (dropped next to app.py)
5. Every parent of the project, up to three levels, in `data/`, `data/raw/`,
   `data/processed/`, `data/clean/` and the folder itself — covers the common
   `<repo>/cinematch/` + `<repo>/data/` split.

The launch directory is deliberately *not* searched: results should not depend on
where you happened to run `streamlit` from.
"""

from __future__ import annotations

import os
from pathlib import Path

DATASET_NAME = "movies_clean.csv"
RAW_MOVIES = "tmdb_5000_movies.csv"
RAW_CREDITS = "tmdb_5000_credits.csv"


def candidate_paths(root: Path) -> list[Path]:
    """Every location that will be searched, in priority order."""
    root = root.resolve()
    out: list[Path] = []

    override = os.environ.get("CINEMATCH_DATA", "").strip()
    if override:
        out.append(Path(override).expanduser())

    out.append(root / "data" / DATASET_NAME)
    out.append(root / "data" / "processed" / DATASET_NAME)
    out.append(root / "data" / "clean" / DATASET_NAME)
    out.append(root / DATASET_NAME)
    out.append(root / "processed" / DATASET_NAME)

    for parent in list(root.parents)[:3]:
        out.append(parent / "data" / DATASET_NAME)
        out.append(parent / "data" / "processed" / DATASET_NAME)
        out.append(parent / "data" / "raw" / DATASET_NAME)
        out.append(parent / DATASET_NAME)

    # De-duplicate while keeping order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in out:
        key = path.resolve() if path.exists() else path
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def find_dataset(root: Path) -> Path | None:
    """Return the first existing dataset file, or None."""
    for path in candidate_paths(root):
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def find_raw_tmdb(root: Path) -> tuple[Path, Path] | None:
    """Locate the two raw TMDB files, for rebuilding the dataset from scratch."""
    for base in [root, *list(root.parents)[:3]]:
        for folder in (
            base / "data" / "raw",
            base / "data" / "processed",
            base / "data",
            base,
        ):
            movies = folder / RAW_MOVIES
            credits = folder / RAW_CREDITS
            if movies.is_file() and credits.is_file():
                return movies, credits
    return None


def search_report(root: Path) -> str:
    """Human-readable list of everything that was tried."""
    lines = []
    for path in candidate_paths(root):
        mark = "found" if path.is_file() else "missing"
        lines.append(f"  [{mark}] {path}")
    return "\n".join(lines)


def missing_dataset_message(root: Path) -> str:
    """A failure message that says what to do, not just what broke."""
    raw = find_raw_tmdb(root)
    hint = ""
    if raw:
        hint = (
            "\n\nRaw TMDB files were found at:\n"
            f"  {raw[0]}\n  {raw[1]}\n"
            "Build the catalogue from them with:\n"
            "  python tools/build_dataset.py"
        )
    return (
        f"No movie catalogue found. Searched:\n{search_report(root)}\n\n"
        "Fix it in any one of these ways:\n"
        f"  1. Copy {DATASET_NAME} into {root / 'data'}/ "
        f"(or leave it in data/processed/ — both are searched)\n"
        f"  2. Point at it directly:  CINEMATCH_DATA=/path/to/{DATASET_NAME} streamlit run app.py\n"
        "  3. Rebuild it from the raw TMDB files:  python tools/build_dataset.py"
        f"{hint}"
    )
