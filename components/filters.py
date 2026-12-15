"""Filter widgets that only appear when the data behind them exists.

Every filter here is conditional on the catalogue actually carrying that column,
so the UI never offers a control that cannot do anything.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import GENRES

# (label shown, sort key, descending)
_SORT_OPTIONS: list[tuple[str, str, bool]] = [
    ("Title A → Z", "Title", False),
    ("Title Z → A", "Title", True),
    ("Release year: newest first", "Release year", True),
    ("Release year: oldest first", "Release year", False),
    ("Rating: highest first", "Rating", True),
    ("Rating: lowest first", "Rating", False),
    ("Popularity: most voted first", "Popularity", True),
]
_SUPPORTED_BY_KEY = {"Title", "Release year", "Rating", "Popularity"}


def genre_filter(available: list[str], key: str, label: str = "Genres") -> list[str]:
    options = [g for g in GENRES if g in available]
    if not options:
        return []
    return st.multiselect(label, options, key=key, placeholder="Any genre")


def year_filter(df: pd.DataFrame, key: str) -> tuple[int, int] | None:
    if "year" not in df.columns or df["year"].isna().all():
        return None
    lo = int(df["year"].min())
    hi = int(df["year"].max())
    if lo >= hi:
        return None
    picked = st.slider("Release year", lo, hi, (lo, hi), key=key, step=1)
    return None if picked == (lo, hi) else picked


def rating_filter(df: pd.DataFrame, key: str) -> float | None:
    if "rating" not in df.columns or df["rating"].isna().all():
        return None
    value = st.slider("Minimum rating", 0.0, 10.0, 0.0, 0.5, key=key)
    return None if value <= 0 else value


def language_filter(df: pd.DataFrame, key: str) -> list[str]:
    if "language" not in df.columns or df["language"].isna().all():
        return []
    langs = sorted(str(v).upper() for v in df["language"].dropna().unique())
    if len(langs) < 2:
        return []
    return st.multiselect("Language", langs, key=key, placeholder="Any language")


def sort_control(available: list[str], key: str) -> tuple[str, bool]:
    """One selectbox covering key *and* direction.

    A separate direction radio wrapped onto three lines in a narrow column, so
    the two choices are folded into single, self-describing options.
    """
    supported = set(available) & _SUPPORTED_BY_KEY
    options = [(label, k, d) for label, k, d in _SORT_OPTIONS if k in supported]
    if not options:
        return "Title", False

    labels = [o[0] for o in options]
    chosen = st.selectbox("Sort by", labels, key=f"{key}_sort")
    _label, sort_key, descending = options[labels.index(chosen)]
    return sort_key, descending


def active_summary(filters: dict) -> str:
    """Short human summary of what is currently filtered."""
    bits = []
    if filters.get("query"):
        bits.append(f'"{filters["query"]}"')
    if filters.get("genres"):
        bits.append(", ".join(filters["genres"]))
    if filters.get("year"):
        bits.append(f"{filters['year'][0]}–{filters['year'][1]}")
    if filters.get("min_rating"):
        bits.append(f"rating ≥ {filters['min_rating']}")
    if filters.get("languages"):
        bits.append(", ".join(filters["languages"]))
    return " · ".join(bits) if bits else "no filters"
