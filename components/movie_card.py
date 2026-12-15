"""Reusable movie card with working actions.

The card body is HTML (fast, consistent typography); the actions are real
Streamlit buttons inside the same container, so they can never be decorative.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
import streamlit as st

from components import app_state, ui
from database import database
from services import poster_service


def card_html(
    row: pd.Series | dict,
    *,
    rank: int | None = None,
    score: float | None = None,
    reasons: Sequence[str] | None = None,
    poster_uri: str | None = None,
    show_overview: bool = True,
) -> str:
    """Poster + title + meta + overview (+ reasons) as one HTML block."""
    get = row.get if isinstance(row, dict) else (lambda k, d=None: row.get(k, d))
    title = str(get("title", ""))
    genres = list(get("genres") or [])
    year = get("year")

    rank_html = f'<span class="rank-badge">{rank}</span>' if rank else ""

    # One restrained meta line: year · genre · score. Chips are reserved for
    # the detail view, where they carry real information instead of decoration.
    runtime = get("runtime")
    bits = []
    if year is not None and not (isinstance(year, float) and pd.isna(year)):
        bits.append(ui.esc(int(year)))
    if runtime is not None and not (isinstance(runtime, float) and pd.isna(runtime)):
        bits.append(f"{int(runtime)}m")
    meta = ' <span class="cm-dot">·</span> '.join(bits)
    if genres:
        meta += " " + ui.genre_chip(genres[0])
    if score is not None:
        meta += f'<span class="cm-score">{score:.0%}</span>'
    rating = get("rating")
    badge = ui.rating_badge(
        rating if not (isinstance(rating, float) and pd.isna(rating)) else None,
        get("vote_count"),
    )

    # A single clamped reason line, not a bullet list: the card stays scannable.
    reason_html = ""
    if reasons:
        joined = " · ".join(str(r) for r in list(reasons)[:1])
        reason_html = f'<div class="card-reason">{ui.esc(joined)}</div>'

    # The poster carries the title, so the card does not repeat it.
    return (
        f'<div style="position:relative">{rank_html}{badge}'
        f'{ui.poster(get("movie_id"), title, genres[0] if genres else "", poster_uri)}</div>'
        f'<div class="card-meta">{meta}</div>'
        f"{reason_html}"
    )


def render_card(
    row: pd.Series | dict,
    *,
    key: str,
    rank: int | None = None,
    score: float | None = None,
    reasons: Sequence[str] | None = None,
    poster_uri: str | None = None,
    show_overview: bool = True,
    actions: Iterable[str] = ("details", "save"),
) -> None:
    """Render one card with its action buttons."""
    get = row.get if isinstance(row, dict) else (lambda k, d=None: row.get(k, d))
    movie_id = int(get("movie_id"))
    title = str(get("title", ""))
    actions = tuple(actions)

    with st.container(key=f"mcard_{movie_id}_{key}"):
        st.markdown(
            card_html(
                row,
                rank=rank,
                score=score,
                reasons=reasons,
                poster_uri=poster_uri,
                show_overview=show_overview,
            ),
            unsafe_allow_html=True,
        )
        cols = st.columns(len(actions), gap="small")
        for col, action in zip(cols, actions):
            with col:
                if action == "details":
                    if st.button("Details", key=f"det_{movie_id}_{key}", width="stretch",
                                 icon=":material/info:"):
                        app_state.open_details(movie_id)
                        st.rerun()
                elif action == "save":
                    saved = database.is_saved(movie_id)
                    if st.button(
                        "Saved" if saved else "Save",
                        key=f"save_{movie_id}_{key}",
                        width="stretch",
                        icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
                    ):
                        now_saved = app_state.toggle_save(movie_id, title)
                        st.toast(("Saved to your watchlist" if now_saved else "Removed from watchlist"))
                        st.rerun()
                elif action == "remove":
                    if st.button("Remove", key=f"rm_{movie_id}_{key}", width="stretch",
                                 icon=":material/delete:"):
                        database.remove(movie_id)
                        st.toast("Removed from your watchlist")
                        st.rerun()
                elif action == "similar":
                    if st.button("Similar", key=f"sim_{movie_id}_{key}", width="stretch",
                                 icon=":material/auto_awesome:"):
                        app_state.seed_movie(movie_id)
                        st.rerun()


def render_grid(
    rows: Sequence[pd.Series | dict],
    *,
    key: str,
    columns: int = 4,
    scores: Sequence[float] | None = None,
    reasons: Sequence[Sequence[str]] | None = None,
    actions: Iterable[str] = ("details", "save"),
    show_overview: bool = True,
    posters: dict[int, str] | None = None,
) -> None:
    """Lay cards out in a fixed-column grid.

    Posters are resolved once for the whole grid (bounded, cached), not per card.
    """
    # Accept a DataFrame too: `if not df` raises in pandas.
    if isinstance(rows, pd.DataFrame):
        rows = [row for _, row in rows.iterrows()]
    else:
        rows = list(rows)

    if not rows:
        st.markdown(
            ui.empty_state("Nothing to show", "No movies matched this selection."),
            unsafe_allow_html=True,
        )
        return

    if posters is None:
        posters = poster_service.ensure_posters(rows)

    for start in range(0, len(rows), columns):
        chunk = rows[start : start + columns]
        cols = st.columns(columns, gap="medium")
        for offset, row in enumerate(chunk):
            idx = start + offset
            with cols[offset]:
                render_card(
                    row,
                    key=f"{key}_{idx}",
                    score=None if scores is None else scores[idx],
                    reasons=None if reasons is None else reasons[idx],
                    poster_uri=posters.get(int(row["movie_id"] if not isinstance(row, dict) else row["movie_id"])),
                    actions=actions,
                    show_overview=show_overview,
                )
