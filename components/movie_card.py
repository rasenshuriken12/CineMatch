"""Prime Video–style movie cards with rating, TOP 10, metadata, and bookmark."""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
import streamlit as st

from components import app_state, ui
from database import database
from services import poster_service


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _fmt_money(value) -> str:
    if _is_missing(value) or float(value) <= 0:
        return ""
    v = float(value)
    if v >= 1_000_000_000:
        return f"${v / 1_000_000_000:.1f}B"
    if v >= 1_000_000:
        return f"${v / 1_000_000:.0f}M"
    if v >= 1_000:
        return f"${v / 1_000:.0f}K"
    return f"${v:.0f}"


def _cast_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(c).strip() for c in value if str(c).strip()]
    if isinstance(value, str) and value.strip():
        return [c.strip() for c in value.split(",") if c.strip()]
    return []


def _overlay_html(
    row: pd.Series | dict,
    *,
    poster_uri: str | None,
    score: float | None = None,
    reasons: Sequence[str] | None = None,
    in_top10: bool = False,
) -> str:
    get = row.get if isinstance(row, dict) else (lambda k, d=None: row.get(k, d))

    title = str(get("title", ""))
    genres = list(get("genres") or [])
    year = get("year")
    rating = get("rating")
    runtime = get("runtime")
    language = get("language")
    vote_count = get("vote_count")
    popularity = get("popularity")
    director = get("director")
    cast = _cast_list(get("cast"))
    budget = get("budget")
    revenue = get("revenue")

    # Top-left: gold rating pill (in poster)
    rating_html = ""
    if rating is not None and not _is_missing(rating):
        rating_html = f'<span class="rating-badge pv-rating-top">★ {float(rating):.1f}</span>'

    # Top-right: red TOP 10 square (in poster)
    badge_html = (
        '<div class="pv-top10-badge"><span>TOP</span><strong>10</strong></div>'
        if in_top10 else ""
    )

    # Line 1 meta: year · runtime · language
    line1 = []
    if year is not None and not _is_missing(year):
        line1.append(str(int(year)))
    if runtime is not None and not _is_missing(runtime):
        line1.append(f"{int(runtime)}m")
    if language is not None and not _is_missing(language):
        line1.append(str(language).upper())
    meta1 = ' <span class="cm-dot">·</span> '.join(line1)

    # Line 2 meta: votes · popularity · score
    line2 = []
    if vote_count is not None and not _is_missing(vote_count):
        line2.append(f"{int(vote_count):,} votes")
    if popularity is not None and not _is_missing(popularity):
        line2.append(f"pop {float(popularity):.0f}")
    if score is not None:
        line2.append(f'<span class="pv-score">{score:.0%} match</span>')
    meta2 = ' <span class="cm-dot">·</span> '.join(line2)

    # Budget → Revenue
    money_bits = []
    b, r = _fmt_money(budget), _fmt_money(revenue)
    if b and r:
        money_bits.append(f"{b} → {r}")
    elif b:
        money_bits.append(f"{b} budget")
    elif r:
        money_bits.append(f"{r} gross")
    money_html = f'<div class="pv-money">{ui.esc(" · ".join(money_bits))}</div>' if money_bits else ""

    # Director + Cast
    credits_bits = []
    if director is not None and not _is_missing(director):
        credits_bits.append(f"<b>Dir</b> {ui.esc(director)}")
    if cast:
        credits_bits.append(f"<b>Cast</b> {ui.esc(', '.join(cast[:3]))}")
    credits_html = f'<div class="pv-credits">{" · ".join(credits_bits)}</div>' if credits_bits else ""

    genres_html = "".join(ui.genre_chip(g) for g in genres[:3])
    reason_html = f'<div class="pv-reason">{ui.esc(reasons[0])}</div>' if reasons else ""

    return (
        f'<div class="pv-card">'
        f'<div class="pv-poster-wrap">'
        f'{rating_html}{badge_html}'
        f'{ui.poster(get("movie_id"), title, genres[0] if genres else "", poster_uri)}'
        f'<div class="pv-overlay">'
        f'<div class="pv-info">'
        f'<div class="pv-title">{ui.esc(title)}</div>'
        f'<div class="pv-meta">{meta1}</div>'
        f'<div class="pv-meta pv-meta-2">{meta2}</div>'
        f'<div class="pv-genres">{genres_html}</div>'
        f'{money_html}{credits_html}{reason_html}'
        f'</div>'
        f'</div>'
        f'</div>'
        f'</div>'
    )


def _actions(movie_id: int, title: str, key: str, actions: Iterable[str]) -> None:
    actions = tuple(actions)
    saved = database.is_saved(movie_id)

    left, right = st.columns([5, 1.2], gap="small")
    with left:
        if "details" in actions:
            if st.button("More details", key=f"det_{movie_id}_{key}", use_container_width=True):
                app_state.open_details(movie_id)
                st.rerun()
    with right:
        if "save" in actions:
            if st.button(
                "",
                key=f"save_{movie_id}_{key}",
                icon=":material/bookmark:" if saved else ":material/bookmark_border:",
                help="Remove from watchlist" if saved else "Save to watchlist",
                use_container_width=True,
            ):
                app_state.toggle_save(movie_id, title)
                st.rerun()


def render_card(
    row: pd.Series | dict,
    *,
    key: str,
    score: float | None = None,
    reasons: Sequence[str] | None = None,
    poster_uri: str | None = None,
    actions: Iterable[str] = ("details", "save"),
    in_top10: bool = False,
) -> None:
    get = row.get if isinstance(row, dict) else (lambda k, d=None: row.get(k, d))
    movie_id = int(get("movie_id"))
    title = str(get("title", ""))

    with st.container(key=f"mcard_{movie_id}_{key}"):
        st.markdown(
            _overlay_html(row, poster_uri=poster_uri, score=score,
                          reasons=reasons, in_top10=in_top10),
            unsafe_allow_html=True,
        )
        _actions(movie_id, title, key, actions)


def render_grid(
    rows: Sequence[pd.Series | dict],
    *,
    key: str,
    columns: int = 4,
    scores: Sequence[float] | None = None,
    reasons: Sequence[Sequence[str]] | None = None,
    actions: Iterable[str] = ("details", "save"),
    posters: dict[int, str] | None = None,
    top10_ids: set[int] | None = None,
) -> None:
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

    top10_ids = top10_ids or set()

    for start in range(0, len(rows), columns):
        chunk = rows[start : start + columns]
        cols = st.columns(columns, gap="medium")
        for offset, row in enumerate(chunk):
            idx = start + offset
            movie_id = int(row["movie_id"] if not isinstance(row, dict) else row["movie_id"])
            with cols[offset]:
                render_card(
                    row,
                    key=f"{key}_{idx}",
                    score=None if scores is None else scores[idx],
                    reasons=None if reasons is None else reasons[idx],
                    poster_uri=posters.get(movie_id),
                    actions=actions,
                    in_top10=movie_id in top10_ids,
                )


def render_row(
    heading: str,
    rows: Sequence[pd.Series | dict],
    *,
    key: str,
    note: str = "",
    scores: Sequence[float] | None = None,
    top10_ids: set[int] | None = None,
) -> None:
    rows = [r for _, r in rows.iterrows()] if isinstance(rows, pd.DataFrame) else list(rows)
    if not rows:
        return

    if heading:
        st.markdown(ui.section_head(heading, note), unsafe_allow_html=True)

    posters = poster_service.ensure_posters(rows)
    top10_ids = top10_ids or set()

    with st.container(horizontal=True, key=f"row_{key}"):
        for index, row in enumerate(rows):
            movie_id = int(row["movie_id"] if not isinstance(row, dict) else row["movie_id"])
            title = str(row["title"] if not isinstance(row, dict) else row["title"])
            score = None if scores is None else scores[index]

            with st.container(key=f"mcard_{movie_id}_{key}"):
                st.markdown(
                    _overlay_html(
                        row,
                        poster_uri=posters.get(movie_id),
                        score=score,
                        in_top10=(movie_id in top10_ids),
                    ),
                    unsafe_allow_html=True,
                )
                _actions(movie_id, title, key, ("details", "save"))
