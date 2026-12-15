"""The movie detail screen.

This is a page, not an inline panel: selecting a movie replaces the page content
until you go back. Rendering it inside the page was confusing — the detail block
appeared above the section you were reading, and the page kept its own content
underneath it.

Routing lives in `app.py`: when `session_state["detail_id"]` is set, this screen
is shown instead of the selected page. `Back` clears the selection and the
previous page returns untouched (its filters and scroll position are kept in
session state).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components import app_state, movie_card, theme, ui
from database import database
from services import poster_service, recommendation_service


def _available(value) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def _credits_block(row: pd.Series) -> str:
    lines = []
    if _available(row.get("director")):
        lines.append(f"<b>Director</b> · {ui.esc(row['director'])}")
    cast = row.get("cast")
    if isinstance(cast, (list, tuple)) and len(cast):
        lines.append("<b>Cast</b> · " + ", ".join(ui.esc(c) for c in list(cast)[:5]))
    return "<br>".join(lines)


def _render_body(engine, movie_id: int) -> None:
    """Poster, metadata and actions for one movie."""
    row = engine.row(int(movie_id))
    poster_uri = poster_service.ensure_posters([row]).get(int(movie_id))
    saved = database.is_saved(int(movie_id))
    record = database.get(int(movie_id)) or {}

    left, right = st.columns([1, 2.5], gap="large")

    with left:
        st.markdown(
            ui.poster(
                row["movie_id"],
                row["title"],
                (row["genres"][0] if row["genres"] else ""),
                poster_uri,
                large=True,
                kicker=", ".join(list(row["genres"])[:2]) or "CineMatch",
            ),
            unsafe_allow_html=True,
        )

    with right:
        chips = []
        if _available(row["year"]):
            chips.append(ui.chip(str(int(row["year"])), "muted"))
        if _available(row["rating"]):
            chips.append(ui.chip(f"★ {float(row['rating']):.1f}", "accent"))
        if _available(row["runtime"]):
            chips.append(ui.chip(f"{int(row['runtime'])} min", "muted"))
        if _available(row["language"]):
            chips.append(ui.chip(str(row["language"]).upper(), "muted"))
        for g in row["genres"]:
            chips.append(ui.genre_chip(g))
        if not _available(row["year"]) and not _available(row["rating"]):
            chips.append(ui.chip("Year & rating not in this dataset", "muted"))

        st.markdown(
            f'<div class="page-title" style="font-size:1.75rem;margin-bottom:0.5rem">'
            f"{ui.esc(row['title'])}</div>"
            f'<div class="hero-meta">{"".join(chips)}</div>',
            unsafe_allow_html=True,
        )

        if _available(row.get("tagline")):
            st.markdown(
                f'<p style="font-size:0.95rem;font-style:italic;color:var(--accent);'
                f'margin:0.1rem 0 0.7rem">“{ui.esc(row["tagline"])}”</p>',
                unsafe_allow_html=True,
            )

        if _available(row["overview"]):
            st.markdown(
                f'<p style="color:var(--muted);font-size:0.92rem;line-height:1.65;'
                f'max-width:70ch">{ui.esc(row["overview"])}</p>',
                unsafe_allow_html=True,
            )

        facts = []
        if _available(row.get("vote_count")):
            facts.append(f'<b>{int(row["vote_count"]):,}</b> votes')
        if _available(row.get("popularity")):
            facts.append(f'<b>{float(row["popularity"]):.0f}</b> popularity')
        if _available(row.get("budget")) and _available(row.get("revenue")):
            budget = float(row["budget"]) / 1e6
            revenue = float(row["revenue"]) / 1e6
            ratio = revenue / budget if budget else 0
            facts.append(
                f'<b>${budget:,.0f}M</b> budget → <b>${revenue:,.0f}M</b> gross '
                f'<span style="color:var(--accent)">({ratio:.1f}×)</span>'
            )
        if facts:
            st.markdown(
                '<div style="display:flex;flex-wrap:wrap;gap:0.35rem 1.1rem;'
                'font-size:0.79rem;color:var(--muted);margin:0.6rem 0 0.2rem">'
                + "".join(f"<span>{f}</span>" for f in facts)
                + "</div>",
                unsafe_allow_html=True,
            )

        if _available(row.get("keywords")):
            words = [w.strip() for w in str(row["keywords"]).split(",") if w.strip()][:8]
            st.markdown(
                '<div class="hero-meta" style="margin:0.7rem 0 0.1rem">'
                + "".join(ui.chip(w, "muted") for w in words)
                + "</div>",
                unsafe_allow_html=True,
            )

        credits = _credits_block(row)
        if credits:
            st.markdown(
                '<div style="font-size:0.82rem;color:var(--muted);line-height:1.8">'
                f"{credits}</div>",
                unsafe_allow_html=True,
            )

        st.write("")
        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            if st.button("Similar", key=f"d_sim_{movie_id}", type="primary", width="stretch",
                         icon=":material/auto_awesome:"):
                app_state.seed_movie(int(movie_id))
                st.rerun()
        with b2:
            if st.button("Saved" if saved else "Save", key=f"d_save_{movie_id}",
                         width="stretch",
                         icon=":material/bookmark_added:" if saved else ":material/bookmark_add:"):
                app_state.toggle_save(int(movie_id), str(row["title"]))
                st.rerun()
        with b3:
            if st.button("Compare", key=f"d_cmp_{movie_id}", width="stretch",
                         icon=":material/compare_arrows:"):
                st.session_state["compare_a"] = int(movie_id)
                app_state.goto("Compare Movies")
                st.rerun()
        with b4:
            watched = bool(record.get("watched"))
            if st.button("Watched" if watched else "Seen it", key=f"d_watched_{movie_id}",
                         width="stretch", disabled=not saved, icon=":material/check_circle:",
                         help=None if saved else "Save the movie first"):
                database.set_flag(int(movie_id), "watched", not watched)
                st.rerun()
        with b5:
            favorite = bool(record.get("favorite"))
            if st.button("Favorite" if favorite else "Favorite", key=f"d_fav_{movie_id}",
                         width="stretch", disabled=not saved,
                         icon=":material/star:" if favorite else ":material/star_border:",
                         help=None if saved else "Save the movie first"):
                database.set_flag(int(movie_id), "favorite", not favorite)
                st.rerun()


def render_page(engine) -> None:
    """Full-screen detail view for the currently selected movie."""
    movie_id = st.session_state.get("detail_id")
    if movie_id is None or not engine.has_movie(int(movie_id)):
        return

    back_to = st.session_state.get("detail_from") or "the page"

    if st.button(f"Back to {back_to}", key="detail_back", icon=":material/arrow_back:"):
        app_state.close_details()
        st.rerun()

    st.markdown(
        '<div class="eyebrow" style="margin-top:0.4rem">Movie details</div>',
        unsafe_allow_html=True,
    )
    _render_body(engine, int(movie_id))

    # A page with a single film looks unfinished; the neighbours belong here.
    related = recommendation_service.recommend(engine, int(movie_id), k=4)
    if related:
        st.markdown(
            ui.section_head("More like this", "cosine similarity over the tag vectors"),
            unsafe_allow_html=True,
        )
        movie_card.render_grid(
            [engine.row(r.movie_id) for r in related],
            key="detail_related",
            columns=4,
            scores=[r.score for r in related],
            actions=("details", "save"),
        )

    theme.footer_note()
