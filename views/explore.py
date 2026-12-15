"""Explore: search, filter, sort and page through the catalogue."""

from __future__ import annotations

import streamlit as st

from components import filters, movie_card, theme, ui
from services.movie_service import (
    apply_filters,
    available_sort_keys,
    paginate,
    sort_movies,
)

PER_PAGE = 12


def render(engine) -> None:
    cat_df = engine.df

    st.markdown(
        ui.page_head(
            "Explore",
            "Browse the catalogue",
            "Search by title, then narrow with the filters this dataset actually "
            "supports. Year, rating and language appear only when enrichment data exists.",
        ),
        unsafe_allow_html=True,
    )

    # ── Search + filters ────────────────────────────────────────────────────
    with st.container(key="explore_filters"):
        row1 = st.columns([2.4, 1, 1])
        with row1[0]:
            query = st.text_input(
                "Search titles",
                value=st.session_state.get("search_query", ""),
                placeholder="Type part of a movie title…",
                key="explore_search",
            )
        with row1[1]:
            available = [g for g in cat_df["genres"].explode().dropna().unique()]
            genres = filters.genre_filter(available, key="flt_genres")
        with row1[2]:
            sort_key, descending = filters.sort_control(available_sort_keys(engine), key="exp")
            sort_label = f"{sort_key} {'↓' if descending else '↑'}"

        extra = st.columns(3)
        with extra[0]:
            year_range = filters.year_filter(cat_df, key="flt_year")
        with extra[1]:
            min_rating = filters.rating_filter(cat_df, key="flt_rating")
        with extra[2]:
            languages = filters.language_filter(cat_df, key="flt_lang")

    active = {
        "query": query,
        "genres": genres,
        "year": year_range,
        "min_rating": min_rating,
        "languages": languages,
    }

    results = apply_filters(
        engine.df,
        genres=genres,
        year_range=year_range,
        min_rating=min_rating,
        languages=languages,
        query=query,
    )
    results = sort_movies(results, sort_key, descending)

    # ── Result header ───────────────────────────────────────────────────────
    total = len(results)
    pages = max(1, -(-total // PER_PAGE))
    page = min(max(1, int(st.session_state.get("explore_page", 1))), pages)
    st.session_state["explore_page"] = page

    head_l, head_r = st.columns([3, 1.2])
    with head_l:
        st.markdown(
            f'<div class="section-note" style="margin:0.6rem 0 0.2rem">'
            f"<b style='color:var(--text)'>{total:,}</b> movies · {ui.esc(filters.active_summary(active))}"
            f" · sorted by {ui.esc(sort_label)}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with head_r:
        if pages > 1:
            page = st.number_input(
                f"Page (1–{pages})", min_value=1, max_value=pages, value=page,
                step=1, key="explore_page_input",
            )

    if total == 0:
        st.markdown(
            ui.empty_state(
                "No movies matched",
                "Try a shorter search term or clear a filter. Every filter you see is "
                "backed by real data in this catalogue.",
            ),
            unsafe_allow_html=True,
        )
        theme.footer_note()
        return

    chunk = paginate(results, page, PER_PAGE)
    movie_card.render_grid(
        [r for _, r in chunk.iterrows()],
        key=f"explore_{page}",
        columns=4,
        actions=("details", "save", "similar"),
    )

    # ── Pagination controls ─────────────────────────────────────────────────
    if pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1])
        with p1:
            if st.button("← Previous", width="stretch", disabled=page <= 1, key="pg_prev"):
                st.session_state["explore_page"] = page - 1
                st.rerun()
        with p2:
            st.markdown(
                f'<div style="text-align:center;color:var(--muted);font-size:0.8rem;padding-top:0.45rem">'
                f"Page {page} of {pages}</div>",
                unsafe_allow_html=True,
            )
        with p3:
            if st.button("Next →", width="stretch", disabled=page >= pages, key="pg_next"):
                st.session_state["explore_page"] = page + 1
                st.rerun()

    theme.footer_note()
