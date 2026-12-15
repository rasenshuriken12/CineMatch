"""Home: a cinematic landing page built only from data the catalogue has."""

from __future__ import annotations

import hashlib
from datetime import date

import streamlit as st

from components import app_state, movie_card, theme, ui
from database import database
from services import poster_service
from services import recommendation_service, taste_service


def _rows(frame):
    """DataFrame -> list of rows, the shape render_grid works with."""
    return [row for _, row in frame.iterrows()]


def _featured(engine):
    """Deterministic daily pick — stable across reruns, changes once a day."""
    df = engine.df
    pool = df.loc[(df["genres"].map(len) >= 2) & (df["overview"].str.len() >= 120)]
    if pool.empty:
        pool = df
    seed = int(hashlib.md5(str(date.today()).encode()).hexdigest()[:8], 16)
    return pool.iloc[seed % len(pool)]


def render(engine) -> None:
    df = engine.df
    featured = _featured(engine)
    saved = database.counts()

    st.markdown(
        ui.page_head(
            "CineMatch",
            "Discover movies beyond your usual watchlist.",
            "Content-based recommendations over a "
            f"{len(df):,}-film catalogue. Pick a film you love and CineMatch finds its "
            "closest neighbours in plot, genre and cast space.",
        ),
        unsafe_allow_html=True,
    )

    # ── Hero ────────────────────────────────────────────────────────────────
    featured_poster = poster_service.ensure_posters([featured]).get(int(featured["movie_id"]))
    chips = "".join(ui.genre_chip(g) for g in featured["genres"][:4])
    if featured.get("year") is not None and featured["year"] == featured["year"]:
        chips = ui.chip(str(int(featured["year"])), "muted") + chips
    if featured.get("rating") is not None and featured["rating"] == featured["rating"]:
        chips += ui.chip(f"★ {float(featured['rating']):.1f}", "accent")
    st.markdown(
        theme.hero(
            movie_id=int(featured["movie_id"]),
            title=ui.esc(featured["title"]),
            genres=list(featured["genres"]),
            overview=ui.esc(featured["overview"]),
            poster_html=ui.poster(
                featured["movie_id"], featured["title"],
                featured["genres"][0] if featured["genres"] else "", featured_poster,
                kicker=", ".join(featured["genres"][:2]) or "CineMatch",
            ),
            chips_html=chips + ui.chip("Today's featured pick", "accent"),
            eyebrow="Featured today",
        ),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1])
    with c1:
        if st.button("Get similar movies", type="primary", width="stretch", key="hero_sim"):
            app_state.seed_movie(int(featured["movie_id"]))
            st.rerun()
    with c2:
        if st.button("View details", width="stretch", key="hero_det"):
            app_state.open_details(int(featured["movie_id"]))
            st.rerun()
    with c3:
        if st.button("Surprise me", width="stretch", key="hero_rand"):
            _surprise(engine)
    with c4:
        if st.button("Explore catalogue", width="stretch", key="hero_exp"):
            app_state.goto("Explore Movies")
            st.rerun()

    # ── Quick search ────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Find something specific", "title search"), unsafe_allow_html=True)
    s1, s2 = st.columns([3, 1])
    with s1:
        query = st.text_input(
            "Search by title",
            value=st.session_state.get("search_query", ""),
            placeholder="e.g. batman, toy story, godfather…",
            label_visibility="collapsed",
            key="home_search",
        )
    with s2:
        if st.button("Search", width="stretch", key="home_search_btn", type="primary"):
            st.session_state["search_query"] = query
            st.session_state["explore_page"] = 1
            app_state.goto("Explore Movies")
            st.rerun()

    # ── Genre shortcuts ─────────────────────────────────────────────────────
    st.markdown(ui.section_head("Browse by genre", "derived from the tag metadata"),
                unsafe_allow_html=True)
    top_genres = (
        df["genres"].explode().value_counts().head(8).index.tolist()
    )
    genre_cols = st.columns(len(top_genres) if top_genres else 1)
    for col, genre in zip(genre_cols, top_genres):
        with col:
            if st.button(genre, key=f"gshort_{genre}", width="stretch"):
                st.session_state["flt_genres"] = [genre]
                st.session_state["explore_page"] = 1
                app_state.goto("Explore Movies")
                st.rerun()

    # ── Surprise card ───────────────────────────────────────────────────────
    roulette_id = st.session_state.get("roulette_id")
    if roulette_id and engine.has_movie(int(roulette_id)):
        st.markdown(ui.section_head("Surprise pick", "random from the catalogue"),
                    unsafe_allow_html=True)
        movie_card.render_card(
            engine.row(int(roulette_id)),
            key="home_roulette",
            actions=("details", "save", "similar"),
        )

    # ── Personal rows ───────────────────────────────────────────────────────
    recent = app_state.recent_ids()
    if recent:
        seed_id = recent[0]
        recs = recommendation_service.recommend(engine, seed_id, k=4)
        if recs:
            st.markdown(
                ui.section_head(f"Because you looked at {engine.title_of(seed_id)}",
                                "similarity ranking"),
                unsafe_allow_html=True,
            )
            movie_card.render_grid(
                [engine.row(r.movie_id) for r in recs],
                key="home_because",
                columns=4,
                scores=[r.score for r in recs],
                reasons=[r.reasons for r in recs],
            )

    profile = taste_service.build_profile(df)
    if profile.has_enough_data:
        picks = recommendation_service.personalised(
            engine, profile.signal_ids, k=4, exclude_ids=database.saved_ids()
        )
        if picks:
            st.markdown(
                ui.section_head("Recommended for you", "from your taste profile"),
                unsafe_allow_html=True,
            )
            movie_card.render_grid(
                [engine.row(p.movie_id) for p in picks],
                key="home_for_you",
                columns=4,
                scores=[p.score for p in picks],
                reasons=[p.reasons for p in picks],
            )

    saved_items = database.list_items()
    if saved_items:
        ids = [int(i["movie_id"]) for i in saved_items][:4]
        rows = [engine.row(i) for i in ids if engine.has_movie(i)]
        if rows:
            st.markdown(ui.section_head("From your watchlist", f"{saved['total']} saved"),
                        unsafe_allow_html=True)
            movie_card.render_grid(rows, key="home_saved", columns=4,
                                   actions=("details", "save", "similar"))

    # ── Continue exploring ──────────────────────────────────────────────────
    if len(recent) > 1:
        rows = [engine.row(i) for i in recent[1:5] if engine.has_movie(i)]
        if rows:
            st.markdown(ui.section_head("Continue exploring", "recently opened"),
                        unsafe_allow_html=True)
            movie_card.render_grid(rows, key="home_recent", columns=4)

    # ── Rating-driven rows (only when the TMDB metadata is present) ─────────
    rated = df["rating"].notna()
    if rated.any():
        votes = df["vote_count"].fillna(0)

        top = df.loc[rated & (votes >= 500)].sort_values(["rating", "vote_count"], ascending=False)
        if len(top) >= 4:
            st.markdown(
                ui.section_head("Top rated", "rating ≥ 7 with a real audience"),
                unsafe_allow_html=True,
            )
            movie_card.render_grid(_rows(top.head(4)), key="home_top", columns=4)

        gems = df.loc[rated & (df["rating"] >= 7.5) & (votes < 600)]
        gems = gems.sort_values("rating", ascending=False)
        if len(gems) >= 4:
            st.markdown(
                ui.section_head("Hidden gems", "loved by few, unknown to most"),
                unsafe_allow_html=True,
            )
            movie_card.render_grid(_rows(gems.head(4)), key="home_gems", columns=4)

    if df["year"].notna().any():
        recent = df.loc[df["year"] >= 2014].sort_values("year", ascending=False)
        if len(recent) >= 4:
            st.markdown(
                ui.section_head("Recently released", "newest in the catalogue"),
                unsafe_allow_html=True,
            )
            movie_card.render_grid(_rows(recent.head(4)), key="home_recent_years", columns=4)

    # ── Catalogue facts ─────────────────────────────────────────────────────
    st.markdown(ui.section_head("Catalogue at a glance"), unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    genre_total = df["genres"].explode().nunique()
    with k1:
        st.markdown(ui.kpi("Movies", f"{len(df):,}", "unique TMDB ids"), unsafe_allow_html=True)
    with k2:
        st.markdown(ui.kpi("Genres", str(genre_total), "derived from tags"), unsafe_allow_html=True)
    with k3:
        st.markdown(ui.kpi("Saved", str(saved["total"]), "in your watchlist"), unsafe_allow_html=True)
    with k4:
        st.markdown(ui.kpi("Watched", str(saved["watched"]), "marked complete"), unsafe_allow_html=True)

    theme.footer_note()


def _surprise(engine) -> None:
    nonce = st.session_state.get("roulette_nonce", 0) + 1
    st.session_state["roulette_nonce"] = nonce
    pick = recommendation_service.surprise_me(
        engine, nonce=nonce, exclude_ids={int(st.session_state["roulette_id"])}
        if st.session_state.get("roulette_id") else None,
    )
    if pick is not None:
        st.session_state["roulette_id"] = int(pick["movie_id"])
        st.rerun()
