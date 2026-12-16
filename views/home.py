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
    """DataFrame -> list of rows."""
    return [row for _, row in frame.iterrows()]


def _featured(engine):
    """Deterministic daily pick — stable across reruns, changes once a day."""
    df = engine.df
    pool = df.loc[(df["genres"].map(len) >= 2) & (df["overview"].str.len() >= 120)]
    if pool.empty:
        pool = df
    seed = int(hashlib.md5(str(date.today()).encode()).hexdigest()[:8], 16)
    return pool.iloc[seed % len(pool)]


def _top10_ids(df) -> set[int]:
    """The 10 movies in the global top 10 by rating (tiebreak by vote_count)."""
    sort_cols = ["rating"] + (["vote_count"] if "vote_count" in df.columns else [])
    asc = [False] * len(sort_cols)
    top = df.sort_values(sort_cols, ascending=asc).head(10)
    return set(int(x) for x in top["movie_id"])


def render(engine) -> None:
    df = engine.df
    featured = _featured(engine)
    saved = database.counts()
    top10_ids = _top10_ids(df)

    # ── Page header ─────────────────────────────────────────────────────────
    st.markdown(
        ui.page_head(
            "CineMatch",
            "Discover movies beyond your usual watchlist.",
            f"Content-based recommendations over a {len(df):,}-film catalogue. "
            "Pick a film you love and CineMatch finds its closest neighbours in "
            "plot, genre and cast space.",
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
                featured["movie_id"],
                featured["title"],
                featured["genres"][0] if featured["genres"] else "",
                featured_poster,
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

    # ── Browse by genre ─────────────────────────────────────────────────────
    st.markdown(
        ui.section_head("Browse by genre", "derived from the tag metadata"),
        unsafe_allow_html=True,
    )
    top_genres = df["genres"].explode().value_counts().head(8).index.tolist()
    genre_cols = st.columns(len(top_genres) if top_genres else 1)
    for col, genre in zip(genre_cols, top_genres):
        with col:
            if st.button(genre, key=f"gshort_{genre}", width="stretch"):
                st.session_state["flt_genres"] = [genre]
                st.session_state["explore_page"] = 1
                app_state.goto("Explore Movies")
                st.rerun()

    # ── Surprise pick (only after pressing Surprise me) ─────────────────────
    roulette_id = st.session_state.get("roulette_id")
    if roulette_id and engine.has_movie(int(roulette_id)):
        movie_card.render_row(
            "Surprise pick",
            [engine.row(int(roulette_id))],
            key="home_roulette",
            note="random from the catalogue",
            top10_ids=top10_ids,
        )

    # ── 1. Continue Watching ────────────────────────────────────────────────
    recent = app_state.recent_ids()
    if recent:
        rows = [engine.row(i) for i in recent[:10] if engine.has_movie(i)]
        if rows:
            movie_card.render_row(
                "Continue Watching",
                rows,
                key="home_continue",
                note="recently opened",
                top10_ids=top10_ids,
            )

    # ── 2. Trending (Top 10) ────────────────────────────────────────────────
    if "popularity" in df.columns:
        trending = df.sort_values("popularity", ascending=False).head(10)
    else:
        trending = df.sort_values("rating", ascending=False).head(10)

    movie_card.render_row(
        "Trending",
        _rows(trending),
        key="home_trending",
        note="Top 10 this week",
        top10_ids=top10_ids,
    )

    # ── 3. Recommended for you ──────────────────────────────────────────────
    profile = taste_service.build_profile(df)
    if profile.has_enough_data:
        picks = recommendation_service.personalised(
            engine, profile.signal_ids, k=10, exclude_ids=database.saved_ids()
        )
        if picks:
            movie_card.render_row(
                "Recommended for you",
                [engine.row(p.movie_id) for p in picks],
                key="home_for_you",
                note="from your taste profile",
                scores=[p.score for p in picks],
                top10_ids=top10_ids,
            )
    elif recent:
        seed_id = recent[0]
        recs = recommendation_service.recommend(engine, seed_id, k=10)
        if recs:
            movie_card.render_row(
                "Recommended for you",
                [engine.row(r.movie_id) for r in recs],
                key="home_rec_cold",
                note=f"similar to {engine.title_of(seed_id)}",
                scores=[r.score for r in recs],
                top10_ids=top10_ids,
            )

    # ── 4. Most watched ─────────────────────────────────────────────────────
    if "vote_count" in df.columns:
        most_watched = df.sort_values("vote_count", ascending=False).head(10)
    elif "popularity" in df.columns:
        most_watched = df.sort_values("popularity", ascending=False).head(10)
    else:
        most_watched = df.head(10)

    movie_card.render_row(
        "Most watched",
        _rows(most_watched),
        key="home_most_watched",
        note="by vote count",
        top10_ids=top10_ids,
    )

    # ── 5. Top Rated ────────────────────────────────────────────────────────
    top_rated = df.sort_values("rating", ascending=False).head(10)
    movie_card.render_row(
        "Top Rated",
        _rows(top_rated),
        key="home_top_rated",
        note="highest rated",
        top10_ids=top10_ids,
    )

    # ── From your watchlist ─────────────────────────────────────────────────
    saved_items = database.list_items()
    if saved_items:
        ids = [int(i["movie_id"]) for i in saved_items][:10]
        rows = [engine.row(i) for i in ids if engine.has_movie(i)]
        if rows:
            movie_card.render_row(
                "From your watchlist",
                rows,
                key="home_saved",
                note=f"{saved['total']} saved",
                top10_ids=top10_ids,
            )

    # ── Catalogue at a glance ───────────────────────────────────────────────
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
        engine,
        nonce=nonce,
        exclude_ids={int(st.session_state["roulette_id"])}
        if st.session_state.get("roulette_id")
        else None,
    )
    if pick is not None:
        st.session_state["roulette_id"] = int(pick["movie_id"])
        st.rerun()
