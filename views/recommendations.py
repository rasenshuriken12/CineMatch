"""Recommendations: the core page. Same engine, far better presentation."""

from __future__ import annotations

import streamlit as st

from components import charts, filters, movie_card, theme, ui
from config import DEFAULT_TOP_N, MAX_TOP_N
from database import database
from models.recommendation_engine import METHODS
from models.model_loader import engine_for
from services import recommendation_service


def render(engine) -> None:
    st.markdown(
        ui.page_head(
            "Recommendations",
            "Find films like the one you loved",
            "Pick a movie and CineMatch ranks the catalogue by cosine similarity over the "
            "tag vectors from your notebook. Every result explains itself from real metadata.",
        ),
        unsafe_allow_html=True,
    )

    # ── Query movie ─────────────────────────────────────────────────────────
    titles = engine.df["title"].tolist()
    seed_id = st.session_state.get("seed_id")
    default_index = 0
    if seed_id and engine.has_movie(int(seed_id)):
        try:
            default_index = titles.index(engine.title_of(int(seed_id)))
        except ValueError:
            default_index = 0

    q1, q2 = st.columns([2.6, 1])
    with q1:
        picked = st.selectbox(
            "Choose a movie",
            titles,
            index=default_index,
            key="rec_movie_pick",
            help="Type to search the full catalogue.",
        )
    with q2:
        k = st.slider("How many", 4, MAX_TOP_N, DEFAULT_TOP_N, key="rec_k")

    matches = engine.df.loc[engine.df["title_lower"] == str(picked).strip().lower()]
    if matches.empty:
        st.markdown(
            ui.empty_state("Movie not found", "Pick a title from the list."),
            unsafe_allow_html=True,
        )
        return
    movie_id = int(matches.iloc[0]["movie_id"])

    # ── Controls ────────────────────────────────────────────────────────────
    with st.expander("Refine the recommendations", expanded=False):
        method = st.radio(
            "Ranking model",
            list(METHODS),
            format_func=lambda m: METHODS[m],
            horizontal=True,
            key="rec_method",
            help="Bag of Words is the notebook's own configuration. TF-IDF is an "
                 "alternative weighting you can compare against it.",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            genre_opts = [g for g in engine.df["genres"].explode().dropna().unique()]
            wanted = filters.genre_filter(genre_opts, key="rec_genres", label="Only these genres")
        with c2:
            min_rating = filters.rating_filter(engine.df, key="rec_rating")
        with c3:
            diversify = st.toggle(
                "Diversify results",
                value=True,
                key="rec_diversify",
                help="Re-rank with MMR so the list is not six variations of the same film.",
            )
            exclude_saved = st.toggle("Hide watchlist titles", value=False, key="rec_excl")

    exclude_ids = database.saved_ids() if exclude_saved else set()

    active_engine = engine if method == "bow" else engine_for(method)
    if active_engine is not engine:
        active_engine.df = engine.df  # share the enriched catalogue frame

    recs = recommendation_service.recommend(
        active_engine,
        movie_id,
        k,
        genres=wanted,
        min_rating=min_rating,
        diversify=diversify,
        exclude_ids=exclude_ids,
    )

    # ── Seed summary ────────────────────────────────────────────────────────
    seed_row = engine.row(movie_id)
    st.markdown(
        f'<div class="panel panel-tight" style="margin:0.9rem 0 0.2rem">'
        f'<div class="eyebrow">Because you liked</div>'
        f'<div style="font-size:1.05rem;font-weight:700;margin:0.1rem 0 0.35rem">'
        f'{ui.esc(seed_row["title"])}</div>'
        f'<div class="card-meta">'
        + "".join(ui.chip(g, "violet") for g in seed_row["genres"])
        + f'{ui.chip(f"{len(recs)} results", "accent")}'
        + f'{ui.chip("MMR diversified" if diversify else "pure similarity", "muted")}'
        + f'{ui.chip(METHODS[method], "accent" if method == "bow" else "violet")}'
        + "</div></div>",
        unsafe_allow_html=True,
    )

    if not recs:
        st.markdown(
            ui.empty_state(
                "No results for these filters",
                "Loosen the genre or rating filter — the engine always has neighbours, "
                "the filters removed them.",
            ),
            unsafe_allow_html=True,
        )
        theme.footer_note()
        return

    movie_card.render_grid(
        [engine.row(r.movie_id) for r in recs],
        key="rec_grid",
        columns=4,
        scores=[r.score for r in recs],
        reasons=[r.reasons for r in recs],
        actions=("details", "save", "similar"),
    )

    # ── Method comparison ───────────────────────────────────────────────────
    # Gated behind a checkbox: building the second vectoriser costs ~2 s, and an
    # expander still executes its body, so it would be paid on every render.
    compare_methods = st.checkbox(
        "Compare Bag of Words vs TF-IDF for this movie",
        key="rec_compare_methods",
        help="Builds the second vectoriser once (~2 s), then it is cached.",
    )
    if compare_methods:
        other = "tfidf" if method == "bow" else "bow"
        other_engine = engine_for(other)
        other_engine.df = engine.df
        a = recommendation_service.original_ranking(active_engine, movie_id, k)
        b = recommendation_service.original_ranking(other_engine, movie_id, k)
        overlap = len({r.movie_id for r in a} & {r.movie_id for r in b})
        st.markdown(
            f"**{overlap} of {k}** titles appear in both rankings "
            f"(overlap@{k} = {overlap / max(1, k):.0%})."
        )
        rows_html = "".join(
            f'<div class="rank-cell">{i}. {ui.esc(x.title)}</div>'
            f'<div class="rank-cell">{i}. {ui.esc(y.title)}</div>'
            for i, (x, y) in enumerate(zip(a, b), start=1)
        )
        st.markdown(
            f'<div class="rank-table"><div class="rank-head">{ui.esc(METHODS[method])}</div>'
            f'<div class="rank-head">{ui.esc(METHODS[other])}</div>{rows_html}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Both use cosine similarity on the same `tags` text; only the weighting "
            "differs. Counts weight every word equally, TF-IDF down-weights words that "
            "appear across the whole catalogue."
        )

    # ── Ranking comparison ──────────────────────────────────────────────────
    if diversify:
        with st.expander("Compare original vs diversified ranking", expanded=False):
            original = recommendation_service.original_ranking(active_engine, movie_id, k)
            rows_html = "".join(
                f'<div class="rank-cell">{i}. {ui.esc(a.title)}</div>'
                f'<div class="rank-cell">{i}. {ui.esc(b.title)}</div>'
                for i, (a, b) in enumerate(zip(original, recs), start=1)
            )
            st.markdown(
                '<div class="rank-table">'
                '<div class="rank-head">Pure similarity</div>'
                '<div class="rank-head">Diversified</div>'
                f"{rows_html}</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Left column is the untouched engine order; right column is the MMR "
                "re-rank (λ = 0.85, max 3 titles per genre, relevance floor 25% of the "
                "top score). The top match is always kept in first place."
            )

    with st.expander("Similarity scores", expanded=False):
        st.plotly_chart(
            charts.score_bars([r.title for r in recs], [r.score for r in recs]),
            width="stretch",
            theme=None,
        )
        st.caption(
            "Cosine similarity between the two tag vectors. Absolute values are low "
            "by nature in a 50k-dimensional space — rank order is what matters."
        )

    theme.footer_note()
