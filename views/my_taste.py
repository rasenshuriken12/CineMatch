"""My Taste: a profile built only from explicit user actions, plus its maths."""

from __future__ import annotations

import streamlit as st

from components import charts, movie_card, theme, ui
from database import database
from services import recommendation_service, taste_service


def render(engine) -> None:
    st.markdown(
        ui.page_head(
            "My Taste",
            "Your movie profile",
            "Calculated from what you save, favourite, watch and open — nothing else. "
            "No demographics, no tracking, no guessing.",
        ),
        unsafe_allow_html=True,
    )

    profile = taste_service.build_profile(engine.df)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(ui.kpi("Saved", str(profile.saved), "in watchlist"), unsafe_allow_html=True)
    with k2:
        st.markdown(ui.kpi("Favourites", str(profile.favorites)), unsafe_allow_html=True)
    with k3:
        st.markdown(ui.kpi("Watched", str(profile.watched)), unsafe_allow_html=True)
    with k4:
        st.markdown(ui.kpi("Explored", str(profile.explored), "distinct movies opened"),
                    unsafe_allow_html=True)

    if not profile.signal_ids:
        st.markdown(
            ui.empty_state(
                "Not enough signals yet",
                "Save or open a few movies and this page fills in. Personalised "
                "recommendations switch on after 3 distinct movies.",
            ),
            unsafe_allow_html=True,
        )
        theme.footer_note()
        return

    # ── Charts ──────────────────────────────────────────────────────────────
    g1, g2 = st.columns([1.35, 1])
    with g1:
        st.plotly_chart(
            charts.genre_bar(taste_service.genre_frame(profile)), width="stretch", theme=None
        )
    with g2:
        if profile.by_collection:
            st.plotly_chart(
                charts.collection_donut(profile.by_collection), width="stretch", theme=None
            )
        else:
            st.markdown(
                ui.empty_state("No collections", "Saved movies will appear here."),
                unsafe_allow_html=True,
            )

    timeline = taste_service.timeline_frame()
    if not timeline.empty and len(timeline) > 1:
        st.plotly_chart(charts.activity_line(timeline), width="stretch", theme=None)

    # ── Top lists ───────────────────────────────────────────────────────────
    t1, t2, t3 = st.columns(3)
    with t1:
        rows = "".join(
            f'<div class="side-stat"><span>{ui.esc(g)}</span><b>{s:.1f}</b></div>'
            for g, s in profile.top_genres[:6]
        )
        st.markdown(
            f'<div class="panel panel-tight"><div class="kpi-label">Top genres</div>'
            f'<div style="margin-top:0.5rem">{rows}</div></div>',
            unsafe_allow_html=True,
        )
    with t2:
        if profile.top_directors:
            rows = "".join(
                f'<div class="side-stat"><span>{ui.esc(d)}</span><b>{n}</b></div>'
                for d, n in profile.top_directors
            )
        else:
            rows = '<div class="card-meta">Directors need TMDB enrichment.</div>'
        st.markdown(
            f'<div class="panel panel-tight"><div class="kpi-label">Favourite directors</div>'
            f'<div style="margin-top:0.5rem">{rows}</div></div>',
            unsafe_allow_html=True,
        )
    with t3:
        if profile.top_actors:
            rows = "".join(
                f'<div class="side-stat"><span>{ui.esc(a)}</span><b>{n}</b></div>'
                for a, n in profile.top_actors
            )
        else:
            rows = '<div class="card-meta">Cast needs TMDB enrichment.</div>'
        st.markdown(
            f'<div class="panel panel-tight"><div class="kpi-label">Favourite actors</div>'
            f'<div style="margin-top:0.5rem">{rows}</div></div>',
            unsafe_allow_html=True,
        )

    if profile.avg_rating is not None:
        st.caption(f"Average rating of the movies you saved: {profile.avg_rating:.2f} / 10")

    # ── Personalised picks ──────────────────────────────────────────────────
    st.markdown(
        ui.section_head("Picks for your profile", "affinity to your saved titles"),
        unsafe_allow_html=True,
    )
    if not profile.has_enough_data:
        st.markdown(
            ui.empty_state(
                "One more step",
                f"{len(profile.signal_ids)} of {taste_service.MIN_SIGNALS} movies needed. "
                "Personalisation stays off until there is enough signal to be meaningful.",
            ),
            unsafe_allow_html=True,
        )
    else:
        picks = recommendation_service.personalised(
            engine, profile.signal_ids, k=8, exclude_ids=database.saved_ids()
        )
        movie_card.render_grid(
            [engine.row(p.movie_id) for p in picks],
            key="taste_picks",
            columns=4,
            scores=[p.score for p in picks],
            reasons=[p.reasons for p in picks],
            actions=("details", "save", "similar"),
        )

    # ── Transparency + reset ────────────────────────────────────────────────
    with st.expander("How this profile is calculated", expanded=False):
        st.markdown(
            f"{profile.explanation}\n\n"
            "**Genre weighting** — every movie you interacted with contributes its "
            "genres, multiplied by the strongest signal it carries:\n\n"
            "| Signal | Weight |\n| --- | --- |\n"
            f"| Favourite | {taste_service.WEIGHTS['favorite']} |\n"
            f"| Watched | {taste_service.WEIGHTS['watched']} |\n"
            f"| Saved | {taste_service.WEIGHTS['saved']} |\n"
            f"| Opened (view) | {taste_service.WEIGHTS['view']} |\n\n"
            "**Personalised picks** — the mean TF-IDF vector of your saved titles is "
            "compared against every movie with cosine similarity; the closest titles "
            "that you have not already saved are shown. Fewer than "
            f"{taste_service.MIN_SIGNALS} saved movies and the profile stays off, because "
            "a single film is not a taste."
        )

        st.markdown("**Reset profile** — this deletes your watchlist and interaction history.")
        confirm = st.checkbox("I understand this cannot be undone", key="taste_reset_confirm")
        if st.button("Reset my profile", disabled=not confirm, key="taste_reset"):
            taste_service.reset_profile()
            st.toast("Profile cleared")
            st.rerun()

    theme.footer_note()
