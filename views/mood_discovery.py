"""Mood Discovery: rule-based mood → catalogue ranking, with the rule shown."""

from __future__ import annotations

import streamlit as st

from components import charts, movie_card, theme, ui
from services import mood_service


def render(engine) -> None:
    df = engine.df

    st.markdown(
        ui.page_head(
            "Mood Discovery",
            "What are you in the mood for?",
            "Each mood is an explicit rule: weighted genres plus plot keywords found in the "
            "tag metadata. No ML classifier is involved, and every match shows its reasons.",
        ),
        unsafe_allow_html=True,
    )

    coverage = mood_service.coverage(df)
    moods = [m for m in mood_service.mood_names() if coverage.get(m, 0) > 0]

    # ── Mood cards ──────────────────────────────────────────────────────────
    current = st.session_state.get("mood", moods[0] if moods else "")
    rows = [moods[i : i + 5] for i in range(0, len(moods), 5)]
    for row in rows:
        cols = st.columns(len(row), gap="medium")
        for col, mood in zip(cols, row):
            with col:
                active = mood == current
                border = "border-color:rgba(229,168,59,0.55);" if active else ""
                st.markdown(
                    f'<div class="mood-card" style="{border}">'
                    f'<h4>{ui.esc(mood)}</h4>'
                    f"<p>{ui.esc(mood_service.mood_blurb(mood))}</p>"
                    f'<p style="margin-top:0.4rem;color:var(--dim);font-size:0.68rem">'
                    f"{coverage.get(mood, 0):,} films match</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Selected" if active else "Explore",
                    key=f"mood_{mood}",
                    width="stretch",
                    type="primary" if active else "secondary",
                ):
                    st.session_state["mood"] = mood
                    st.rerun()

    if not current:
        st.markdown(
            ui.empty_state("No moods available", "The catalogue could not be scored for moods."),
            unsafe_allow_html=True,
        )
        return

    # ── Selected mood ───────────────────────────────────────────────────────
    st.markdown(
        ui.section_head(f"{current}", mood_service.mood_blurb(current)), unsafe_allow_html=True
    )

    f1, f2, f3 = st.columns([1, 1, 1.4])
    with f1:
        k = st.slider("Results", 4, 24, 12, key="mood_k")
    with f2:
        min_score = st.slider("Minimum match strength", 0.2, 0.9, 0.35, 0.05, key="mood_min")
    with f3:
        refine = st.multiselect(
            "Narrow by genre",
            [g for g in df["genres"].explode().dropna().unique()],
            key="mood_genres",
            placeholder="Any genre",
        )

    allowed = None
    if refine:
        allowed = set(
            int(m) for m in df.loc[df["genres"].map(lambda gs: any(g in gs for g in refine)), "movie_id"]
        )

    matches = mood_service.discover(
        df, current, k=k, min_score=min_score, allowed_ids=allowed
    )

    if not matches:
        st.markdown(
            ui.empty_state(
                "Nothing clears the bar",
                "Lower the match strength or remove the genre filter — the rule is strict on purpose.",
            ),
            unsafe_allow_html=True,
        )
        theme.footer_note()
        return

    movie_card.render_grid(
        [engine.row(m.movie_id) for m in matches],
        key=f"mood_grid_{current.replace(' ', '_')}",
        columns=4,
        scores=[m.score for m in matches],
        reasons=[[m.reason()] for m in matches],
        actions=("details", "save", "similar"),
    )

    # ── Rule transparency ───────────────────────────────────────────────────
    with st.expander("How this mood is scored", expanded=False):
        rule = mood_service.MOOD_RULES[current]
        weights = ", ".join(f"{g} {w:g}" for g, w in rule["genres"].items())
        st.markdown(
            f"**Genres and weights** — {weights}\n\n"
            f"**Plot keywords watched for** — {', '.join(rule['keywords'])}\n\n"
            "**Formula** — `score = 0.65 × (matched genre weight ÷ total weight) "
            "+ 0.35 × min(1, keyword hits ÷ 4)`. A film must clear the minimum match "
            "strength you set, so weak genre-only matches stay out."
        )
        st.plotly_chart(
            charts.score_bars([m.title for m in matches[:10]], [m.score for m in matches[:10]]),
            width="stretch",
            theme=None,
        )

    theme.footer_note()
