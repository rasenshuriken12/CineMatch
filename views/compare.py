"""Compare two movies side by side. Neutral presentation, no fake verdicts."""

from __future__ import annotations

import streamlit as st

from components import charts, theme, ui
from database import database
from services import poster_service
from services import comparison_service


def _missing(text: str = "Not in this dataset") -> str:
    return f'<span class="cmp-missing">{ui.esc(text)}</span>'


def _value(available: bool, value, suffix: str = "") -> str:
    if not available or value is None:
        return _missing()
    if isinstance(value, float):
        return f'<span class="cmp-value">{value:.1f}{suffix}</span>'
    return f'<span class="cmp-value">{ui.esc(value)}{suffix}</span>'


def _row(label: str, left: str, right: str) -> str:
    return (
        f'<div class="cmp-row"><div>{left}</div>'
        f'<div class="cmp-label">{ui.esc(label)}</div>'
        f"<div style='text-align:right'>{right}</div></div>"
    )


def render(engine) -> None:
    st.markdown(
        ui.page_head(
            "Compare",
            "Two films, side by side",
            "Facts, genres and metadata overlap. CineMatch does not declare a winner — "
            "with no ratings in this dataset, any 'better' claim would be invented.",
        ),
        unsafe_allow_html=True,
    )

    titles = engine.df["title"].tolist()
    preset_a = st.session_state.get("compare_a")

    c1, c2 = st.columns(2)
    with c1:
        index_a = titles.index(engine.title_of(int(preset_a))) if preset_a and engine.has_movie(int(preset_a)) else 0
        left_title = st.selectbox("First movie", titles, index=index_a, key="cmp_left")
    with c2:
        right_title = st.selectbox(
            "Second movie", titles, index=min(1, len(titles) - 1), key="cmp_right"
        )

    left_row = engine.df.loc[engine.df["title_lower"] == left_title.lower()].iloc[0]
    right_row = engine.df.loc[engine.df["title_lower"] == right_title.lower()].iloc[0]

    if int(left_row["movie_id"]) == int(right_row["movie_id"]):
        st.info("Pick two different movies to compare.")
        return

    result = comparison_service.compare(
        engine, int(left_row["movie_id"]), int(right_row["movie_id"])
    )

    # ── Posters and headlines ───────────────────────────────────────────────
    cmp_posters = poster_service.ensure_posters([left_row, right_row])
    p1, p2 = st.columns(2, gap="large")
    for col, side in ((p1, result.left), (p2, result.right)):
        with col:
            st.markdown(
                ui.poster(side["movie_id"], side["title"],
                          side["genres"][0] if side["genres"] else "",
                          cmp_posters.get(int(side["movie_id"])), large=True),
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div style="font-size:1.15rem;font-weight:720;margin:0.6rem 0 0.3rem">'
                f'{ui.esc(side["title"])}</div>'
                f'<div class="hero-meta">'
                + "".join(ui.chip(g, "violet") for g in side["genres"])
                + "</div>",
                unsafe_allow_html=True,
            )
            if side["overview"]:
                st.markdown(
                    f'<p style="font-size:0.82rem;color:var(--muted);line-height:1.6">'
                    f'{ui.esc(side["overview"])}</p>',
                    unsafe_allow_html=True,
                )

    # ── Fact table ──────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Fact sheet"), unsafe_allow_html=True)
    rows_html = [
        _row("Year", _value(result.left["year_available"], result.left["year"]),
             _value(result.right["year_available"], result.right["year"])),
        _row("Rating", _value(result.left["rating_available"], result.left["rating"], " / 10"),
             _value(result.right["rating_available"], result.right["rating"], " / 10")),
        _row("Runtime", _value(result.left["runtime_available"], result.left["runtime"], " min"),
             _value(result.right["runtime_available"], result.right["runtime"], " min")),
        _row("Language", _value(result.left["language_available"], result.left["language"]),
             _value(result.right["language_available"], result.right["language"])),
        _row("Director", _value(result.left["director_available"], result.left["director"]),
             _value(result.right["director_available"], result.right["director"])),
        _row("Cast", _value(result.left["cast_available"], ", ".join(result.left["cast"] or [])),
             _value(result.right["cast_available"], ", ".join(result.right["cast"] or []))),
        _row(
            "Genres",
            f'<span class="cmp-value">{ui.esc(", ".join(result.left["genres"]) or "—")}</span>',
            f'<span class="cmp-value">{ui.esc(", ".join(result.right["genres"]) or "—")}</span>',
        ),
        _row(
            "Similarity",
            f'<span class="cmp-value">{result.similarity:.3f}</span>',
            f'<span class="cmp-value">{result.similarity:.3f}</span>',
        ),
    ]
    st.markdown(f'<div class="panel">{"".join(rows_html)}</div>', unsafe_allow_html=True)

    if not any([result.left["rating_available"], result.right["rating_available"]]):
        st.caption(
            "Year, rating, runtime, language and cast come from TMDB enrichment. "
            "Set `TMDB_API_KEY` to populate them; without it these fields stay empty "
            "rather than being guessed."
        )

    # ── Overlap ─────────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Overlap"), unsafe_allow_html=True)
    o1, o2, o3 = st.columns([1.1, 1.1, 1.3])
    with o1:
        chips = "".join(ui.chip(g, "success") for g in result.shared_genres) or _missing("none")
        st.markdown(
            f'<div class="panel panel-tight"><div class="kpi-label">Shared genres</div>'
            f'<div class="hero-meta" style="margin-top:0.45rem">{chips}</div></div>',
            unsafe_allow_html=True,
        )
    with o2:
        chips = (
            "".join(ui.chip(g, "accent") for g in result.left_only_genres)
            + "".join(ui.chip(g, "muted") for g in result.right_only_genres)
        ) or _missing("none")
        st.markdown(
            f'<div class="panel panel-tight"><div class="kpi-label">Different genres</div>'
            f'<div class="hero-meta" style="margin-top:0.45rem">{chips}</div></div>',
            unsafe_allow_html=True,
        )
    with o3:
        terms = ", ".join(result.shared_terms) or "no shared distinctive terms"
        st.markdown(
            f'<div class="panel panel-tight"><div class="kpi-label">Shared plot terms</div>'
            f'<div style="font-size:0.82rem;color:var(--muted);margin-top:0.4rem;line-height:1.5">'
            f"{ui.esc(terms)}</div></div>",
            unsafe_allow_html=True,
        )

    if result.shared_cast:
        st.markdown(
            '<div class="panel panel-tight" style="margin-top:0.6rem">'
            '<div class="kpi-label">Shared cast</div>'
            f'<div style="font-size:0.82rem;color:var(--muted);margin-top:0.35rem">'
            f'{ui.esc(", ".join(result.shared_cast))}</div></div>',
            unsafe_allow_html=True,
        )

    # ── Charts + notes ──────────────────────────────────────────────────────
    g1, g2 = st.columns([1.2, 1])
    with g1:
        axis = sorted(set(result.left["genres"]) | set(result.right["genres"]))
        st.plotly_chart(
            charts.compare_radar(result.left, result.right, axis), width="stretch", theme=None
        )
    with g2:
        st.markdown(
            '<div class="panel"><div class="kpi-label" style="margin-bottom:0.5rem">Reading this</div>'
            + "".join(
                f'<div style="font-size:0.82rem;color:var(--muted);line-height:1.55;'
                f'margin-bottom:0.5rem">• {ui.esc(n)}</div>'
                for n in result.verdict_notes
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    # ── Actions ─────────────────────────────────────────────────────────────
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        if st.button("Similar to the first", width="stretch", key="cmp_sim_a"):
            from components import app_state

            app_state.seed_movie(int(result.left["movie_id"]))
            st.rerun()
    with a2:
        if st.button("Similar to the second", width="stretch", key="cmp_sim_b"):
            from components import app_state

            app_state.seed_movie(int(result.right["movie_id"]))
            st.rerun()
    with a3:
        saved_a = database.is_saved(int(result.left["movie_id"]))
        if st.button("Save first" if not saved_a else "Remove first", width="stretch", key="cmp_save_a"):
            from components import app_state

            app_state.toggle_save(int(result.left["movie_id"]), result.left["title"])
            st.rerun()
    with a4:
        saved_b = database.is_saved(int(result.right["movie_id"]))
        if st.button("Save second" if not saved_b else "Remove second", width="stretch", key="cmp_save_b"):
            from components import app_state

            app_state.toggle_save(int(result.right["movie_id"]), result.right["title"])
            st.rerun()

    theme.footer_note()
