"""Top navigation bar: sticky header + horizontally scrolling nav pills."""

from __future__ import annotations

import streamlit as st

from components import app_state, theme
from config import APP_NAME, TAGLINE
from database import database
from services import enrichment_service


def render(engine) -> str:
    """Draw a sticky top bar with a single-row, horizontally scrolling nav."""
    current = app_state.page()

    # ── Row 1: Brand + stats + theme toggle ──
    with st.container(key="topnav_header"):
        b1, b2, b3 = st.columns([3.0, 2.4, 1.4], vertical_alignment="center")
        with b1:
            st.markdown(
                f'<div class="topnav-brand">'
                f'<span class="brand-mark">CM</span>'
                f'<span class="brand-name">{APP_NAME}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with b2:
            counts = database.counts()
            st.markdown(
                f'<div class="topnav-stats">'
                f'<span><b>{len(engine):,}</b> movies</span>'
                f'<span><b>{counts["total"]}</b> saved</span>'
                f'<span><b>{counts["watched"]}</b> watched</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with b3:
            theme.toggle()

    # ── Row 2: One horizontal scrolling strip of nav pills ──
    # Built as a single st.columns row wrapped in a scroll container.
    # We use custom key + CSS to force flex-nowrap + overflow-x: auto.
    with st.container(key="topnav_scroll"):
        cols = st.columns(len(app_state.PAGES), gap="small")
        for col, page in zip(cols, app_state.PAGES):
            with col:
                if st.button(
                    page,
                    key=f"nav_{page}",
                    use_container_width=False,
                    type="primary" if page == current else "secondary",
                ):
                    app_state.goto(page)
                    st.rerun()

    return app_state.page()
