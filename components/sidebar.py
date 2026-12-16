"""Sidebar: brand, navigation and a compact catalogue/user summary."""

from __future__ import annotations

import streamlit as st

from components import app_state, theme
from config import APP_NAME, TAGLINE
from database import database
from services import enrichment_service


def render(engine) -> str:
    """Draw the full left sidebar and return the page the user picked."""
    with st.sidebar:
        # ── 1. Brand Header ──
        st.markdown(
            f'<div class="brand"><div class="brand-mark">CM</div>'
            f'<div class="brand-name">{APP_NAME}</div></div>'
            f'<div class="brand-tag">{TAGLINE}</div>',
            unsafe_allow_html=True,
        )

        # ── 2. Navigation Tabs (radio group styled as nav list by CSS) ──
        page = st.radio(
            "Navigate",
            app_state.PAGES,
            key="nav",
            label_visibility="collapsed",
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        # ── 3. Catalogue & User Info Stats ──
        counts = database.counts()
        stats = enrichment_service.status()
        st.markdown(
            f'<div class="side-stat"><span>Catalogue</span><b>{len(engine):,} movies</b></div>'
            f'<div class="side-stat"><span>Saved</span><b>{counts["total"]}</b></div>'
            f'<div class="side-stat"><span>Watched</span><b>{counts["watched"]}</b></div>'
            f'<div class="side-stat"><span>Posters</span>'
            f'<b>{"TMDB" if stats["enabled"] else "Generated"}</b></div>',
            unsafe_allow_html=True,
        )

        # ── 4. Theme / Appearance Toggle ──
        st.markdown('<div class="nav-section">Appearance</div>', unsafe_allow_html=True)
        theme.toggle()

        # ── 5. Footer Caption ──
        if not stats["enabled"]:
            st.caption(
                "Posters come from Wikipedia and are cached locally. Set `TMDB_API_KEY` "
                "for official artwork, release years and ratings."
            )

    return page
