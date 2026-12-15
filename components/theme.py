"""Theme injection: two palettes, one stylesheet.

Streamlit's own theme is fixed at start-up (`set_page_config` has no theme
argument in 1.68, and `st.context.theme` is read-only), so the mode is applied by
swapping CSS custom properties: `assets/css/style.css` is written entirely
against variables, and this module injects the active set afterwards. A handful
of Streamlit/BaseWeb internals that compute their own colours are overridden
explicitly at the end of the stylesheet.
"""

from __future__ import annotations

import streamlit as st

from config import CSS_PATH

MODES = ("Dark", "Light")

# Ink-and-vermilion: warm neutrals, one saturated accent, a teal secondary.
# Both modes share the accent family; only lightness and warmth change.
PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0B0C14", "surface": "#131523", "surface-2": "#181B2B",
        "card": "#171A29", "card-hover": "#1E2233", "sidebar": "#090A10",
        "text": "#F2F3F8", "muted": "#9BA0B4", "dim": "#6F7488",
        "accent": "#7C6BFF", "accent-deep": "#6250E8", "on-accent": "#FFFFFF",
        "accent-2": "#22D3EE", "success": "#34D399", "danger": "#F87171",
        "line": "rgba(255,255,255,0.09)", "line-strong": "rgba(255,255,255,0.16)",
        "tint": "rgba(255,255,255,0.04)", "tint-strong": "rgba(255,255,255,0.09)",
        "accent-tint": "rgba(124,107,255,0.15)", "accent-line": "rgba(124,107,255,0.38)",
        "scrim": "rgba(9,10,16,0.82)",
        "glow-1": "rgba(124,107,255,0.18)", "glow-2": "rgba(34,211,238,0.11)",
        "shadow": "0 14px 34px rgba(0,0,0,0.48)", "card-shadow": "rgba(0,0,0,0.35)",
    },
    "light": {
        "bg": "#F7F7FB", "surface": "#FFFFFF", "surface-2": "#FFFFFF",
        "card": "#FFFFFF", "card-hover": "#FBFBFE", "sidebar": "#EFEFF6",
        "text": "#14151F", "muted": "#5B6072", "dim": "#8A8FA3",
        "accent": "#5B4BE0", "accent-deep": "#4A3BC7", "on-accent": "#FFFFFF",
        "accent-2": "#0E7490", "success": "#15803D", "danger": "#B91C1C",
        "line": "rgba(20,21,31,0.10)", "line-strong": "rgba(20,21,31,0.18)",
        "tint": "rgba(20,21,31,0.035)", "tint-strong": "rgba(20,21,31,0.07)",
        "accent-tint": "rgba(91,75,224,0.10)", "accent-line": "rgba(91,75,224,0.28)",
        "scrim": "rgba(255,255,255,0.86)",
        "glow-1": "rgba(91,75,224,0.10)", "glow-2": "rgba(14,116,144,0.07)",
        "shadow": "0 10px 26px rgba(20,21,31,0.10)", "card-shadow": "rgba(20,21,31,0.06)",
    },
}


def current_mode() -> str:
    mode = st.session_state.get("theme", "Dark")
    return mode if mode in MODES else "Dark"


def _variables(mode: str) -> str:
    palette = PALETTES["light" if mode == "Light" else "dark"]
    body = "".join(f"--{key}:{value};" for key, value in palette.items())
    return f":root{{{body}}}"


@st.cache_data
def _stylesheet() -> str:
    try:
        return CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


def inject() -> None:
    """Load the stylesheet, then the active palette on top of it."""
    mode = current_mode()
    st.markdown(f"<style>{_stylesheet()}</style>", unsafe_allow_html=True)
    st.markdown(f"<style>{_variables(mode)}</style>", unsafe_allow_html=True)
    # Tell the browser how to render native scrollbars and form controls.
    scheme = "light" if mode == "Light" else "dark"
    st.markdown(f"<style>:root{{color-scheme:{scheme};}}</style>", unsafe_allow_html=True)


def toggle() -> None:
    """Appearance switch, rendered at the foot of the sidebar."""
    st.radio(
        "Appearance",
        MODES,
        key="theme",
        horizontal=True,
        label_visibility="collapsed",
    )


def hero(
    *,
    movie_id: int,
    title: str,
    genres: list[str],
    overview: str,
    poster_html: str,
    chips_html: str = "",
    eyebrow: str = "Tonight's pick",
) -> str:
    """Hero banner markup (poster on the left, copy on the right)."""
    return (
        f'<div class="hero">'
        f"<div>{poster_html}</div>"
        f"<div>"
        f'<div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1>"
        f'<div class="hero-meta">{chips_html}</div>'
        f"<p>{overview}</p>"
        f"</div></div>"
    )


def footer_note() -> None:
    st.markdown(
        '<div style="margin-top:2.4rem;padding-top:1rem;border-top:1px solid var(--line);'
        'font-size:0.74rem;color:var(--dim);line-height:1.6">'
        "<b>CineMatch</b> · Discover movies beyond your usual watchlist.<br>"
        "Content-based recommendations computed locally from the TMDB 5000 tag dataset. "
        "Posters are fetched from Wikipedia and cached on this machine. No streaming, no downloads."
        "</div>",
        unsafe_allow_html=True,
    )
