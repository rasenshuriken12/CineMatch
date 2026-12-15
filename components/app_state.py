"""Session state helpers: navigation, selection and the small UI history.

Only transient interface state lives here. The watchlist is in SQLite.
"""

from __future__ import annotations

import streamlit as st

from database import database

PAGES = [
    "Home",
    "Explore Movies",
    "Recommendations",
    "Mood Discovery",
    "Compare Movies",
    "My Watchlist",
    "My Taste",
    "About the Model",
]

# Sidebar order. The CSS adds a divider before items 4, 6 and 8 so the list
# reads as four groups without needing four separate radio widgets.
_RECENT_LIMIT = 12


def init() -> None:
    st.session_state.setdefault("nav", PAGES[0])
    st.session_state.setdefault("detail_id", None)
    st.session_state.setdefault("detail_from", None)
    st.session_state.setdefault("seed_id", None)
    st.session_state.setdefault("compare_a", None)
    st.session_state.setdefault("compare_b", None)
    st.session_state.setdefault("mood", "Feel Good")
    st.session_state.setdefault("recent", [])
    st.session_state.setdefault("roulette_id", None)
    st.session_state.setdefault("search_query", "")
    st.session_state.setdefault("explore_page", 1)


def page() -> str:
    """The active page — always the sidebar widget's own value."""
    current = st.session_state.get("nav", PAGES[0])
    return current if current in PAGES else PAGES[0]


def goto(page_name: str) -> None:
    """Navigate to a page.

    Streamlit forbids writing a widget's key after the widget exists in the
    current run, so the request is parked under `_nav_target` and applied at the
    top of the next run, before the sidebar radio is created.
    """
    if page_name in PAGES:
        st.session_state["_nav_target"] = page_name
        st.session_state["detail_id"] = None


def apply_pending_nav() -> None:
    """Called once per run, before any widget is built."""
    target = st.session_state.pop("_nav_target", None)
    if target in PAGES:
        st.session_state["nav"] = target


def open_details(movie_id: int) -> None:
    """Open the detail screen, remembering the page to return to."""
    st.session_state["detail_from"] = st.session_state.get("nav", PAGES[0])
    st.session_state["detail_id"] = int(movie_id)
    mark_viewed(int(movie_id))


def close_details() -> None:
    st.session_state["detail_id"] = None
    st.session_state["detail_from"] = None


def has_detail() -> bool:
    return st.session_state.get("detail_id") is not None


def detail_navigated_away() -> bool:
    """True when the sidebar moved to another page while a detail was open."""
    if not has_detail():
        return False
    return st.session_state.get("nav") != st.session_state.get("detail_from")


def seed_movie(movie_id: int) -> None:
    """Send a movie to the Recommendations page as the query title."""
    st.session_state["seed_id"] = int(movie_id)
    st.session_state["_nav_target"] = "Recommendations"
    st.session_state["detail_id"] = None
    mark_viewed(int(movie_id))


def mark_viewed(movie_id: int) -> None:
    recent: list[int] = st.session_state.get("recent", [])
    recent = [m for m in recent if m != int(movie_id)]
    recent.insert(0, int(movie_id))
    st.session_state["recent"] = recent[:_RECENT_LIMIT]
    database.log_interaction(int(movie_id), "view")


def toggle_save(movie_id: int, title: str) -> bool:
    """Add or remove a movie from the watchlist. Returns the new saved state."""
    if database.is_saved(movie_id):
        database.remove(movie_id)
        return False
    database.add(movie_id, title)
    return True


def recent_ids() -> list[int]:
    return list(st.session_state.get("recent", []))
