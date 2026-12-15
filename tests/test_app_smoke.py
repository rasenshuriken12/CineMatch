"""End-to-end smoke tests: every page renders, key flows work.

Uses Streamlit's own AppTest harness, which executes app.py the way the server
does and surfaces any uncaught exception.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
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


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(APP), default_timeout=240)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(app, page):
    app.radio(key="nav").set_value(page).run()
    assert not app.exception, [str(e.value) for e in app.exception]
    assert len(app.markdown) > 0


def test_home_shows_hero_and_actions(app):
    app.radio(key="nav").set_value("Home").run()
    keys = {b.key for b in app.button}
    assert {"hero_sim", "hero_det", "hero_rand"} <= keys


def test_surprise_me_sets_a_movie(app):
    app.radio(key="nav").set_value("Home").run()
    app.button(key="hero_rand").click().run()
    assert app.session_state.get("roulette_id") is not None
    assert not app.exception


def test_seed_navigates_to_recommendations(app):
    app.radio(key="nav").set_value("Home").run()
    app.button(key="hero_sim").click().run()
    assert app.session_state.get("nav") == "Recommendations"
    assert app.session_state.get("seed_id") is not None
    assert not app.exception


def _reset_to_home(app):
    """The AppTest fixture is module-scoped, so each test starts from a clean page."""
    app.session_state["detail_id"] = None
    app.session_state["detail_from"] = None
    app.radio(key="nav").set_value("Home").run()


def test_detail_opens_as_its_own_screen(app):
    """The detail view replaces the page; it must not render inside it."""
    _reset_to_home(app)
    home_sections = ["Find something specific", "Browse by genre", "Catalogue at a glance"]
    before = " ".join(str(m.value) for m in app.markdown)
    assert all(section in before for section in home_sections)

    app.button(key="hero_det").click().run()
    assert app.session_state.get("detail_id") is not None
    after = " ".join(str(m.value) for m in app.markdown)
    assert "Movie details" in after
    assert not any(section in after for section in home_sections), (
        "the page content must be replaced, not kept underneath the detail view"
    )
    assert any("Back to" in button.label for button in app.button)


def test_detail_back_restores_the_previous_page(app):
    _reset_to_home(app)
    app.button(key="hero_det").click().run()
    app.button(key="detail_back").click().run()
    assert app.session_state.get("detail_id") is None
    assert "Find something specific" in " ".join(str(m.value) for m in app.markdown)


def test_detail_remembers_which_page_it_came_from(app):
    """Opened from Explore, Back must say Explore — not Home."""
    _reset_to_home(app)
    app.radio(key="nav").set_value("Explore Movies").run()
    detail_button = next(b for b in app.button if b.key and b.key.startswith("det_"))
    detail_button.click().run()
    assert app.session_state.get("detail_from") == "Explore Movies"
    labels = [button.label for button in app.button]
    assert any("Back to Explore Movies" in label for label in labels)


def test_sidebar_navigation_leaves_the_detail_screen(app):
    _reset_to_home(app)
    app.button(key="hero_det").click().run()
    assert app.session_state.get("detail_id") is not None
    app.radio(key="nav").set_value("My Watchlist").run()
    assert app.session_state.get("detail_id") is None
    assert not app.exception


def test_detail_screen_offers_related_films(app):
    _reset_to_home(app)
    app.button(key="hero_det").click().run()
    assert "More like this" in " ".join(str(m.value) for m in app.markdown)


def test_explore_search_filters_results(app):
    app.radio(key="nav").set_value("Explore Movies").run()
    app.text_input(key="explore_search").set_value("batman").run()
    assert not app.exception
    assert any("batman" in str(m.value).lower() for m in app.markdown)


def test_saving_a_movie_persists(app):
    from database import database

    app.radio(key="nav").set_value("Home").run()
    app.button(key="hero_rand").click().run()
    movie_id = app.session_state.get("roulette_id")
    app.button(key=f"save_{movie_id}_home_roulette").click().run()
    assert database.is_saved(int(movie_id))
    assert not app.exception


def test_mood_selection_changes_grid(app):
    app.radio(key="nav").set_value("Mood Discovery").run()
    app.button(key="mood_Romantic").click().run()
    assert app.session_state.get("mood") == "Romantic"
    assert not app.exception


def test_watchlist_page_lists_saved_movies(app):
    from database import database

    database.add(155, "The Dark Knight")
    app.radio(key="nav").set_value("My Watchlist").run()
    assert not app.exception
    assert any("Dark Knight" in str(m.value) for m in app.markdown)


def test_app_survives_missing_dataset(monkeypatch, tmp_path):
    """A missing catalogue must show an error, not crash the process."""
    import streamlit as st

    import config
    import models.model_loader as loader
    import services.dataset_locator as locator
    import services.movie_service as movie_service

    monkeypatch.setattr(config, "MOVIES_CSV", tmp_path / "nope.csv")
    monkeypatch.setattr(loader, "MOVIES_CSV", tmp_path / "nope.csv")
    monkeypatch.setattr(loader, "LEGACY_MODELS_DIR", tmp_path / "no_models")
    # The loader searches for the dataset when the configured path is missing,
    # so a genuinely absent catalogue has to be simulated at the locator too.
    monkeypatch.setattr(locator, "find_dataset", lambda root: None)
    monkeypatch.setattr(locator, "find_raw_tmdb", lambda root: None)

    # Drop every cached engine/catalogue so the loader actually re-runs.
    loader.load_engine.clear()
    movie_service.load_catalogue.clear()
    st.cache_resource.clear()
    st.cache_data.clear()

    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, "must fail gracefully, not raise"
    assert at.error, "an error banner should be shown"
    message = str(at.error[0].value)
    assert "Searched:" in message, "the error must list the paths it tried"
    assert "CINEMATCH_DATA" in message, "and how to override the path"
