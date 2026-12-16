"""CineMatch — entry point."""

from __future__ import annotations
import streamlit as st

from components import app_state, movie_details, sidebar, theme
from services import poster_service
from config import APP_NAME, TAGLINE

st.set_page_config(
    page_title=f"{APP_NAME} · {TAGLINE}",
    page_icon="🎞",
    layout="wide",
    initial_sidebar_state="expanded",
)

theme.inject()
app_state.init()


@st.cache_resource
def _bootstrap():
    from models.model_loader import load_engine
    from services.movie_service import load_catalogue
    load_catalogue()
    return load_engine()


def _render_page(page: str, engine) -> None:
    if page == "Home":
        from views import home as view
    elif page == "Explore Movies":
        from views import explore as view
    elif page == "Recommendations":
        from views import recommendations as view
    elif page == "Mood Discovery":
        from views import mood_discovery as view
    elif page == "Compare Movies":
        from views import compare as view
    elif page == "My Watchlist":
        from views import watchlist as view
    elif page == "My Taste":
        from views import my_taste as view
    else:
        from views import model_info as view
    view.render(engine)


def main() -> None:
    try:
        engine = _bootstrap()
    except Exception as exc:  # noqa: BLE001
        from models.model_loader import EngineUnavailable
        if isinstance(exc, EngineUnavailable):
            st.error(f"**CineMatch could not start.**\n\n{exc}")
        else:
            st.error(f"**CineMatch could not start.**\n\n```\n{exc}\n```")
        st.caption("The app stays up so you can read the paths above; fix one and press R.")
        st.stop()

    app_state.apply_pending_nav()
    poster_service.begin_render()

    # Keep the header transparent but alive — the native >> toggle lives inside it.
    st.markdown(
        """
        <style>
          header[data-testid="stHeader"] {
              background: transparent !important;
              height: auto !important;
              min-height: 3rem !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    page = sidebar.render(engine)

    if app_state.detail_navigated_away():
        app_state.close_details()

    if app_state.has_detail():
        movie_details.render_page(engine)
    else:
        _render_page(page, engine)


main()
