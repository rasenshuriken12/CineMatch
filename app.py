"""CineMatch — entry point."""

from __future__ import annotations
import streamlit as st
import streamlit.components.v1 as components

from components import app_state, movie_details, sidebar, theme
from services import poster_service
from config import APP_NAME, TAGLINE

st.set_page_config(
    page_title=f"{APP_NAME} · {TAGLINE}",
    page_icon="🎞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Stylesheet first, so no page paints unstyled.
theme.inject()
app_state.init()


@st.cache_resource
def _bootstrap():
    """Load the catalogue + engine once per process."""
    from models.model_loader import load_engine
    from services.movie_service import load_catalogue
    load_catalogue()
    return load_engine()


def _render_page(page: str, engine) -> None:
    """Lazy-import only the page being shown."""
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

    # ── FIX 1: Hide Streamlit's broken native toggle completely ──
    # ── FIX 2: Make space at the top so our custom button doesn't overlap content ──
    st.markdown(
        """
        <style>
          header[data-testid="stHeader"] { display: none !important; }
          [data-testid="collapsedControl"], 
          [data-testid="stSidebarCollapsedControl"] { display: none !important; }
          
          /* Push the main content down slightly so the custom button floats in empty space */
          .block-container { padding-top: 4rem !important; }
          
          /* Style our custom button */
          #custom-sidebar-btn {
              position: fixed;
              top: 15px;
              left: 15px;
              z-index: 999999;
              background: #7C6BFF; /* Blue theme accent */
              color: white;
              border: none;
              border-radius: 8px;
              width: 40px;
              height: 40px;
              font-size: 20px;
              cursor: pointer;
              display: flex;
              align-items: center;
              justify-content: center;
              box-shadow: 0 4px 12px rgba(0,0,0,0.4);
              transition: background 0.2s;
          }
          #custom-sidebar-btn:hover {
              background: #6250E8;
          }
        </style>
        """, 
        unsafe_allow_html=True
    )

    # ── FIX 3: Inject the custom floating button and its logic ──
    components.html(
        """
        <script>
            // Create the button element
            const btn = window.parent.document.createElement('button');
            btn.id = 'custom-sidebar-btn';
            btn.innerHTML = '&#9776;'; // ☰ Hamburger icon
            
            // When clicked, find Streamlit's native toggle and click it
            btn.onclick = function() {
                const nativeBtn = window.parent.document.querySelector('[data-testid="collapsedControl"] button, [data-testid="stSidebarCollapseButton"] button');
                if (nativeBtn) {
                    nativeBtn.click();
                }
            };
            
            // Add it to the page
            window.parent.document.body.appendChild(btn);
        </script>
        """,
        height=0,
        width=0,
    )

    page = sidebar.render(engine)

    if app_state.detail_navigated_away():
        app_state.close_details()

    if app_state.has_detail():
        movie_details.render_page(engine)
    else:
        _render_page(page, engine)


main()
