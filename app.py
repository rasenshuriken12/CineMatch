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

    # ── Hide native header cleanly, push content down for the floating button ──
    st.markdown(
        """
        <style>
          header[data-testid="stHeader"] { display: none !important; }
          [data-testid="collapsedControl"],
          [data-testid="stSidebarCollapsedControl"] { display: none !important; }
          .block-container { padding-top: 4rem !important; }
          #cm-sidebar-btn {
              position: fixed; top: 15px; left: 15px; z-index: 2147483647;
              background: #7C6BFF; color: #fff; border: none; border-radius: 8px;
              width: 40px; height: 40px; font-size: 20px; cursor: pointer;
              display: flex; align-items: center; justify-content: center;
              box-shadow: 0 4px 12px rgba(0,0,0,0.4); transition: background .2s;
          }
          #cm-sidebar-btn:hover { background: #6250E8; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Persistent floating button: survives Streamlit reruns ──
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;

            function ensureButton() {
                if (doc.getElementById('cm-sidebar-btn')) return;
                const btn = doc.createElement('button');
                btn.id = 'cm-sidebar-btn';
                btn.innerHTML = '&#9776;';
                btn.title = 'Toggle sidebar';
                btn.onclick = function() {
                    // Try every known toggle in Streamlit's DOM
                    const candidates = [
                        '[data-testid="stSidebarCollapsedControl"] button',
                        '[data-testid="collapsedControl"] button',
                        '[data-testid="stSidebarCollapseButton"] button',
                        'button[kind="header"]',
                        '[aria-label="Open sidebar"]',
                        '[aria-label="Close sidebar"]'
                    ];
                    for (const sel of candidates) {
                        const el = doc.querySelector(sel);
                        if (el) { el.click(); return; }
                    }
                    // Last resort: toggle aria-expanded on the sidebar
                    const sb = doc.querySelector('[data-testid="stSidebar"]');
                    if (sb) {
                        const open = sb.getAttribute('aria-expanded') === 'true';
                        sb.setAttribute('aria-expanded', open ? 'false' : 'true');
                        sb.style.transform = open ? 'translateX(-100%)' : 'translateX(0)';
                    }
                };
                doc.body.appendChild(btn);
            }

            // Inject now and keep re-injecting after Streamlit reruns
            ensureButton();
            const obs = new MutationObserver(() => ensureButton());
            obs.observe(doc.body, { childList: true, subtree: true });
        })();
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
