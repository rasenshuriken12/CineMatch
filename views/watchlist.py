"""My Watchlist: persistent, deduplicated, organised into collections."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components import charts, movie_card, theme, ui
from config import COLLECTIONS
from database import database


def render(engine) -> None:
    st.markdown(
        ui.page_head(
            "My Watchlist",
            "Everything you saved",
            "Stored in a local SQLite database, so it survives a refresh or a restart. "
            "A movie can only ever be saved once.",
        ),
        unsafe_allow_html=True,
    )

    items = database.list_items()
    if not items:
        st.markdown(
            ui.empty_state(
                "Your watchlist is empty",
                "Use Save on any movie card, or the Save button in a movie's detail view.",
            ),
            unsafe_allow_html=True,
        )
        _try_seed_suggestions(engine)
        theme.footer_note()
        return

    counts = database.counts()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(ui.kpi("Saved", str(counts["total"])), unsafe_allow_html=True)
    with k2:
        st.markdown(ui.kpi("Favourites", str(counts["favorite"])), unsafe_allow_html=True)
    with k3:
        st.markdown(ui.kpi("Watched", str(counts["watched"])), unsafe_allow_html=True)
    with k4:
        st.markdown(
            ui.kpi("Collections", str(len(counts["by_collection"])), "in use"), unsafe_allow_html=True
        )

    browse, manage = st.tabs(["Browse", "Manage"])

    with browse:
        f1, f2, f3 = st.columns([1.2, 1.6, 1.2])
        with f1:
            collection = st.radio(
                "Collection",
                ["All"] + COLLECTIONS,
                key="wl_collection",
                label_visibility="collapsed",
            )
        with f2:
            query = st.text_input(
                "Search saved titles", placeholder="Filter by title…", key="wl_search",
                label_visibility="collapsed",
            )
        with f3:
            saved_df = _saved_frame(engine, items)
            genre_opts = sorted({g for gs in saved_df["genres"] for g in gs}) if not saved_df.empty else []
            genre = st.selectbox("Genre", ["Any"] + genre_opts, key="wl_genre", label_visibility="collapsed")

        view = saved_df
        if collection != "All":
            view = view.loc[view["collection"] == collection]
        if query.strip():
            view = view.loc[view["title"].str.lower().str.contains(query.strip().lower(), na=False)]
        if genre != "Any":
            view = view.loc[view["genres"].map(lambda gs: genre in gs)]

        if view.empty:
            st.markdown(
                ui.empty_state("Nothing here", "No saved movie matches these filters."),
                unsafe_allow_html=True,
            )
        else:
            rows = [engine.row(int(mid)) for mid in view["movie_id"] if engine.has_movie(int(mid))]
            movie_card.render_grid(
                rows, key=f"wl_{collection}_{len(rows)}", columns=4,
                actions=("details", "remove", "similar"),
            )
            st.caption(f"{len(rows)} of {counts['total']} saved movies shown.")

        if counts["by_collection"]:
            st.plotly_chart(
                charts.collection_donut(counts["by_collection"]), width="stretch", theme=None
            )

    with manage:
        st.markdown(
            "Change a collection, flag favourites or mark something watched. "
            "Edits are saved as soon as you make them."
        )
        table = _saved_frame(engine, items)
        per_page = 8
        pages = max(1, -(-len(table) // per_page))
        page = st.number_input(
            f"Page (1–{pages})" if pages > 1 else "Page",
            min_value=1,
            max_value=pages,
            value=1,
            step=1,
            key="wl_manage_page",
            disabled=pages == 1,
        )
        chunk = table.iloc[(page - 1) * per_page : page * per_page]
        changed = False

        for _, row in chunk.iterrows():
            mid = int(row["movie_id"])
            c1, c2, c3, c4, c5 = st.columns([3.2, 1.6, 0.8, 0.8, 0.9])
            with c1:
                st.markdown(
                    f'<div style="padding-top:0.35rem;font-size:0.84rem;font-weight:550">'
                    f'{ui.esc(row["title"])}</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                collection = st.selectbox(
                    "Collection",
                    COLLECTIONS,
                    index=COLLECTIONS.index(row["collection"])
                    if row["collection"] in COLLECTIONS
                    else 0,
                    key=f"wl_coll_{mid}",
                    label_visibility="collapsed",
                )
                if collection != row["collection"]:
                    database.set_collection(mid, collection)
                    changed = True
            with c3:
                fav = st.checkbox("Fav", value=bool(row["favorite"]), key=f"wl_fav_{mid}")
                if fav != bool(row["favorite"]):
                    database.set_flag(mid, "favorite", fav)
                    changed = True
            with c4:
                seen = st.checkbox("Seen", value=bool(row["watched"]), key=f"wl_seen_{mid}")
                if seen != bool(row["watched"]):
                    database.set_flag(mid, "watched", seen)
                    changed = True
            with c5:
                if st.button("Remove", key=f"wl_del_{mid}", width="stretch"):
                    database.remove(mid)
                    st.rerun()

        if changed:
            st.rerun()

    theme.footer_note()


def _saved_frame(engine, items) -> pd.DataFrame:
    """Join saved rows to catalogue metadata (genres, overview, year…)."""
    records = []
    for item in items:
        mid = int(item["movie_id"])
        if engine.has_movie(mid):
            row = engine.row(mid)
            records.append(
                {
                    "movie_id": mid,
                    "title": row["title"],
                    "collection": item["collection"],
                    "favorite": bool(item["favorite"]),
                    "watched": bool(item["watched"]),
                    "genres": list(row["genres"]),
                    "overview": row["overview"],
                    "year": row["year"],
                    "rating": row["rating"],
                    "poster_path": row["poster_path"],
                    "added_at": item["added_at"],
                }
            )
        else:
            records.append(
                {
                    "movie_id": mid,
                    "title": item["title"],
                    "collection": item["collection"],
                    "favorite": bool(item["favorite"]),
                    "watched": bool(item["watched"]),
                    "genres": [],
                    "overview": "",
                    "year": None,
                    "rating": None,
                    "poster_path": None,
                    "added_at": item["added_at"],
                }
            )
    return pd.DataFrame(records)


def _try_seed_suggestions(engine) -> None:
    """An empty watchlist should still offer a way forward."""
    st.markdown(ui.section_head("A few to start with", "top genre coverage"), unsafe_allow_html=True)
    from services import recommendation_service

    pick = recommendation_service.surprise_me(engine, nonce=7)
    if pick is not None:
        movie_card.render_grid([pick], key="wl_empty_seed", columns=4)
