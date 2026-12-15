"""SQLite persistence for the watchlist and interaction log.

Session state is used only for transient UI concerns. Anything the user should
still see after a browser refresh lives here.

Design notes
------------
* ``watchlist.movie_id`` is the primary key, so a movie can never be stored
  twice — duplicate prevention is enforced by the schema, not by UI code.
* One connection per operation. SQLite handles this fine for a single-user
  local app and avoids cross-thread connection sharing under Streamlit reruns.
* No personal data is collected: only movie ids, a collection label, two
  boolean flags and timestamps.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import config
from config import COLLECTIONS

_SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    movie_id    INTEGER PRIMARY KEY,
    title       TEXT    NOT NULL,
    collection  TEXT    NOT NULL DEFAULT 'Want to Watch',
    favorite    INTEGER NOT NULL DEFAULT 0,
    watched     INTEGER NOT NULL DEFAULT 0,
    added_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS interactions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_id    INTEGER NOT NULL,
    action      TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_interactions_movie ON interactions(movie_id);

CREATE TABLE IF NOT EXISTS poster_cache (
    movie_id    INTEGER PRIMARY KEY,
    image       BLOB    NOT NULL,
    source      TEXT    NOT NULL,
    fetched_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS movie_meta (
    movie_id    INTEGER PRIMARY KEY,
    payload     TEXT    NOT NULL,
    fetched_at  TEXT    NOT NULL
);
"""


def db_path():
    """Read the path at call time so tests can point it at a temp file."""
    return config.DB_PATH


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open the database, ensuring the schema exists."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ── Watchlist ────────────────────────────────────────────────────────────────
def add(movie_id: int, title: str, collection: str = "Want to Watch") -> bool:
    """Insert a movie. Returns False when it was already saved (no duplicate)."""
    collection = collection if collection in COLLECTIONS else COLLECTIONS[0]
    with connect() as conn:
        cur = conn.execute(
            """INSERT OR IGNORE INTO watchlist (movie_id, title, collection, added_at)
               VALUES (?, ?, ?, ?)""",
            (int(movie_id), str(title), collection, _now()),
        )
        inserted = cur.rowcount > 0
    if inserted:
        log_interaction(movie_id, "watchlist_add")
    return inserted


def remove(movie_id: int) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM watchlist WHERE movie_id = ?", (int(movie_id),))
        removed = cur.rowcount > 0
    if removed:
        log_interaction(movie_id, "watchlist_remove")
    return removed


def set_collection(movie_id: int, collection: str) -> None:
    if collection not in COLLECTIONS:
        raise ValueError(f"Unknown collection {collection!r}")
    with connect() as conn:
        conn.execute(
            "UPDATE watchlist SET collection = ? WHERE movie_id = ?",
            (collection, int(movie_id)),
        )


def set_flag(movie_id: int, flag: str, value: bool) -> None:
    if flag not in ("favorite", "watched"):
        raise ValueError(f"Unknown flag {flag!r}")
    with connect() as conn:
        conn.execute(
            f"UPDATE watchlist SET {flag} = ? WHERE movie_id = ?",
            (1 if value else 0, int(movie_id)),
        )
    if value:
        log_interaction(movie_id, f"{flag}_on")


def is_saved(movie_id: int) -> bool:
    with connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM watchlist WHERE movie_id = ?", (int(movie_id),)
        ).fetchone()
    return row is not None


def get(movie_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM watchlist WHERE movie_id = ?", (int(movie_id),)
        ).fetchone()
    return dict(row) if row else None


def list_items(collection: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM watchlist"
    params: tuple[Any, ...] = ()
    if collection and collection != "All":
        query += " WHERE collection = ?"
        params = (collection,)
    query += " ORDER BY added_at DESC"
    with connect() as conn:
        return [dict(r) for r in conn.execute(query, params).fetchall()]


def saved_ids() -> set[int]:
    with connect() as conn:
        return {int(r[0]) for r in conn.execute("SELECT movie_id FROM watchlist")}


def counts() -> dict[str, int]:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM watchlist").fetchone()[0]
        fav = conn.execute("SELECT COUNT(*) FROM watchlist WHERE favorite = 1").fetchone()[0]
        watched = conn.execute("SELECT COUNT(*) FROM watchlist WHERE watched = 1").fetchone()[0]
        per = {
            r["collection"]: r["n"]
            for r in conn.execute(
                "SELECT collection, COUNT(*) AS n FROM watchlist GROUP BY collection"
            ).fetchall()
        }
    return {"total": int(total), "favorite": int(fav), "watched": int(watched), "by_collection": per}


# ── Interactions (taste signals) ─────────────────────────────────────────────
def log_interaction(movie_id: int, action: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO interactions (movie_id, action, created_at) VALUES (?, ?, ?)",
            (int(movie_id), str(action), _now()),
        )


def interactions(limit: int = 2000) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM interactions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def interaction_counts() -> dict[str, int]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT action, COUNT(*) AS n FROM interactions GROUP BY action"
        ).fetchall()
    return {r["action"]: int(r["n"]) for r in rows}


def reset() -> None:
    """Wipe the personal profile (watchlist + interaction history)."""
    with connect() as conn:
        conn.execute("DELETE FROM watchlist")
        conn.execute("DELETE FROM interactions")


# ── Poster cache ─────────────────────────────────────────────────────────────
def poster_for(movie_id: int) -> bytes | None:
    """Cached poster bytes, or None when the movie has never been looked up.

    An empty blob means "looked up and not found" — it is returned as b"" so the
    caller can skip the network without retrying on every render.
    """
    with connect() as conn:
        row = conn.execute(
            "SELECT image FROM poster_cache WHERE movie_id = ?", (int(movie_id),)
        ).fetchone()
    return None if row is None else bytes(row["image"])


def posters_for(movie_ids: list[int]) -> dict[int, bytes]:
    if not movie_ids:
        return {}
    placeholders = ",".join("?" * len(movie_ids))
    with connect() as conn:
        rows = conn.execute(
            f"SELECT movie_id, image FROM poster_cache WHERE movie_id IN ({placeholders})",
            [int(m) for m in movie_ids],
        ).fetchall()
    return {int(r["movie_id"]): bytes(r["image"]) for r in rows}


def cache_poster(movie_id: int, image: bytes, source: str) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO poster_cache (movie_id, image, source, fetched_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(movie_id) DO UPDATE SET image = excluded.image,
                                                   source = excluded.source,
                                                   fetched_at = excluded.fetched_at""",
            (int(movie_id), image, source, _now()),
        )


def poster_stats() -> dict[str, int]:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM poster_cache").fetchone()[0]
        have = conn.execute(
            "SELECT COUNT(*) FROM poster_cache WHERE LENGTH(image) > 0"
        ).fetchone()[0]
    return {"cached": int(total), "with_image": int(have), "missing": int(total) - int(have)}


# ── Enrichment cache ─────────────────────────────────────────────────────────
def cache_meta(movie_id: int, payload: str) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO movie_meta (movie_id, payload, fetched_at) VALUES (?, ?, ?)
               ON CONFLICT(movie_id) DO UPDATE SET payload = excluded.payload,
                                                   fetched_at = excluded.fetched_at""",
            (int(movie_id), payload, _now()),
        )


def cached_meta() -> dict[int, str]:
    with connect() as conn:
        rows = conn.execute("SELECT movie_id, payload FROM movie_meta").fetchall()
    return {int(r["movie_id"]): r["payload"] for r in rows}


def reset_cache() -> None:
    with connect() as conn:
        conn.execute("DELETE FROM movie_meta")


def clear_poster_misses() -> int:
    with connect() as conn:
        cur = conn.execute("DELETE FROM poster_cache WHERE LENGTH(image) = 0")
        return cur.rowcount


def reset_posters() -> None:
    with connect() as conn:
        conn.execute("DELETE FROM poster_cache")
