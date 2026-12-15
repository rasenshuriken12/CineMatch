"""Optional TMDB enrichment: posters, release year, rating, runtime, language.

Rules this module follows
-------------------------
* **Optional.** With no `TMDB_API_KEY` every function returns an empty result and
  the app runs on the local catalogue alone.
* **Never blocking.** Network errors, timeouts, rate limits and malformed
  payloads all degrade to "no data" — a movie never fails to render because a
  poster is missing.
* **Cached.** Successful lookups are written to SQLite, so a movie is fetched
  once ever, not once per rerun.
* **Bounded.** A single call fetches at most `limit` uncached movies, so a page
  cannot trigger hundreds of requests.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import requests

from config import (
    ENRICHMENT_ENABLED,
    TMDB_API_KEY,
    TMDB_BASE,
    TMDB_IMAGE_BASE,
    TMDB_TIMEOUT,
)
from database import database

_FIELDS = {
    "poster_path": None,
    "release_date": None,
    "vote_average": None,
    "vote_count": None,
    "runtime": None,
    "original_language": None,
    "genres": None,
    "overview": None,
    "cast": None,
    "director": None,
}


def enabled() -> bool:
    return ENRICHMENT_ENABLED


def status() -> dict[str, Any]:
    cached = database.cached_meta()
    return {
        "enabled": enabled(),
        "cached_movies": len(cached),
        "has_key": bool(TMDB_API_KEY),
    }


def _fetch_one(movie_id: int) -> dict | None:
    """Fetch and normalise one movie. Returns None on any failure."""
    if not enabled():
        return None
    try:
        detail = requests.get(
            f"{TMDB_BASE}/movie/{int(movie_id)}",
            params={"api_key": TMDB_API_KEY, "language": "en-US"},
            timeout=TMDB_TIMEOUT,
        )
        if detail.status_code != 200:
            return None
        payload = detail.json()

        credits: dict = {}
        try:
            cr = requests.get(
                f"{TMDB_BASE}/movie/{int(movie_id)}/credits",
                params={"api_key": TMDB_API_KEY},
                timeout=TMDB_TIMEOUT,
            )
            if cr.status_code == 200:
                credits = cr.json()
        except requests.RequestException:
            credits = {}

        record = dict(_FIELDS)
        record.update(
            poster_path=payload.get("poster_path"),
            release_date=payload.get("release_date") or None,
            vote_average=payload.get("vote_average"),
            vote_count=payload.get("vote_count"),
            runtime=payload.get("runtime"),
            original_language=payload.get("original_language"),
            genres=[g["name"] for g in payload.get("genres", [])] or None,
            overview=payload.get("overview") or None,
            cast=[c["name"] for c in credits.get("cast", [])[:6]] or None,
            director=next(
                (c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"),
                None,
            ),
        )
        return record
    except (requests.RequestException, ValueError, KeyError):
        return None


def get_details(movie_ids: list[int], limit: int = 24) -> dict[int, dict]:
    """Return enrichment for as many of `movie_ids` as are cached or fetchable."""
    if not enabled():
        return {}

    cached_raw = database.cached_meta()
    out: dict[int, dict] = {}
    missing: list[int] = []

    for mid in movie_ids:
        mid = int(mid)
        if mid in cached_raw:
            try:
                out[mid] = json.loads(cached_raw[mid])
            except json.JSONDecodeError:
                missing.append(mid)
        else:
            missing.append(mid)

    for mid in missing[:limit]:
        record = _fetch_one(mid)
        if record is None:
            continue
        database.cache_meta(mid, json.dumps(record))
        out[mid] = record

    return out


def poster_url(poster_path: str | None) -> str | None:
    if not poster_path:
        return None
    return f"{TMDB_IMAGE_BASE}{poster_path}"


def apply_to_frame(df: pd.DataFrame, limit: int = 24) -> pd.DataFrame:
    """Return a copy of `df` with enrichment columns filled where available."""
    if not enabled() or df.empty:
        return df

    details = get_details([int(m) for m in df["movie_id"].tolist()], limit=limit)
    if not details:
        return df

    out = df.copy()
    for idx, row in out.iterrows():
        rec = details.get(int(row["movie_id"]))
        if not rec:
            continue
        year = (rec.get("release_date") or "")[:4]
        out.at[idx, "year"] = int(year) if year.isdigit() else None
        out.at[idx, "rating"] = rec.get("vote_average")
        out.at[idx, "vote_count"] = rec.get("vote_count")
        out.at[idx, "runtime"] = rec.get("runtime")
        out.at[idx, "language"] = rec.get("original_language")
        out.at[idx, "poster_path"] = rec.get("poster_path")
        if rec.get("cast") is not None:
            out.at[idx, "cast"] = rec["cast"]
        if rec.get("director") is not None:
            out.at[idx, "director"] = rec["director"]
        if rec.get("overview") and len(str(rec["overview"])) > 40:
            out.at[idx, "overview"] = rec["overview"]
        if rec.get("genres"):
            out.at[idx, "genres"] = rec["genres"]
            out.at[idx, "genres_str"] = ", ".join(rec["genres"])
    return out
