"""Real movie posters, fetched at runtime and cached locally.

Source order
------------
1. **TMDB** — used when `TMDB_API_KEY` is set (official artwork, best quality).
2. **Wikipedia** — keyless fallback. The REST summary endpoint returns the film's
   theatrical poster for the article, which is what every other app shows.
3. **Generated cover** — the typographic poster in `components/ui.py`, used when
   both sources miss or the machine is offline.

Why download instead of hotlinking
----------------------------------
Wikimedia's API terms discourage hotlinking `upload.wikimedia.org` from third
party apps. Images are fetched once, downscaled with Pillow, and stored as bytes
in SQLite; the UI then embeds them as a `data:` URI. That means no hotlinking,
no repeated requests, and the app keeps working offline once a poster is cached.

Everything here degrades quietly: a network error, a 404 or a non-image response
returns `None` and the caller falls back to the generated cover.
"""

from __future__ import annotations

import base64
import io
import re
import urllib.error
import urllib.parse
import urllib.request
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass

from PIL import Image

from config import TMDB_API_KEY, TMDB_IMAGE_BASE, TMDB_TIMEOUT
from database import database

_USER_AGENT = "CineMatch/1.0 (personal movie discovery app)"
_WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
_MAX_WIDTH = 400
_JPEG_QUALITY = 78
_FETCH_WORKERS = 4       # Wikimedia tolerates a little concurrency
_RENDER_LIMIT = 24       # new posters considered per render
_MAX_TRANSIENT = 3       # consecutive throttles before giving up for this render

# Wall-clock budget for *network* work in a single page render. Everything that
# cannot be fetched inside the budget is left for the next render, so a page
# never blocks on images. This is the difference between an 11 s page and a
# 200 ms one.
RENDER_BUDGET_S = 0.7
_deadline: float | None = None
_render_new = 0


def begin_render(budget: float | None = None) -> None:
    """Start a render: everything below shares one poster-fetch deadline."""
    global _deadline, _render_new
    _deadline = time.monotonic() + (RENDER_BUDGET_S if budget is None else budget)
    _render_new = 0


def budget_left() -> float:
    if _deadline is None:
        return RENDER_BUDGET_S
    return max(0.0, _deadline - time.monotonic())


@dataclass(frozen=True)
class Poster:
    movie_id: int
    data_uri: str | None
    source: str


# ── Wikipedia ────────────────────────────────────────────────────────────────
def _candidates(title: str, year: int | None) -> list[str]:
    """Article titles to try, most specific first."""
    base = re.sub(r"\s+\(\d{4}\)$", "", str(title)).strip()
    base = base.replace("_", " ")
    out: list[str] = []
    if year:
        out.append(f"{base} ({int(year)} film)")
    out.append(f"{base} (film)")
    if not year:
        out.append(f"{base} (film)")
    out.append(base)
    seen, ordered = set(), []
    for c in out:
        if c and c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


_LAST_TRANSIENT = False


def _wiki_summary(page_title: str) -> dict | None:
    url = _WIKI_SUMMARY + urllib.parse.quote(page_title.replace(" ", "_"), safe="()_,'")
    global _LAST_TRANSIENT
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=12) as resp:
            if resp.status != 200:
                return None
            import json

            _LAST_TRANSIENT = False
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        _LAST_TRANSIENT = exc.code in (403, 429) or exc.code >= 500
        return None
    except Exception:
        _LAST_TRANSIENT = True
        return None


def _image_from_summary(summary: dict) -> str | None:
    thumb = (summary.get("thumbnail") or {}).get("source")
    original = (summary.get("originalimage") or {}).get("source")
    src = thumb or original
    if not src:
        return None
    # Ask the thumbnail service for a card-sized render instead of the 220px default.
    return re.sub(r"/(\d+)px-", f"/{_MAX_WIDTH}px-", src.split("?")[0])


def _looks_like_film(summary: dict, title: str, explicit: bool) -> bool:
    """Reject album/book articles that share a title with the movie."""
    if explicit:
        return True
    description = (summary.get("description") or "").lower()
    extract = (summary.get("extract") or "").lower()[:400]
    if "film" in description or "film" in extract:
        return True
    page = (summary.get("title") or "").lower()
    return page.startswith(str(title).lower()) and "film" in page


_WIKI_SEARCH_REST = "https://en.wikipedia.org/w/rest.php/v1/search/page?limit=4&q="
_WIKI_SEARCH_ACTION = (
    "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
    "&srlimit=4&srsearch="
)


def _search_titles(title: str) -> list[str]:
    """Search fallback, for titles whose plain article is not the film.

    "Avatar" resolves to the Hindu concept, so searching "<title> film" finds
    "Avatar (2009 film)" instead. Two endpoints are tried because they are rate
    limited separately; a failure on either marks the result transient so the
    film is not permanently recorded as having no poster.
    """
    global _LAST_TRANSIENT
    query = urllib.parse.quote(f"{title} film")

    try:
        req = urllib.request.Request(_WIKI_SEARCH_REST + query, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=12) as resp:
            import json

            payload = json.load(resp)
        _LAST_TRANSIENT = False
        pages = payload.get("pages") or []
        titles = [p.get("title") for p in pages if p.get("title")]
        if titles:
            return titles
    except Exception:
        _LAST_TRANSIENT = True

    try:
        req = urllib.request.Request(_WIKI_SEARCH_ACTION + query, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=12) as resp:
            import json

            payload = json.load(resp)
        _LAST_TRANSIENT = False
        hits = payload.get("query", {}).get("search", [])
        return [h["title"] for h in hits if h.get("title")]
    except Exception:
        _LAST_TRANSIENT = True
        return []


def _wiki_poster(title: str, year: int | None) -> str | None:
    candidates = _candidates(title, year)
    # A plain title that resolved to a non-film page is the usual miss, so the
    # search results are tried before giving up.
    for candidate in candidates + _search_titles(title):
        summary = _wiki_summary(candidate)
        if not summary or summary.get("type") == "disambiguation":
            continue
        explicit = "film" in candidate.lower()
        if not _looks_like_film(summary, title, explicit):
            continue
        image = _image_from_summary(summary)
        if image:
            return image
    return None


# ── TMDB ─────────────────────────────────────────────────────────────────────
def _tmdb_poster(movie_id: int) -> str | None:
    if not TMDB_API_KEY:
        return None
    url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}?api_key={TMDB_API_KEY}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=TMDB_TIMEOUT) as resp:
            import json

            payload = json.load(resp)
        path = payload.get("poster_path")
        return f"{TMDB_IMAGE_BASE}{path}" if path else None
    except Exception:
        return None


# ── Download + compress ──────────────────────────────────────────────────────
# Download outcomes. "transient" means "try again later" (throttled, offline,
# 5xx) and must never be cached as a permanent miss — otherwise a poster that
# was rate-limited once would stay blank forever.
OK, TRANSIENT, GONE = "ok", "transient", "gone"


def _download(url: str) -> tuple[str, tuple[bytes, str] | None]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
            mime = resp.headers.get("Content-Type", "image/jpeg").split(";")[0]
        if not raw or not mime.startswith("image"):
            return GONE, None
        return OK, (raw, mime)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429) or exc.code >= 500:
            return TRANSIENT, None
        return GONE, None
    except Exception:
        # timeouts, DNS, proxy refusals — all worth retrying later
        return TRANSIENT, None


def _compress(raw: bytes) -> bytes | None:
    """Downscale to card size and re-encode; keeps a 12-card page under ~250 KB."""
    try:
        image = Image.open(io.BytesIO(raw))
        image = image.convert("RGB")
        image.thumbnail((_MAX_WIDTH, int(_MAX_WIDTH * 1.6)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=_JPEG_QUALITY, optimize=True)
        return buffer.getvalue()
    except Exception:
        return None


def _data_uri(payload: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")


# ── Public API ───────────────────────────────────────────────────────────────
def _resolve(movie_id: int, title: str, year: int | None) -> tuple[str | None, bool]:
    """Resolve one poster. Returns (data_uri, was_transient).

    `was_transient` is what separates "this film has no poster" from "the source
    is throttling us right now" — the second must not be cached as a miss.
    """
    movie_id = int(movie_id)
    cached = database.poster_for(movie_id)
    if cached is not None:
        return (_data_uri(cached) if cached else None), False

    remote = _tmdb_poster(movie_id)
    if not remote:
        remote = _wiki_poster(title, year)
        if not remote and _LAST_TRANSIENT:
            # Throttled or offline: do not record a permanent miss.
            return None, True

    if not remote:
        database.cache_poster(movie_id, b"", "miss")
        return None, False

    status, fetched = _download(remote)
    if status == TRANSIENT:
        return None, True
    payload = _compress(fetched[0]) if fetched else None
    if not payload:
        database.cache_poster(movie_id, b"", "miss")
        return None, False

    source = "tmdb" if TMDB_API_KEY and "tmdb" in remote else "wikipedia"
    database.cache_poster(movie_id, payload, source)
    return _data_uri(payload), False


def get_poster(movie_id: int, title: str, year: int | None = None) -> str | None:
    """Return a `data:` URI for one movie's poster, or None.

    Cached results (including recorded misses) are served without any network
    call, so a page only pays for posters it has never shown before. A throttled
    or offline lookup returns None *without* caching, so it is retried later.
    """
    return _resolve(movie_id, title, year)[0]


def ensure_posters(rows, *, limit: int = _RENDER_LIMIT) -> dict[int, str]:
    """Resolve posters for a batch of movies, in parallel.

    `rows` is any iterable of records exposing `movie_id`, `title` (and optionally
    `year`). Only the first `limit` uncached movies are fetched, so one render
    can never trigger an unbounded number of requests.
    """
    wanted: list[tuple[int, str, int | None]] = []
    seen: set[int] = set()
    for row in rows:
        get = row.get if isinstance(row, dict) else (lambda k, d=None, r=row: r.get(k, d))
        movie_id = int(get("movie_id"))
        if movie_id in seen:
            continue
        seen.add(movie_id)
        year = get("year")
        try:
            year = int(year) if year is not None and year == year else None
        except (TypeError, ValueError):
            year = None
        wanted.append((movie_id, str(get("title") or ""), year))

    cached = database.posters_for([m for m, _t, _y in wanted])
    out = {mid: _data_uri(blob) for mid, blob in cached.items() if blob}

    todo = [(m, t, y) for m, t, y in wanted if m not in cached][:limit]
    if not todo:
        return out

    # Never spend more than the remaining render budget on the network.
    global _render_new
    if budget_left() <= 0.05 or _render_new >= _RENDER_LIMIT:
        return out

    def work(item):
        movie_id, title, year = item
        return movie_id, *_resolve(movie_id, title, year)

    # Gentle concurrency, stop when the budget is gone or the source throttles.
    # A film that simply has no poster is not a throttle signal.
    streak = 0
    pool = ThreadPoolExecutor(max_workers=_FETCH_WORKERS)
    try:
        futures = [pool.submit(work, item) for item in todo]
        for future in as_completed(futures, timeout=max(0.05, budget_left())):
            movie_id, uri, transient = future.result()
            _render_new += 1
            if uri:
                out[movie_id] = uri
                streak = 0
            elif transient:
                streak += 1
                if streak >= _MAX_TRANSIENT:
                    break
            else:
                streak = 0
            if budget_left() <= 0.05:
                break
    except TimeoutError:
        pass  # the rest stays queued for the next render
    finally:
        pool.shutdown(wait=False)
    return out


def pending(rows) -> int:
    """How many of these films still have no cached poster (for the UI hint)."""
    wanted = {int(r["movie_id"] if not isinstance(r, dict) else r["movie_id"]) for r in rows}
    return len(wanted - set(database.posters_for(list(wanted))))


def stats() -> dict[str, int]:
    return database.poster_stats()


def clear_misses() -> int:
    """Forget recorded misses so they are retried (useful after a throttle)."""
    return database.clear_poster_misses()
