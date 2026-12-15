"""Central configuration: paths, palette, and dataset-derived constants.

Everything here is derived from the data actually shipped in `data/`.
No external service is required for the app to run.
"""

from __future__ import annotations

import os
from pathlib import Path

# Optional: load a local .env so TMDB_API_KEY can live outside the code.
try:  # pragma: no cover - convenience only
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
CSS_PATH = ASSETS_DIR / "css" / "style.css"
MOVIES_CSV = DATA_DIR / "movies_clean.csv"

# Optional legacy artifacts produced by the original pipeline.
LEGACY_MODELS_DIR = ROOT / "models"
LEGACY_MOVIES_PKL = LEGACY_MODELS_DIR / "movies.pkl"
LEGACY_SIMILARITY_PKL = LEGACY_MODELS_DIR / "similarity.pkl"
LEGACY_VECTORIZER_PKL = LEGACY_MODELS_DIR / "vectorizer.pkl"

# SQLite lives next to the code; override with an env var for tests.
DB_PATH = Path(os.environ.get("CINEMATCH_DB", ROOT / "database" / "cinematch.db"))

# ── Optional TMDB enrichment ─────────────────────────────────────────────────
# The app is fully functional without this key. When present it unlocks
# posters, release year, rating, runtime and language.
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "").strip()
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_TIMEOUT = 6
ENRICHMENT_ENABLED = bool(TMDB_API_KEY)

# ── Design system ────────────────────────────────────────────────────────────
PALETTE = {
    "bg": "#101014",
    "surface": "#19191F",
    "card": "#222229",
    "text": "#F5F5F5",
    "muted": "#A5A5B0",
    "accent": "#E5A83B",
    "accent2": "#8B5CF6",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "border": "rgba(255,255,255,0.08)",
}

APP_NAME = "CineMatch"
TAGLINE = "Discover movies beyond your usual watchlist."

# ── Canonical TMDB genres ────────────────────────────────────────────────────
# The `tags` column stores multi-word values with spaces removed
# ("sciencefiction"), so each genre is matched in both forms.
GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
]

# ── Watchlist collections ────────────────────────────────────────────────────
COLLECTIONS = ["Want to Watch", "Favorites", "Watched", "Rewatch Later"]

# ── Engine defaults ──────────────────────────────────────────────────────────
DEFAULT_TOP_N = 8
MAX_TOP_N = 20
