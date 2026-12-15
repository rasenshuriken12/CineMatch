"""Engine loading, with a compatibility path for the original pickled artifacts.

Priority order
--------------
1. `models/movies.pkl` + `models/similarity.pkl` — the artifacts the notebook
   exported. If they are present they are used as-is, so the trained model keeps
   driving recommendations.
2. `data/movies_clean.csv` — the catalogue file, refitted with the notebook's
   own recipe (CountVectorizer, 5,000 features) when no pickles exist.

Both paths return the same `RecommendationEngine` interface, so no page needs to
know which one is live.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

from config import LEGACY_MODELS_DIR, MOVIES_CSV, ROOT
from services import dataset_locator
from models.recommendation_engine import RecommendationEngine, build_engine
from services.movie_service import _build_frame


class EngineUnavailable(RuntimeError):
    """Raised when neither a catalogue nor a legacy artifact set can be loaded."""


def _load_legacy(models_dir: Path) -> RecommendationEngine | None:
    movies_pkl = models_dir / "movies.pkl"
    sim_pkl = models_dir / "similarity.pkl"
    if not (movies_pkl.is_file() and sim_pkl.is_file()):
        return None

    with movies_pkl.open("rb") as fh:
        movies = pickle.load(fh)
    with sim_pkl.open("rb") as fh:
        similarity = pickle.load(fh)

    if isinstance(movies, dict):
        movies = pd.DataFrame(movies)
    if not isinstance(movies, pd.DataFrame) or "title" not in movies.columns:
        return None

    df = movies.copy()
    if "movie_id" not in df.columns:
        # Synthesise stable ids from the row order so the watchlist still works.
        df.insert(0, "movie_id", np.arange(len(df), dtype=int))
    df["movie_id"] = pd.to_numeric(df["movie_id"], errors="coerce")
    df = df.dropna(subset=["movie_id"]).copy()
    df["movie_id"] = df["movie_id"].astype(int)

    if "tags" not in df.columns:
        df["tags"] = df["title"].astype(str)
    df["title"] = df["title"].astype(str).str.strip()
    df["tags"] = df["tags"].fillna("").astype(str)
    df["title_lower"] = df["title"].str.lower()

    if "genres" not in df.columns:
        from services.movie_service import derive_genres

        df["genres"] = df["tags"].map(derive_genres)
    if "overview" not in df.columns:
        from services.movie_service import derive_overview

        df["overview"] = df["tags"].map(derive_overview)
    df["genres_str"] = df["genres"].map(lambda g: ", ".join(g) if g else "Unclassified")
    df["primary_genre"] = df["genres"].map(lambda g: g[0] if g else "Unclassified")
    for missing in ("year", "rating", "vote_count", "runtime", "language", "poster_path"):
        if missing not in df.columns:
            df[missing] = None
    df = df.reset_index(drop=True)

    # A legacy similarity matrix is a dense N x N array. It is handed to the
    # engine directly; the engine short-circuits its dot product when it is set,
    # so the original ranking is reproduced exactly.
    sim = np.asarray(similarity, dtype=np.float32)
    if sim.shape != (len(df), len(df)):
        return None
    empty = sparse.csr_matrix((len(df), 1), dtype=np.float32)
    return RecommendationEngine(df, empty, None, source="legacy-similarity", dense_sim=sim)


@st.cache_resource
def load_engine(
    method: str = "bow",
    *,
    models_dir: str | None = None,
    csv_path: str | None = None,
) -> RecommendationEngine:
    """Load a recommendation engine once per process, per method.

    `method="bow"` is the notebook's own configuration and the default. The
    precomputed pickles, when present, win over any refit because they *are*
    the trained model.
    """
    legacy_dir = Path(models_dir) if models_dir else LEGACY_MODELS_DIR
    if method == "bow":
        engine = _load_legacy(legacy_dir)
        if engine is not None:
            return engine

    if csv_path:
        csv = Path(csv_path)
        if not csv.is_file():
            raise EngineUnavailable(f"No catalogue found at {csv}.")
    else:
        csv = MOVIES_CSV if MOVIES_CSV.is_file() else dataset_locator.find_dataset(ROOT)
        if csv is None:
            raise EngineUnavailable(dataset_locator.missing_dataset_message(ROOT))

    df = _build_frame(pd.read_csv(csv))
    return build_engine(df, method=method)


def engine_for(method: str) -> RecommendationEngine:
    """Convenience wrapper so views can ask for an engine by name."""
    return load_engine(method)


def engine_status(engine: RecommendationEngine) -> dict[str, object]:
    """Small facts the About-the-Model page reports, all measured from the engine."""
    matrix = engine.matrix
    movies = len(engine)

    if engine.dense_sim is not None:
        # A precomputed similarity matrix carries no vocabulary, so feature
        # counts would be meaningless — report the matrix shape instead.
        return {
            "source": engine.source,
            "method": engine.source,
            "movies": movies,
            "legacy": True,
            "features": None,
            "matrix_shape": f"{engine.dense_sim.shape[0]:,} × {engine.dense_sim.shape[1]:,}",
            "nonzero_features": int((engine.dense_sim > 0).sum()),
            "sparsity": float(1 - (engine.dense_sim > 0).sum() / engine.dense_sim.size),
            "vectorizer": "precomputed similarity matrix",
        }

    return {
        "source": engine.source,
        "method": engine.source,
        "movies": movies,
        "legacy": False,
        "features": int(matrix.shape[1]),
        "matrix_shape": f"{matrix.shape[0]:,} × {matrix.shape[1]:,}",
        "nonzero_features": int(matrix.nnz),
        "sparsity": float(1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
        "vectorizer": type(engine.vectorizer).__name__ if engine.vectorizer else "precomputed",
    }
