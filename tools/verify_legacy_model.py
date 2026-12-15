"""Compare your precomputed model artifacts against a refit from movies_clean.csv.

Usage (from the project root):

    python tools/verify_legacy_model.py
    python tools/verify_legacy_model.py --samples 20

It answers three questions:

1. Do `models/movies.pkl` and `models/similarity.pkl` load, and do their shapes agree?
2. Does a refit from the CSV reproduce your stored similarity scores?
   (max |difference| over sampled movies — anything under ~1e-6 means the same model)
3. Do the pickle's movie ids match the CSV's TMDB ids?
   (if not, switching between the two would invalidate saved watchlist rows)

Exit code 0 means "safe to use either"; 1 means "keep your pickles, do not switch
without migrating the watchlist".
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import LEGACY_MOVIES_PKL, LEGACY_SIMILARITY_PKL, MOVIES_CSV  # noqa: E402


def load_pickles():
    if not (LEGACY_MOVIES_PKL.is_file() and LEGACY_SIMILARITY_PKL.is_file()):
        print(f"  not found: {LEGACY_MOVIES_PKL.name} / {LEGACY_SIMILARITY_PKL.name}")
        return None, None
    with LEGACY_MOVIES_PKL.open("rb") as fh:
        movies = pickle.load(fh)
    with LEGACY_SIMILARITY_PKL.open("rb") as fh:
        similarity = pickle.load(fh)
    if isinstance(movies, dict):
        movies = pd.DataFrame(movies)
    similarity = np.asarray(similarity)
    print(f"  movies.pkl     : {type(movies).__name__}, {len(movies):,} rows, "
          f"columns = {list(movies.columns)}")
    print(f"  similarity.pkl : {similarity.shape}, dtype {similarity.dtype}")
    return movies, similarity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=8, help="movies to compare")
    args = parser.parse_args()

    print("1) Loading your artifacts")
    movies, similarity = load_pickles()
    if movies is None:
        print("   Nothing to compare — the app will refit from the CSV.")
        return 0

    if similarity.shape != (len(movies), len(movies)):
        print(f"   MISMATCH: matrix {similarity.shape} does not match {len(movies)} rows.")
        return 1

    if not MOVIES_CSV.is_file():
        print(f"   {MOVIES_CSV} missing, cannot refit.")
        return 1

    print("\n2) Refitting from the CSV (CountVectorizer 5,000 → cosine)")
    from models.recommendation_engine import build_engine
    from services.movie_service import _build_frame

    csv_df = _build_frame(pd.read_csv(MOVIES_CSV))
    engine = build_engine(csv_df, "bow")
    print(f"   refit: {len(engine):,} movies, {engine.matrix.shape[1]:,} features")

    print("\n3) Comparing similarity rows")
    has_ids = "movie_id" in movies.columns
    if not has_ids:
        print("   movies.pkl has no movie_id column — matching by title instead.")
        titles = movies["title"].astype(str).str.strip().str.lower()
        keys = list(dict.fromkeys(titles.tolist()))[: args.samples]
        pairs = [(t, titles[titles == t].index[0]) for t in keys]
    else:
        ids = [int(v) for v in movies["movie_id"].tolist()[: args.samples]]
        pairs = [(engine.title_of(i) or str(i), engine.by_id.get(i)) for i in ids]
        pairs = [(t, p) for t, p in pairs if p is not None]
        if not pairs:
            print("   No overlap between pickle ids and CSV ids — see step 4.")
            return 1

    worst = 0.0
    for title, row_index in pairs:
        if row_index is None:
            continue
        refit = engine.scores(int(engine.df.iloc[row_index]["movie_id"]))
        stored = np.asarray(similarity[row_index]).ravel()
        if stored.shape != refit.shape:
            print(f"   shape mismatch for {title}: {stored.shape} vs {refit.shape}")
            return 1
        delta = float(np.abs(refit - stored).max())
        worst = max(worst, delta)
        print(f"   {title[:38]:38s} max|Δ| = {delta:.3e}")

    print(f"\n   worst difference over {len(pairs)} movies: {worst:.3e}")
    if worst < 1e-6:
        print("   → The refit reproduces your stored model. Either path is safe.")
    else:
        print("   → The refit does NOT reproduce your stored model.")
        print("     Your pickles were likely built from different tag text")
        print("     (e.g. after stemming). Keep your .pkl files as the source of truth.")

    print("\n4) Id compatibility")
    if has_ids:
        csv_ids = set(int(v) for v in csv_df["movie_id"])
        pkl_ids = set(int(v) for v in movies["movie_id"])
        print(f"   pickle ids: {len(pkl_ids):,} · csv ids: {len(csv_ids):,} · "
              f"shared: {len(pkl_ids & csv_ids):,}")
        if pkl_ids == csv_ids:
            print("   → Identical id space. Switching paths will not break saved watchlists.")
        else:
            print("   → Different id space. Switching would orphan saved watchlist rows.")
    else:
        print("   movies.pkl has no movie_id; the app synthesises 0..N-1 ids.")
        print("   → Switching to the CSV would orphan saved watchlist rows.")

    return 0 if worst < 1e-6 and has_ids else 1


if __name__ == "__main__":
    raise SystemExit(main())
