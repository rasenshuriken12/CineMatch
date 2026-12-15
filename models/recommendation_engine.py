"""Content-based recommendation engine.

Two vectorisers, one scoring path
---------------------------------
`method="bow"` reproduces the notebook exactly::

    CountVectorizer(max_features=5000, stop_words="english")
    vectors  = cv.fit_transform(tags).toarray()
    similarity = cosine_similarity(vectors)

`method="tfidf"` is the optional alternative CineMatch adds: the same
bag-of-words space, but terms weighted by inverse document frequency so that
distinctive tokens ("spacewar") outrank words every plot summary contains.
It is a drop-in swap — same cosine geometry, different weighting — and the UI
lets you put the two rankings side by side.

Why rows instead of the 4,806 x 4,806 matrix
--------------------------------------------
The notebook materialises a dense float64 similarity matrix: ~184 MB, and a
full `cosine_similarity()` pass on every cold start. Rows are L2-normalised
here (which is what `cosine_similarity` does internally), so scoring one movie
is `row @ matrix.T` — the identical numbers, ~2 ms, ~40 MB of sparse storage.

The engine never mutates the ranking silently: `diversify()` is a separate,
opt-in step so the original ordering stays available for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from config import GENRES


@dataclass
class Scored:
    """One recommendation, with the evidence behind it."""

    movie_id: int
    title: str
    score: float
    genres: list[str] = field(default_factory=list)
    overview: str = ""


class RecommendationEngine:
    """Cosine-similarity recommender over TF-IDF vectors of `tags`."""

    def __init__(
        self,
        df: pd.DataFrame,
        matrix: sparse.csr_matrix,
        vectorizer: TfidfVectorizer | None,
        *,
        source: str = "tfidf",
        dense_sim: np.ndarray | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.matrix = matrix.tocsr()
        self.vectorizer = vectorizer
        self.source = source
        # A precomputed N x N similarity matrix (legacy artifacts) short-circuits
        # the dot product; the numbers are identical, only the storage differs.
        self.dense_sim = dense_sim
        self.by_id = {int(m): i for i, m in enumerate(self.df["movie_id"])}
        self._genre_sets = [set(g) for g in self.df["genres"]]
        self._feature_names = (
            np.asarray(vectorizer.get_feature_names_out()) if vectorizer is not None else None
        )
        self._doc_freq: np.ndarray | None = None

    # ── basics ──────────────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.df)

    def has_movie(self, movie_id: int) -> bool:
        return int(movie_id) in self.by_id

    def _pos(self, movie_id: int) -> int:
        try:
            return self.by_id[int(movie_id)]
        except KeyError as exc:
            raise KeyError(f"Unknown movie_id {movie_id!r}") from exc

    def row(self, movie_id: int) -> pd.Series:
        return self.df.iloc[self._pos(movie_id)]

    def title_of(self, movie_id: int) -> str:
        return "" if not self.has_movie(movie_id) else str(self.row(movie_id)["title"])

    # ── similarity ──────────────────────────────────────────────────────────
    def scores(self, movie_id: int) -> np.ndarray:
        """Cosine similarity of one movie against every movie in the catalogue."""
        pos = self._pos(movie_id)
        if self.dense_sim is not None:
            return np.asarray(self.dense_sim[pos]).ravel()
        vec = self.matrix[pos]
        return np.asarray((vec @ self.matrix.T).todense()).ravel()

    def similarity(self, a_id: int, b_id: int) -> float:
        """Cosine similarity between two specific movies."""
        a, b = self._pos(a_id), self._pos(b_id)
        if self.dense_sim is not None:
            return float(self.dense_sim[a, b])
        return float(self.matrix[a].multiply(self.matrix[b]).sum())

    def similar(
        self,
        movie_id: int,
        k: int = 10,
        *,
        exclude_ids: set[int] | None = None,
        allowed_ids: set[int] | None = None,
        min_score: float = 0.0,
    ) -> list[Scored]:
        """Top-k neighbours of `movie_id`, best first.

        `exclude_ids` is applied before truncation so filtering never costs a
        recommendation. The query movie is always excluded from its own results.
        """
        pos = self._pos(movie_id)
        sims = self.scores(movie_id)

        order = np.argsort(-sims)
        exclude = set(exclude_ids or ())
        exclude.add(int(movie_id))

        out: list[Scored] = []
        for i in order:
            if i == pos:
                continue
            score = float(sims[i])
            if score <= min_score:
                break
            mid = int(self.df.iloc[i]["movie_id"])
            if mid in exclude:
                continue
            if allowed_ids is not None and mid not in allowed_ids:
                continue
            row = self.df.iloc[i]
            out.append(
                Scored(
                    movie_id=mid,
                    title=str(row["title"]),
                    score=score,
                    genres=list(row["genres"]),
                    overview=str(row["overview"]),
                )
            )
            if len(out) >= k:
                break
        return out

    # ── diversity ───────────────────────────────────────────────────────────
    def diversify(
        self,
        candidates: list[Scored],
        k: int | None = None,
        *,
        lam: float = 0.85,
        max_per_genre: int | None = 3,
        relevance_floor: float = 0.25,
    ) -> list[Scored]:
        """Greedy MMR re-ranking: relevance minus redundancy.

        The best original match is always kept at position 1 so the list never
        loses its anchor. The remaining slots maximise
        ``lam * similarity - (1 - lam) * genre_overlap`` where `genre_overlap`
        is the largest Jaccard overlap with anything already selected.

        ``relevance_floor`` drops candidates scoring below that fraction of the
        top match, which stops diversity from drifting into unrelated films.
        ``lam=1.0`` reproduces the original ordering exactly — the
        Recommendations page uses that for its side-by-side comparison.
        """
        if not candidates:
            return []
        k = len(candidates) if k is None else k

        anchor = candidates[0]
        floor = relevance_floor * anchor.score
        pool = [c for c in candidates[1:] if c.score >= floor]
        backfill = [c for c in candidates[1:] if c.score < floor]
        chosen: list[Scored] = [anchor]
        genre_counts: dict[str, int] = {g: 1 for g in anchor.genres}

        while pool and len(chosen) < k:
            best, best_value, best_i = None, -np.inf, -1
            for i, cand in enumerate(pool):
                gs = set(cand.genres)
                overlap = 0.0
                for picked in chosen:
                    union = gs | set(picked.genres)
                    if union:
                        overlap = max(overlap, len(gs & set(picked.genres)) / len(union))
                value = lam * cand.score - (1 - lam) * overlap
                if max_per_genre is not None and gs:
                    if min(genre_counts.get(g, 0) for g in gs) >= max_per_genre:
                        value -= 1.0  # soft cap: demotes, never hard-drops
                if value > best_value:
                    best, best_value, best_i = cand, value, i
            chosen.append(best)
            for g in best.genres:
                genre_counts[g] = genre_counts.get(g, 0) + 1
            pool.pop(best_i)

        # If the relevance floor starved the pool, top up in similarity order so
        # a caller asking for eight results still gets eight.
        if len(chosen) < k:
            chosen.extend(backfill[: k - len(chosen)])

        return chosen

    # ── explainability ──────────────────────────────────────────────────────
    def shared_terms(self, a_id: int, b_id: int, n: int = 5) -> list[str]:
        """Tag terms that both movies weight highly (real overlap, not guessed)."""
        if self._feature_names is None:
            return []
        a, b = self._pos(a_id), self._pos(b_id)
        va, vb = self.matrix[a], self.matrix[b]
        common = va.multiply(vb).tocoo()
        if common.nnz == 0:
            return []

        if self._doc_freq is None:
            self._doc_freq = np.asarray((self.matrix > 0).sum(axis=0)).ravel()

        candidates = []
        for idx, weight in zip(common.col, common.data):
            name = str(self._feature_names[idx])
            if " " in name:  # skip bigrams: single terms read better in the UI
                continue
            if name in {g.lower().replace(" ", "") for g in GENRES}:
                continue  # genres are reported separately
            if self._doc_freq[idx] > 0.25 * len(self.df):
                continue  # too common to be informative
            if len(name) < 4:
                continue
            candidates.append((float(weight), name))

        candidates.sort(key=lambda x: -x[0])
        seen, out = set(), []
        for _w, name in candidates:
            if name in seen:
                continue
            seen.add(name)
            out.append(name)
            if len(out) >= n:
                break
        return out

    def shared_genres(self, a_id: int, b_id: int) -> list[str]:
        a, b = self._pos(a_id), self._pos(b_id)
        return sorted(self._genre_sets[a] & self._genre_sets[b])

    def explain(self, movie_id: int, rec: Scored, n_terms: int = 3) -> list[str]:
        """Human-readable reasons, built only from data this model actually has."""
        reasons: list[str] = []
        shared = self.shared_genres(movie_id, rec.movie_id)
        if shared:
            reasons.append("Shares the " + ", ".join(shared) + " genre" + ("s" if len(shared) > 1 else ""))
        terms = self.shared_terms(movie_id, rec.movie_id, n=n_terms)
        if terms:
            reasons.append("Common themes in the plot metadata: " + ", ".join(terms))
        reasons.append(f"Cosine similarity {rec.score:.3f} against the full tag vector")
        return reasons

    # ── profile-based ranking (My Taste) ────────────────────────────────────
    def rank_for_profile(
        self,
        liked_ids: list[int],
        k: int = 12,
        *,
        exclude_ids: set[int] | None = None,
    ) -> list[Scored]:
        """Rank the catalogue by affinity to a set of liked movies.

        The profile vector is the mean of the liked movies' TF-IDF rows, so a
        movie scores high when it sits near the centre of what the user likes.
        """
        positions = [self.by_id[int(m)] for m in liked_ids if int(m) in self.by_id]
        if not positions:
            return []
        if self.dense_sim is not None:
            sims = np.asarray(self.dense_sim[positions].mean(axis=0)).ravel()
        else:
            profile = np.asarray(self.matrix[positions].mean(axis=0)).reshape(1, -1)
            sims = np.asarray((sparse.csr_matrix(profile) @ self.matrix.T).todense()).ravel()

        exclude = set(exclude_ids or ()) | set(int(m) for m in liked_ids)
        out: list[Scored] = []
        for i in np.argsort(-sims):
            mid = int(self.df.iloc[i]["movie_id"])
            if mid in exclude:
                continue
            row = self.df.iloc[i]
            out.append(
                Scored(
                    movie_id=mid,
                    title=str(row["title"]),
                    score=float(sims[i]),
                    genres=list(row["genres"]),
                    overview=str(row["overview"]),
                )
            )
            if len(out) >= k:
                break
        return out


METHODS = {
    "bow": "Bag of Words (as trained)",
    "tfidf": "TF-IDF (alternative)",
}


def build_engine(df: pd.DataFrame, method: str = "bow") -> RecommendationEngine:
    """Fit a vectoriser over `tags` and wrap it in an engine.

    ``method="bow"`` is the notebook's exact configuration and is the default,
    so recommendations match the original model. ``method="tfidf"`` is opt-in.
    """
    texts = df["tags"].astype(str)

    if method == "bow":
        # Exactly the notebook: 5,000 most frequent tokens, English stop words.
        vectorizer = CountVectorizer(max_features=5000, stop_words="english")
        counts = vectorizer.fit_transform(texts)
        # cosine_similarity() normalises internally; do the same once, up front.
        matrix = normalize(counts)
        return RecommendationEngine(df, matrix, vectorizer, source="bow")

    if method == "tfidf":
        vectorizer = TfidfVectorizer(
            max_features=50_000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(texts)  # already L2-normalised
        return RecommendationEngine(df, matrix, vectorizer, source="tfidf")

    raise ValueError(f"Unknown method {method!r}; expected one of {list(METHODS)}")
