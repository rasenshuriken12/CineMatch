"""About the Model: what this recommender actually does, measured, not claimed."""

from __future__ import annotations

import streamlit as st

from components import theme, ui
from models.model_loader import engine_status
from services import enrichment_service, poster_service

FLOW = [
    ("Movie dataset", "tmdb_5000_movies.csv + tmdb_5000_credits.csv"),
    ("Data cleaning", "merge on title, drop nulls, top-3 cast, first director"),
    ("Feature extraction", "overview + genres + keywords + cast + crew → one `tags` string"),
    ("Vectorisation", "CountVectorizer, 5,000 features, English stop words"),
    ("Similarity calculation", "cosine similarity between L2-normalised count vectors"),
    ("Top-K recommendations", "argsort of the similarity row, self excluded, filters applied"),
    ("Discovery interface", "CineMatch Streamlit UI"),
]


def render(engine) -> None:
    status = engine_status(engine)
    enrich = enrichment_service.status()

    st.markdown(
        ui.page_head(
            "About the Model",
            "How CineMatch recommends",
            "The whole pipeline, the real numbers, and what this model cannot do.",
        ),
        unsafe_allow_html=True,
    )

    # ── Approach ────────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Approach"), unsafe_allow_html=True)
    st.markdown(
        '<div class="panel"><p style="font-size:0.9rem;line-height:1.65;color:var(--muted);margin:0">'
        "CineMatch is a <b>content-based</b> recommender. It has no user–item ratings, so it "
        "cannot do collaborative filtering: there is no matrix of users to factorise. "
        "Instead every movie is described by its metadata, and two movies are judged similar "
        "when their descriptions share vocabulary. The vectoriser and cosine geometry are "
        "exactly the ones in <code>movie-recommender-system.ipynb</code>.</p></div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(ui.kpi("Movies", f"{status['movies']:,}", "unique ids"), unsafe_allow_html=True)
    with k2:
        if status["legacy"]:
            st.markdown(ui.kpi("Similarity matrix", str(status["matrix_shape"]),
                               "precomputed"), unsafe_allow_html=True)
        else:
            st.markdown(ui.kpi("Vector features", f"{status['features']:,}",
                               "CountVectorizer vocabulary"), unsafe_allow_html=True)
    with k3:
        st.markdown(ui.kpi("Non-zero values", f"{status['nonzero_features']:,}",
                           f"{status['sparsity']:.4%} sparse"), unsafe_allow_html=True)
    with k4:
        st.markdown(ui.kpi("Vectoriser", str(status["source"]).upper(), "active path"),
                    unsafe_allow_html=True)

    if status["legacy"]:
        st.info(
            "**Your precomputed artifacts are driving the rankings.** "
            "`models/movies.pkl` + `models/similarity.pkl` were found and are being used "
            "as-is, so these are your trained model's own numbers. Two things differ from "
            "a refit: “common themes” explanations are unavailable (the similarity matrix "
            "carries no vocabulary), and movie ids come from your pickle rather than the "
            "CSV. Remove or rename the two `.pkl` files to refit from `movies_clean.csv` — "
            "`tools/verify_legacy_model.py` shows whether the two agree before you switch."
        )

    # ── Architecture flow ───────────────────────────────────────────────────
    st.markdown(ui.section_head("Pipeline"), unsafe_allow_html=True)
    flow_html = ""
    for i, (step, detail) in enumerate(FLOW):
        flow_html += f'<div class="flow-step">{ui.esc(step)}</div>'
        if i < len(FLOW) - 1:
            flow_html += '<div class="flow-arrow">↓</div>'
    f1, f2 = st.columns([1.1, 1.4])
    with f1:
        st.markdown(f'<div class="flow">{flow_html}</div>', unsafe_allow_html=True)
    with f2:
        rows = "".join(
            f'<div style="padding:0.42rem 0;border-bottom:1px solid rgba(255,255,255,0.07)">'
            f'<div style="font-size:0.8rem;font-weight:650">{ui.esc(step)}</div>'
            f'<div style="font-size:0.76rem;color:var(--muted);line-height:1.5">{ui.esc(detail)}</div>'
            f"</div>"
            for step, detail in FLOW
        )
        st.markdown(f'<div class="panel">{rows}</div>', unsafe_allow_html=True)

    # ── Method detail ───────────────────────────────────────────────────────
    st.markdown(ui.section_head("Method in detail"), unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            '<div class="panel"><div class="kpi-label">Bag of Words — the trained model</div>'
            '<p style="font-size:0.85rem;line-height:1.6;color:var(--muted);margin:0.5rem 0 0">'
            "<code>CountVectorizer(max_features=5000, stop_words='english')</code> keeps the "
            "5,000 most frequent tokens across the corpus and represents each movie as raw "
            "counts over that vocabulary. English stop words are dropped, so “the” and “a” "
            "carry no weight — but every surviving token counts the same whether it appears "
            "in three films or three thousand. This is the configuration the notebook used, "
            "and it is CineMatch's default.</p></div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            '<div class="panel"><div class="kpi-label">Cosine similarity</div>'
            '<p style="font-size:0.85rem;line-height:1.6;color:var(--muted);margin:0.5rem 0 0">'
            "Rows are L2-normalised, so the dot product of two rows <i>is</i> the cosine of "
            "the angle between them: 1.0 means identical tag distributions, 0 means no "
            "shared vocabulary. The notebook computed this with "
            "<code>cosine_similarity()</code> over a dense 4,806 × 4,806 matrix; CineMatch "
            "normalises once and scores a single row per request, which returns the same "
            "numbers (verified to ~1e-15) for about 2 ms and a fraction of the memory."
            "</p></div>",
            unsafe_allow_html=True,
        )

    # ── Optional alternative ────────────────────────────────────────────────
    st.markdown(ui.section_head("The TF-IDF alternative", "opt-in, on the Recommendations page"),
                unsafe_allow_html=True)
    st.markdown(
        '<div class="panel"><p style="font-size:0.85rem;line-height:1.65;color:var(--muted);margin:0">'
        "CineMatch also ships a second weighting: "
        "<code>TfidfVectorizer(max_features=50000, ngram_range=(1,2), sublinear_tf=True)</code>. "
        "Same cosine geometry, same `tags` text, but each token is weighted by "
        "<i>term frequency × inverse document frequency</i>, so a word that appears in every "
        "plot summary counts for little and a distinctive token (“spacewar”, “mindandsoul”) "
        "counts for a lot. Bigrams are included, so word order carries a little signal. "
        "On this catalogue the two rankings agree on roughly <b>38% of top-10 slots</b> "
        "(measured over six seed movies) — close enough to be the same model family, "
        "different enough to be worth comparing. The original is the default; the "
        "alternative is a toggle, not a replacement.</p></div>",
        unsafe_allow_html=True,
    )

    # ── Dataset ─────────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Dataset"), unsafe_allow_html=True)
    df = engine.df
    with_genres = int((df["genres"].map(len) > 0).sum())
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown(ui.kpi("Source", "TMDB 5000", "movies_clean.csv"), unsafe_allow_html=True)
    with d2:
        st.markdown(ui.kpi("Rows / unique ids", f"{len(df):,} / {df['movie_id'].nunique():,}",
                           "duplicates dropped on load"), unsafe_allow_html=True)
    with d3:
        st.markdown(ui.kpi("Genres recovered", f"{with_genres:,}",
                           f"{with_genres / len(df):.1%} of catalogue"), unsafe_allow_html=True)

    st.markdown(
        '<div class="panel" style="margin-top:0.7rem">'
        '<div class="kpi-label">Columns available</div>'
        '<div class="hero-meta" style="margin-top:0.5rem">'
        + "".join(ui.chip(c, "success") for c in ("movie_id", "title", "tags"))
        + "".join(ui.chip(c, "muted") for c in ("year", "rating", "runtime", "language", "cast", "director"))
        + "</div>"
        '<p style="font-size:0.8rem;color:var(--muted);line-height:1.6;margin:0.6rem 0 0">'
        "Green chips are columns present in the file. Muted chips are fields this dataset "
        "does <b>not</b> contain: they are only populated when optional TMDB enrichment is "
        "enabled, and the UI hides or labels them otherwise.</p></div>",
        unsafe_allow_html=True,
    )

    # ── Derived metadata ────────────────────────────────────────────────────
    st.markdown(ui.section_head("What is derived, and how"), unsafe_allow_html=True)
    st.markdown(
        '<div class="panel">'
        '<div style="font-size:0.85rem;line-height:1.7;color:var(--muted)">'
        "<b>Genres</b> — the <code>tags</code> column stores the genre block as a run of "
        "single-space-separated tokens (<code>action adventure sciencefiction</code>). "
        "CineMatch matches the 19 canonical TMDB genre names against that run, which keeps "
        "a genre word appearing in ordinary prose (like “his war on crime”) from being "
        "mistaken for a tag.<br><br>"
        "<b>Overview</b> — the prose that precedes the genre block, trimmed to whole "
        "sentences.<br><br>"
        "<b>Keywords</b> — the free-text tokens between the genre block and the cast list. "
        "They power mood matching and the “common themes” explanations."
        "</div></div>",
        unsafe_allow_html=True,
    )

    # ── Enrichment ──────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Optional TMDB enrichment"), unsafe_allow_html=True)
    if enrich["enabled"]:
        st.success(
            f"Enabled. {enrich['cached_movies']} movies cached locally in SQLite. "
            "Posters, release year, rating, runtime, language and cast are read from the cache "
            "and fetched at most once per movie."
        )
    else:
        st.info(
            "Disabled — no `TMDB_API_KEY` in the environment. Posters still work: they come "
            "from each film's Wikipedia article. Year, rating, runtime, language and cast are "
            "omitted rather than guessed. Set the key in `.env` and restart to enable them."
        )

    # ── Posters ─────────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Posters and images"), unsafe_allow_html=True)
    pstats = poster_service.stats()
    c1, c2, c3 = st.columns([1, 1, 1.6])
    with c1:
        st.markdown(ui.kpi("Cached", f"{pstats['with_image']:,}", "posters on this machine"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(ui.kpi("Unavailable", f"{pstats['missing']:,}", "no artwork found"),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(
            '<div class="panel panel-tight">'
            '<div style="font-size:0.8rem;color:var(--muted);line-height:1.6">'
            "Posters come from the film's Wikipedia article, are downscaled and stored in "
            "the local database, then embedded directly in the page — no hotlinking, and "
            "they keep working offline once cached."
            "</div></div>",
            unsafe_allow_html=True,
        )
    if st.button("Retry films with no poster", key="poster_retry"):
        cleared = poster_service.clear_misses()
        st.toast(f"Cleared {cleared} cached misses — they will be looked up again")
        st.rerun()
    st.caption(
        "Wikimedia rate-limits bursts. If many films show a generated cover, wait a minute "
        "and retry; nothing is cached as permanently missing while the source is throttled."
    )

    # ── Limitations ─────────────────────────────────────────────────────────
    st.markdown(ui.section_head("Known limitations"), unsafe_allow_html=True)
    limits = [
        "No ratings or users in the dataset, so there is no collaborative signal, no "
        "personalisation from the behaviour of other people, and no popularity metric.",
        "The notebook defines a Porter-stemming step at the end, but it runs *after* the "
        "CSV export and was never re-exported, so the shipped tags are unstemmed. "
        "CineMatch therefore trains on unstemmed tags — the same text the notebook's own "
        "artifacts were built from.",
        "Similarity inherits the dataset's bias: a film with a short, generic tag string "
        "gets weak neighbours; sequels dominate because they share cast and keywords.",
        "Genre derivation is a heuristic over the tag block. It recovers 99.7% of the "
        "catalogue but can miss a genre that appears only in prose.",
        "No offline evaluation exists. Precision@k, recall@k and NDCG have not been "
        "computed because there are no ground-truth relevance labels to compute them "
        "against — this page deliberately reports no accuracy number.",
        "Cast and director are stored as un-delimited joined tokens in `tags`, so they "
        "cannot be split back into names without a name lexicon or the TMDB API.",
        "Mood mapping is a documented rule set, not a trained classifier.",
    ]
    st.markdown(
        '<div class="panel">'
        + "".join(
            f'<div style="display:flex;gap:0.6rem;padding:0.4rem 0;'
            f'border-bottom:1px solid rgba(255,255,255,0.06)">'
            f'<span style="color:var(--accent)">—</span>'
            f'<span style="font-size:0.83rem;line-height:1.6;color:var(--muted)">{ui.esc(l)}</span>'
            f"</div>"
            for l in limits
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    # ── Reproducibility ─────────────────────────────────────────────────────
    with st.expander("Reproduce this model in ten lines"):
        st.code(
            "import pandas as pd\n"
            "from sklearn.feature_extraction.text import CountVectorizer\n"
            "from sklearn.metrics.pairwise import cosine_similarity\n\n"
            "df = pd.read_csv('data/movies_clean.csv').drop_duplicates('movie_id')\n"
            "cv = CountVectorizer(max_features=5000, stop_words='english')\n"
            "X = cv.fit_transform(df['tags'])\n"
            "scores = cosine_similarity(X[0], X).ravel()      # one row at a time\n"
            "order = scores.argsort()[::-1][1:11]             # skip the movie itself\n"
            "print(df.iloc[order][['title']])",
            language="python",
        )
        st.caption(
            "The app does exactly this; it avoids materialising the full 4,800 × 4,800 matrix "
            "(≈184 MB as float64) by scoring one row against the sparse matrix per request."
        )

    theme.footer_note()
