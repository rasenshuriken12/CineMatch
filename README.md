# CineMatch

**Discover movies beyond your usual watchlist.**

A movie discovery platform built on top of an existing content-based recommender.
The recommendation model is the one from `movie-recommender-system.ipynb`
(CountVectorizer bag-of-words → cosine similarity); CineMatch keeps that engine
and builds a real product around it: exploration, mood discovery, comparison, a
persistent watchlist, a taste profile, and explanations that come from the data
rather than from a template.

---

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens on `http://localhost:8501`. It needs nothing but
`data/movies_clean.csv` — no API key and no pre-built model files. Posters are
fetched from Wikipedia on first view and cached locally, so the first visit needs
internet and every visit after that does not.

### If it says "No movie catalogue found"

The app searches for the dataset instead of assuming one location, and prints every
path it tried. It looks in:

1. `$CINEMATCH_DATA` — an explicit override, wins over everything
2. `<project>/data/movies_clean.csv` — the shipped layout
3. `<project>/data/processed/movies_clean.csv` — the `raw/` → `processed/` split most notebooks use
4. `<project>/data/clean/`, `<project>/movies_clean.csv`, `<project>/processed/`
5. up to three parent folders, in `data/`, `data/processed/`, `data/raw/` and the folder itself

That covers the usual `<repo>/cinematch/` next to `<repo>/data/` split, and a
self-contained `cinematch/data/processed/` layout. Three ways out:

```bash
# 1. put the file where the app expects it
cp data/movies_clean.csv cinematch/data/

# 2. point at it from wherever it lives
CINEMATCH_DATA=~/projects/Movie/data/movies_clean.csv streamlit run app.py

# 3. rebuild it from the raw TMDB files (same pipeline as the notebook)
python tools/build_dataset.py --raw data/raw
```

`tools/build_dataset.py` reproduces the notebook's preprocessing exactly — merge on
title, drop nulls, top-3 cast, first director, spaces removed — and writes a
`movies_clean.csv` that the loader reads unchanged.

```bash
cp .env.example .env        # optional: add TMDB_API_KEY for posters & ratings
python -m pytest            # 166 tests
```

---

## What was preserved, and what changed

| Original | CineMatch |
| --- | --- |
| Single page, one dropdown, five titles | Eight-page discovery platform |
| `movies.pkl` + `similarity.pkl` loaded from `models/` | Same artifacts honoured if present; otherwise refit from the CSV |
| `CountVectorizer(5000) → cosine_similarity()` | Identical, verified to ~1e-15 (see `test_bow_matches_notebook_cosine_exactly`) |
| 4,806 × 4,806 dense similarity matrix (~184 MB) | L2-normalised rows, one row scored per request (~2 ms) |
| Exact title match, first hit wins | `movie_id` is the key; duplicate titles resolve to distinct films |
| Title + similarity score only | Poster, genres, overview, match score, and *why* |
| No persistence | SQLite watchlist with collections, favourites, watched flags |

**The default ranking is the notebook's own.** An alternative TF-IDF weighting is
available as a toggle on the Recommendations page, with a side-by-side comparison,
but it never replaces the original silently.

---

## Already have `movies.pkl` + `similarity.pkl`?

**Keep them, and keep the `.py` files too — they are not alternatives.**

| File | What it is | Role |
| --- | --- | --- |
| `models/recommendation_engine.py` | Python module | Code: cosine scoring, MMR, explanations |
| `models/model_loader.py` | Python module | Code: decides *which* model to load |
| `models/movies.pkl` | Your trained DataFrame | Data: catalogue + tag text |
| `models/similarity.pkl` | Your trained matrix | Data: the N × N cosine matrix |
| `models/vectorizer.pkl` | Your fitted CountVectorizer | Data: vocabulary (optional) |

`model_loader.load_engine()` looks for the two pickles first. If they exist, they win —
your trained numbers drive the rankings, nothing is refitted. If they don't, the engine
refits from `movies_clean.csv` with the notebook's own recipe.

Either way you get the same UI. Two differences are worth knowing:

| | Your pickles | Refit from CSV |
| --- | --- | --- |
| Ranking | Your exact stored matrix | Same numbers, verified to ~1e-8 |
| "Common themes" explanations | Unavailable (a similarity matrix has no vocabulary) | Available |
| Cold start | Unpickling a dense 184 MB matrix | ~0.8 s, ~40 MB sparse |
| Movie ids | Whatever your pickle holds | Real TMDB ids from the CSV |

Run this before deciding — it compares both paths on your actual files:

```bash
python tools/verify_legacy_model.py
```

It prints the maximum similarity difference over sampled movies and whether the two id
spaces match. Under ~1e-6 means the refit reproduces your model, so either is safe.
If it reports a large difference, your pickles were built from different tag text
(e.g. after stemming) — **keep your pickles** and leave the CSV as the catalogue.

> **Watchlist caveat.** Saved movies are keyed by `movie_id`. If your `movies.pkl` has no
> `movie_id` column, the loader synthesises ids `0..N-1`; switching to the CSV afterwards
> would point saved rows at the wrong films. The verify tool flags this.

---

## The model

```
tmdb_5000_movies.csv + tmdb_5000_credits.csv
    ↓  merge on title, drop nulls, top-3 cast, first director, spaces removed
tags = overview + genres + keywords + cast + crew   (one lowercase string)
    ↓  CountVectorizer(max_features=5000, stop_words='english')
5,000-dimension count vectors
    ↓  L2 normalise  →  cosine similarity
top-K neighbours, self excluded
    ↓
CineMatch UI
```

**Verified, not claimed:**

- `test_bow_matches_notebook_cosine_exactly` compares the engine's scores against a
  literal `cosine_similarity()` call on the same vectors: max absolute difference
  ~1e-15 (float noise).
- Bag-of-words and TF-IDF agree on ~38% of top-10 slots across seed movies — the
  same model family, a genuinely different weighting.
- **No accuracy metric is reported anywhere.** The dataset has no relevance labels,
  so precision@k / recall@k / NDCG cannot be computed. The About page says so
  explicitly rather than quoting a number.

---

## Data: what exists, what is derived, what is absent

`data/movies_clean.csv` has exactly three columns: `movie_id`, `title`, `tags`.

| Field | Status |
| --- | --- |
| Title, id, tag text | **Present** |
| Genres | **Derived** — 19 canonical TMDB genres matched against the contiguous genre run in `tags`. Recovers 4,786 of 4,800 films (99.7%). |
| Overview | **Derived** — the prose before the genre block, trimmed to whole sentences. |
| Plot keywords | **Present** as tokens inside `tags`; power mood matching and "common themes". |
| Year, rating, runtime, language, poster, cast names, director names | **Absent.** Populated only by optional TMDB enrichment; otherwise hidden or labelled, never guessed. |

Genre derivation is careful about one specific trap: a genre word in ordinary prose
("his **war** on crime") is not a genre tag. The matcher requires the genre run to be
single-space-separated, which prose is not. See `test_genre_word_in_prose_is_not_a_tag`.

> The notebook defines a Porter-stemming step at the end, but it runs *after* the CSV
> export and was never re-exported. The shipped tags are therefore unstemmed, and
> CineMatch trains on exactly that text.

---

## Features

| Page | What it does |
| --- | --- |
| **Home** | Deterministic daily featured film, title search, genre shortcuts, "Surprise me", "because you looked at…", profile picks, watchlist shelf, catalogue stats. |
| **Explore Movies** | Partial case-insensitive search, genre filter, sort, pagination (12/page). Year / rating / language filters appear only when enrichment supplies them. |
| **Recommendations** | Pick any film → ranked neighbours with match score and a *why this movie* panel built from shared genres and shared tag terms. Diversity re-ranking (MMR), genre and rating filters, watchlist exclusion, original-vs-diversified comparison, BoW-vs-TF-IDF comparison. |
| **Mood Discovery** | 10 moods mapped through documented genre weights + keyword rules. Every card shows the rule that matched it. |
| **Compare Movies** | Two films side by side: fact sheet, shared / different genres, shared plot terms, similarity score, genre radar. No "better film" verdict — the data cannot support one. |
| **My Watchlist** | SQLite-backed. Collections (Want to Watch / Favorites / Watched / Rewatch Later), favourites, watched flags, in-list search and genre filter, bulk editor. Duplicate prevention is a primary key, not a UI check. |
| **My Taste** | Genre affinity, collection mix, saved-per-day, favourite directors/actors (when enriched), affinity-based picks. Off until 3 distinct films, with the weighting table shown. |
| **About the Model** | The pipeline, measured numbers, the derivation rules, and an honest list of limitations. |

**Discovery Roulette** lives on Home ("Surprise me"): pseudo-random selection from a
filtered pool, nonce-seeded so pressing it again moves to a different film.

---

## Architecture

```
cinematch/
├── app.py                     # entry: page config, CSS, router
├── config.py                  # paths, palette, genres, env
├── .streamlit/config.toml     # native dark theme
├── assets/css/style.css       # design system
├── data/movies_clean.csv
├── models/
│   ├── recommendation_engine.py   # BoW / TF-IDF, cosine, MMR, explanations
│   └── model_loader.py            # CSV refit + legacy .pkl compatibility
├── services/
│   ├── dataset_locator.py         # finds the CSV, explains itself if it cannot
│   ├── poster_service.py          # Wikipedia/TMDB artwork, cached as bytes
│   ├── movie_service.py           # catalogue, genre/overview derivation, filters
│   ├── recommendation_service.py  # ranking orchestration, surprise-me
│   ├── mood_service.py            # rule-based mood matching
│   ├── comparison_service.py      # side-by-side facts and overlap
│   ├── taste_service.py           # weighted taste profile
│   └── enrichment_service.py      # optional TMDB, cached, failure-tolerant
├── components/                    # ui, movie_card, movie_details, sidebar,
│                                  # filters, charts, theme, app_state
├── views/                         # one module per page
├── database/database.py           # SQLite: watchlist, interactions, meta cache
└── tests/                         # 166 tests
```

`views/` is used instead of `pages/` on purpose: Streamlit auto-builds navigation
from `pages/`, which would fight the custom sidebar. One `st.radio` drives the
router, so keyboard navigation and screen readers keep working.

---

## Design decisions worth knowing

**Rows, not a matrix.** `cosine_similarity()` on 4,800 films materialises ~184 MB and
costs seconds per cold start. Normalising rows once and scoring `row @ matrix.T`
returns identical numbers in ~2 ms.

**Diversity is opt-in and anchored.** MMR with λ = 0.85, max 3 titles per genre, and a
relevance floor at 25% of the top score. The best match is always kept first; if the
floor starves the pool, remaining slots are backfilled in similarity order so asking
for eight results returns eight. `lam=1.0` reproduces the original ranking exactly —
that is what the before/after table uses.

**Navigation uses a pending key.** Streamlit forbids writing a widget's session key
after the widget exists, so navigation requests are parked under `_nav_target` and
applied at the top of the next run.

**Enrichment never blocks.** No `TMDB_API_KEY` → generated poster tiles (deterministic
gradient + monogram), no rating filters, and an explanatory caption. With a key:
one request per film, cached in SQLite forever, every failure degrading to "no data".

---

## Testing

```
$ python -m pytest
166 passed
```

| Suite | Covers |
| --- | --- |
| `test_engine.py` | Loading, self-similarity, symmetry, k results, self-exclusion, `exclude_ids`, `allowed_ids`, ordering, MMR invariants, explanations, profile ranking, legacy `.pkl` adapter, BoW↔notebook parity |
| `test_filters.py` | Derivation edge cases, search, genre/combined filters, unavailable-filter fallback, sorting, pagination |
| `test_watchlist.py` | Add/remove, duplicate rejection, collections, flags, persistence, reset, meta cache |
| `test_mood.py` | Keyword reachability, coverage, scoring bounds, threshold behaviour, determinism, empty input |
| `test_comparison.py` | Shared/distinct genres, missing-metadata flags, symmetry, orchestration, surprise-me, taste profile |
| `test_app_smoke.py` | Every page renders via `AppTest`, save/seed/detail/mood flows, graceful failure with no dataset |

Not tested: live TMDB calls (no key, no network in CI) — the disabled path is tested,
the enabled path is written defensively and untested.

---

## Known limitations

- No ratings or users → no collaborative filtering, no popularity metric.
- Similarity inherits dataset bias: sequels dominate (shared cast and keywords), and
  films with short tag strings get weak neighbours.
- Genre derivation is a heuristic; 14 films end up unclassified.
- Cast and director are stored as un-delimited joined tokens in `tags`, so they cannot
  be split back into names without TMDB or a name lexicon.
- Moods are documented rules, not a trained classifier.
- No offline evaluation: no precision@k, recall@k or NDCG exists.

---

## Performance

Measured with `streamlit.testing` before and after:

| Page | Before | After |
| --- | --- | --- |
| Explore | 11.4 s | 0.9 s |
| Recommendations | 11.6 s | 1.1 s |
| Mood Discovery | 10.0 s | 2.2 s |
| Home (revisit) | 0.1 s | 0.1 s |

The cause was synchronous poster downloads: every grid fetched its images before
rendering. Three changes fixed it:

1. **A per-render time budget** (`RENDER_BUDGET_S = 0.7`). Posters already cached
   render instantly; the rest are fetched within the budget and anything left
   over is picked up on a later render. A page can no longer block on the network.
2. **The second vectoriser is gated.** Building TF-IDF for the BoW/TF-IDF
   comparison cost ~2 s on *every* Recommendations render (an `st.expander` still
   executes its body). It is now behind a checkbox.
3. **`cache_resource` instead of `cache_data`** for the catalogue — `cache_data`
   pickles tens of MB on every call just to hand back a copy.

## Metadata from the raw TMDB files

`movies_clean.csv` has three columns, so the app could not show a rating or a
year. `services/local_metadata.py` extracts the useful fields from the raw files
already in the project:

| Field | Coverage |
| --- | --- |
| year, rating, votes, runtime, language | 4,800 / 4,800 |
| director | 4,770 |
| cast (top 5) | 4,800 |
| budget, revenue | 3,763 / 3,376 |
| tagline, keywords, popularity, status | all |

It parses the 39 MB credits file with `json.loads` (~2 s, vs ~15 s for
`ast.literal_eval`) and caches the result to `data/processed/metadata.csv`
(1.2 MB, 0.04 s to load). The cache is rebuilt automatically when the raw files
change, and it works on its own if the raw files are absent — that is how the
shipped package carries ratings without 44 MB of CSV.

Everything downstream was already written to use these columns when present, so
this one merge switches on the year/rating/language filters, sorting by
rating/year/popularity, "Top rated" / "Hidden gems" / "Recently released" rows,
budget-vs-revenue, cast and director in Compare, and favourite directors in My
Taste.

## Posters

Real artwork, three sources in order:

| Source | Needs | Notes |
| --- | --- | --- |
| TMDB | `TMDB_API_KEY` | Official artwork, highest quality |
| **Wikipedia** | nothing | The film article's theatrical poster; also gives year/rating when enrichment is on |
| Generated cover | nothing | Duotone field, geometric motif, film grain, title set large |

Wikipedia images are downloaded once, downscaled to 400 px with Pillow, and stored
as bytes in SQLite; the UI embeds them as `data:` URIs, so nothing is hotlinked
and cached posters work offline.

Wikimedia rate-limits bursts. A throttled lookup is deliberately **not** cached as
a miss, so it is retried on a later render — the About page has a "Retry films
with no poster" button for exactly that case.

## Themes

Light and dark, switchable from the sidebar. Streamlit fixes its own theme at
start-up (`set_page_config` has no theme argument in 1.68), so the switch works by
swapping CSS custom properties: the stylesheet is written entirely against
variables, and `components/theme.py` injects the active palette. Plotly charts
resolve their colours per render because a canvas cannot read CSS variables.

Palette: ink-blue surfaces, violet `#7C6BFF` (dark) / `#5B4BE0` (light) as the
accent, cyan as the secondary. **Genre colour** carries information: every genre
has its own hue used on its chips and dots, so a grid reads as varied and the
colour means something. Posters carry an IMDb-style rating badge.

Icons are Material icons (`st.button(icon=":material/bookmark_add:")`) on every
action, and CSS glyphs on the sidebar entries — `st.radio` has no icon parameter.

Mobile: below 900 px the layout tightens, posters cap their width so they do not
stretch to the viewport, reason lines hide, and the comparison table collapses to
one column.

## Screenshots

`screenshots/` — home and explore in both themes, plus recommendations.
