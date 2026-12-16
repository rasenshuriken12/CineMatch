# CineMatch

**Discover movies beyond your usual watchlist.**

A movie discovery platform built on top of an existing content-based recommender.
The recommendation model is the one from `movie-recommender-system.ipynb`
(CountVectorizer bag-of-words → cosine similarity). CineMatch keeps that engine
and builds a product around it: shelves, exploration, mood discovery, comparison,
a persistent watchlist, a taste profile, and explanations that come from the data
rather than from a template.

---

## Contents

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Troubleshooting: "No movie catalogue found"](#troubleshooting-no-movie-catalogue-found)
- [What was preserved, and what changed](#what-was-preserved-and-what-changed)
- [Your existing pickles](#your-existing-pickles)
- [The model](#the-model)
- [Data: present, derived, and absent](#data-present-derived-and-absent)
- [Pages](#pages)
- [Interface](#interface)
- [Architecture](#architecture)
- [Where to change what](#where-to-change-what)
- [Design decisions](#design-decisions)
- [Performance](#performance)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Credits](#credits)

---

## Quick start

```bash
cd cinematch
pip install -r requirements.txt
streamlit run app.py
```

The app opens on `http://localhost:8501`.

It needs nothing but the catalogue file — no API key, no pre-built model. Real
posters are fetched from Wikipedia on first view and cached locally, so the first
visit needs internet and every visit after that does not.

```bash
python -m pytest              # 171 tests
python tools/verify_legacy_model.py   # optional: compare your .pkl files with a refit
```

---

## Requirements

| | |
|---|---|
| Python | 3.10 or newer (developed and tested on 3.12) |
| Packages | `streamlit>=1.39`, `pandas>=2.0`, `numpy>=1.24`, `scikit-learn>=1.3`, `scipy>=1.10`, `plotly>=5.18` |
| Optional | `requests` + `python-dotenv` (TMDB enrichment only) |
| Data | `data/movies_clean.csv` — three columns: `movie_id`, `title`, `tags` |
| Optional data | `data/raw/tmdb_5000_movies.csv` + `tmdb_5000_credits.csv` (unlocks year, rating, runtime, language, cast, director) |

`streamlit>=1.39` is a hard floor: the layout relies on `st.container(key=…)`.

---

## Troubleshooting: "No movie catalogue found"

The app searches for the dataset instead of assuming one location, and the error
banner prints every path it tried. Search order:

1. `$CINEMATCH_DATA` — explicit override, wins over everything
2. `<project>/data/movies_clean.csv` — the shipped layout
3. `<project>/data/processed/movies_clean.csv` — the `raw/` → `processed/` split
4. `<project>/data/clean/`, `<project>/movies_clean.csv`, `<project>/processed/`
5. up to three parent folders, in `data/`, `data/processed/`, `data/raw/`, and the folder itself

The launch directory is deliberately *not* searched: behaviour should not depend
on where you happened to run `streamlit` from.

Three ways out:

```bash
# 1. put the file where the app expects it
cp data/movies_clean.csv cinematch/data/

# 2. point at it from wherever it lives
CINEMATCH_DATA=~/projects/Movie/data/movies_clean.csv streamlit run app.py

# 3. rebuild it from the raw TMDB files (same pipeline as the notebook)
python tools/build_dataset.py --raw data/raw
```

`tools/build_dataset.py` reproduces the notebook's preprocessing exactly — merge
on title, drop nulls, top-3 cast, first director, spaces removed — and writes a
`movies_clean.csv` the loader reads unchanged. Verified against the original: same
4,806 rows, same 4,800 ids, 100% title match, 91.1% of tag strings byte-identical.

---

## What was preserved, and what changed

| Original | CineMatch |
| --- | --- |
| Single page, one dropdown, five titles | Eight-page discovery platform |
| `movies.pkl` + `similarity.pkl` loaded from `models/` | Same artifacts honoured if present; otherwise refit from the CSV |
| `CountVectorizer(5000) → cosine_similarity()` | Identical, verified to ~1e-15 |
| 4,806 × 4,806 dense matrix (~184 MB) | L2-normalised rows, one row scored per request (~2 ms) |
| Exact title match, first hit wins | `movie_id` is the key; duplicate titles resolve to distinct films |
| Title + similarity score only | Poster, genres, year, rating, runtime, match score, and *why* |
| No persistence | SQLite watchlist with collections, favourites, watched flags |

**The default ranking is the notebook's own.** A TF-IDF weighting is available as
an opt-in toggle on Recommendations, with a side-by-side comparison, but it never
replaces the original silently.

---

## Your existing pickles

**Keep them, and keep the `.py` files too — they are not alternatives.**

| File | What it is | Role |
| --- | --- | --- |
| `models/recommendation_engine.py` | Python module | Code: cosine scoring, MMR, explanations |
| `models/model_loader.py` | Python module | Code: decides *which* model to load |
| `models/movies.pkl` | Your trained DataFrame | Data: catalogue + tag text |
| `models/similarity.pkl` | Your trained matrix | Data: the N × N cosine matrix |
| `models/vectorizer.pkl` | Your fitted CountVectorizer | Data: vocabulary (optional) |

`model_loader.load_engine()` looks for the two pickles first. If they exist they
win — your trained numbers drive the rankings and nothing is refitted. If they
don't, the engine refits from `movies_clean.csv` with the notebook's own recipe.

| | Your pickles | Refit from CSV |
| --- | --- | --- |
| Ranking | Your exact stored matrix | Same numbers, verified to ~1e-8 |
| "Common themes" explanations | Unavailable (a similarity matrix has no vocabulary) | Available |
| Cold start | Unpickling a dense ~184 MB matrix | ~0.8 s, ~40 MB sparse |
| Movie ids | Whatever your pickle holds | Real TMDB ids from the CSV |

Run this before deciding — it compares both paths on your actual files:

```bash
python tools/verify_legacy_model.py
```

It prints the maximum similarity difference over sampled movies and whether the two
id spaces match. Under ~1e-6 means the refit reproduces your model, so either path
is safe. A large difference means your pickles were built from different tag text
(e.g. after stemming) — **keep your pickles**.

> **Watchlist caveat.** Saved films are keyed by `movie_id`. If your `movies.pkl`
> has no `movie_id` column the loader synthesises ids `0..N-1`; switching to the
> CSV afterwards would point saved rows at the wrong films. The verify tool flags this.

---

## The model

```
tmdb_5000_movies.csv + tmdb_5000_credits.csv
    ↓  merge on title, drop nulls, top-3 cast, first director, spaces removed
tags = overview + genres + keywords + cast + crew      (one lowercase string)
    ↓  CountVectorizer(max_features=5000, stop_words='english')
5,000-dimension count vectors
    ↓  L2 normalise  →  cosine similarity
top-K neighbours, self excluded
    ↓
CineMatch UI
```

**Verified, not claimed:**

- `test_bow_matches_notebook_cosine_exactly` compares engine scores against a
  literal `cosine_similarity()` call on the same vectors: max absolute difference
  ~1e-15 (float noise).
- Bag-of-words and TF-IDF agree on ~38% of top-10 slots across seed films — same
  model family, genuinely different weighting.
- **No accuracy metric is reported anywhere.** The dataset has no relevance labels,
  so precision@k, recall@k and NDCG cannot be computed. The About page says so
  rather than quoting a number.

---

## Data: present, derived, and absent

`movies_clean.csv` has exactly three columns: `movie_id`, `title`, `tags`.

| Field | Status |
| --- | --- |
| Title, id, tag text | **Present** |
| Genres | **Derived** — 19 canonical TMDB genres matched against the contiguous genre run in `tags`. Recovers 4,786 of 4,800 films (99.7%). |
| Overview | **Derived** — the prose before the genre block, trimmed to whole sentences. |
| Plot keywords | **Present** as tokens in `tags`; power mood matching and "common themes". |
| Year, rating, votes, runtime, language, budget, revenue, tagline, popularity | **Derived from the raw TMDB files** when `data/raw/` is present (see below). |
| Cast (top 5), director | **Derived from `tmdb_5000_credits.csv`**. |
| Poster | **Fetched** from Wikipedia at runtime; TMDB if a key is set. |

### Metadata extraction

`services/local_metadata.py` reads the raw files and caches the result:

| Field | Coverage |
| --- | --- |
| year, rating, votes, runtime, language | 4,800 / 4,800 |
| director | 4,770 |
| cast (top 5) | 4,800 |
| budget, revenue | 3,763 / 3,376 |
| tagline, keywords, popularity, status | all |

It parses the 39 MB credits file with `json.loads` (~2 s, versus ~15 s for
`ast.literal_eval`) and writes `data/processed/metadata.csv` (1.2 MB, 0.04 s to
load). The cache rebuilds when the raw files change and works on its own when they
are absent — that is how the shipped package carries ratings without 44 MB of CSV.

Everything downstream was already written to use these columns when present, so
this single merge switches on the year/rating/language filters, sorting by
rating/year/popularity, the Top rated / Hidden gems / Recently released shelves,
budget-versus-revenue, cast and director in Compare, and favourite directors in
My Taste.

### Genre derivation

The one trap worth knowing: a genre word in ordinary prose ("his **war** on
crime") is not a genre tag. The matcher requires the genre run to be
single-space-separated, which prose is not. See `test_genre_word_in_prose_is_not_a_tag`.

> The notebook defines a Porter-stemming step at the end, but it runs *after* the
> CSV export and was never re-exported. The shipped tags are therefore unstemmed,
> and CineMatch trains on exactly that text.

---

## Pages

| Page | What it does |
| --- | --- |
| **Home** | Deterministic daily featured film, title search, genre shortcuts, "Surprise me", profile picks, watchlist shelf, plus shelves for Top rated / Hidden gems / Recently released when metadata exists. |
| **Explore Movies** | Partial case-insensitive search, genre filter, sort, pagination (12/page). Year, rating and language filters appear only when the data behind them exists. |
| **Recommendations** | Pick any film → ranked neighbours with match score and a *why this movie* line built from shared genres and shared tag terms. MMR diversity re-ranking, genre and rating filters, watchlist exclusion, original-versus-diversified comparison, BoW-versus-TF-IDF comparison. |
| **Mood Discovery** | 10 moods mapped through documented genre weights and keyword rules. Every card shows the rule that matched it. |
| **Compare Movies** | Two films side by side: fact sheet, shared and different genres, shared plot terms, similarity score, genre radar. No "better film" verdict — the data cannot support one. |
| **My Watchlist** | SQLite-backed. Collections (Want to Watch / Favorites / Watched / Rewatch Later), favourites, watched flags, in-list search and genre filter, bulk editor. Duplicate prevention is a primary key, not a UI check. |
| **My Taste** | Genre affinity, collection mix, saved-per-day, favourite directors and actors, affinity-based picks. Off until 3 distinct films, with the weighting table shown. |
| **About the Model** | The pipeline, measured numbers, derivation rules, and an honest list of limitations. |

**Movie details** is its own screen, not a panel: selecting a film replaces the
page content, `Back` returns to the page you came from, and the sidebar closes it.
It shows poster, year, rating, runtime, language, genres, tagline, overview, votes,
popularity, budget → gross, keyword chips, director, top-3 cast, five actions, and
a "More like this" shelf.

**Discovery Roulette** lives on Home ("Surprise me"): pseudo-random selection from
a filtered pool, nonce-seeded so pressing it again moves to a different film.

---

## Interface

**Shelves, not grids.** Home renders horizontally scrolling rows. Hovering a
poster slides up a panel with rating, year, runtime, language, genre chips and two
icon buttons (＋ watchlist, ⓘ details). Touch devices get the panel permanently
visible, since there is no hover to trigger it.

**Top bar.** Sticky, blurred: brand on the left, dark/light icon buttons on the
right. The sidebar is navigation only.

**Icons.** Material icons (`st.button(icon=":material/bookmark_add:")`) on every
action. The sidebar uses icon buttons rather than a radio group because
`st.radio` silently strips Material icons from its labels — verified in the
browser: `:material/home: Home` renders as the text "home Home".

**Genre colour carries information.** Every genre has its own hue, used on its
chips and dots, so a shelf reads as varied and the colour means something.

| | Dark | Light |
| --- | --- | --- |
| Background | `#0B0C14` | `#F7F7FB` |
| Surface | `#131523` | `#FFFFFF` |
| Card | `#171A29` | `#FFFFFF` |
| Text | `#F2F3F8` | `#14151F` |
| Accent | `#7C6BFF` | `#5B4BE0` |
| Secondary | `#22D3EE` | `#0E7490` |

Streamlit fixes its own theme at start-up (`set_page_config` has no theme
argument in 1.68), so the switch works by swapping CSS custom properties: the
stylesheet is written entirely against variables and `components/theme.py` injects
the active palette. Plotly charts resolve their colours per render, because a
canvas cannot read CSS variables.

**Mobile.** Below 900 px the layout tightens, posters cap their width so they do
not stretch to the viewport, reason lines hide, and the comparison table collapses
to one column.

**Posters** come from three sources in order: TMDB (needs `TMDB_API_KEY`),
Wikipedia (keyless, the film article's theatrical poster), then a generated cover
(duotone field, geometric motif, film grain, title set large). Wikipedia images are
downloaded once, downscaled to 400 px with Pillow and stored as bytes in SQLite;
the UI embeds them as `data:` URIs, so nothing is hotlinked and cached posters work
offline.

---

## Architecture

```
cinematch/
├── app.py                           # Entry point: page config, CSS, navigation, routing and initialization
├── config.py                        # Central configuration: paths, themes, genres and environment variables
├── assets/css/style.css             # Design system: layouts, cards, animations, themes and responsive styling
├── components/                      # Reusable UI components and application state
│   ├── __init__.py
│   ├── app_state.py                	 # Session state, navigation and selected movies
│   ├── charts.py           	         # Plotly charts and visualizations
│   ├── filters.py          	         # Reusable search, genre, year and rating filters
│   ├── movie_card.py      	         # Movie cards, poster grids and shelves
│   ├── movie_details.py    	         # Movie detail layouts and information displays
│   ├── sidebar.py          	         # Sidebar navigation and controls
│   ├── theme.py           	         # Dark/light theme and CSS variable management
│   └── ui.py             	         # Shared UI elements: headers, badges, chips and posters
├── views/                           # Application pages (8 modules)
│   ├── __init__.py
│   ├── home.py                     	 # Featured movies and discovery shelves
│   ├── explore.py          	         # Movie catalogue, search and filters
│   ├── recommendations.py  	         # Content-based movie recommendations
│   ├── mood_discovery.py   	         # Rule-based mood-based movie discovery
│   ├── compare.py          	         # Side-by-side movie comparison
│   ├── watchlist.py        	         # Watchlists, favourites and collections
│   ├── my_taste.py         	         # User taste profile from movie interactions
│   └── model_info.py       	         # Recommendation methodology and model insights
├── services/                        # Business logic and application services
│   ├── __init__.py
│   ├── movie_service.py             	 # Movie catalogue, metadata and filtering
│   ├── recommendation_service.py    	 # Recommendation ranking and orchestration
│   ├── mood_service.py             	 # Mood matching and recommendations
│   ├── comparison_service.py        	 # Movie comparison and similarity analysis
│   ├── taste_service.py            	 # User taste profile generation
│   ├── poster_service.py           	 # Poster retrieval and caching
│   ├── enrichment_service.py       	 # Optional TMDB metadata enrichment
│   ├── local_metadata.py           	 # Metadata extraction from local TMDB datasets
│   └── dataset_locator.py          	 # Dataset discovery and path resolution
├── models/                          # Recommendation algorithms and model loading
│   ├── __init__.py
│   ├── recommendation_engine.py    	 # BoW, TF-IDF, cosine similarity, MMR and explanations
│   ├── model_loader.py             	 # Loads model artifacts or rebuilds from processed data
│   └── artifacts/                  	 # Serialized model artifacts
│       ├── movies.pkl
│       ├── similarity.pkl
│       └── vectorizer.pkl
├── database/database.py             # SQLite: watchlists, favourites, collections and caches
├── .streamlit/config.toml           # Streamlit theme and server configuration
├── data/                            # Raw and processed movie datasets
│   ├── raw/
│   │   ├── tmdb_5000_movies.csv    	 # Original movie metadata
│   │   └── tmdb_5000_credits.csv   	 # Original cast and crew data
│   └── processed/
│       ├── movies_clean.csv        	 # Cleaned catalogue: movie IDs, titles and tags
│       └── metadata.csv            	 # Derived metadata: year, rating, cast and director
├── notebooks/movie-recommender-system.ipynb  	# Original ML experimentation and model development
├── screenshots/                     # Application screenshots for documentation
├── tools/                           # Dataset and model utility scripts
│   ├── build_dataset.py            	 # Rebuilds cleaned catalogue from raw TMDB files
│   └── verify_legacy_model.py      	 # Compares legacy artifacts with a rebuilt model
├── tests/                           # Automated application and unit tests(171 tests)
│   ├── __init__.py
│   ├── conftest.py                 	 # Shared fixtures and test configuration
│   ├── test_app_smoke.py           	 # Application startup tests
│   ├── test_engine.py              	 # Recommendation engine tests
│   ├── test_filters.py             	 # Search and filtering tests
│   ├── test_mood.py                	 # Mood discovery tests
│   ├── test_comparison.py          	 # Movie comparison tests
│   ├── test_dataset_locator.py     	 # Dataset path resolution tests
│   ├── test_posters.py             	 # Poster retrieval and caching tests
│   └── test_watchlist.py           	 # Watchlist and database tests
├── README.md                        # Project overview, features, architecture, setup, testing and deployment
├── LICENSE.txt                      # Project licensing information
├── .env.example                     # Template for environment variables and API keys
├── .gitignore                       # Excludes virtual environments, caches, secrets and temporary files
└── requirements.txt                 # Python dependencies
```

`views/` is used instead of `pages/` on purpose: Streamlit auto-builds navigation
from `pages/`, which would fight the custom sidebar.

---

## Where to change what

| To change | Edit |
| --- | --- |
| Colours (both modes) | `components/theme.py` → `PALETTES` |
| Genre hues | `components/ui.py` → `GENRE_HUES` |
| Card / shelf layout, hover animation | `assets/css/style.css` → the shelf and card blocks |
| What a card shows | `components/movie_card.py` → `card_html`, `_hover_card_html` |
| Nav labels and icons | `components/app_state.py` → `NAV_ICONS` |
| Detail screen content | `components/movie_details.py` → `_render_body` |
| Page bodies | `views/*.py` |
| Filter widgets | `components/filters.py` |
| Chart styling | `components/charts.py` |
| Poster fetch budget | `services/poster_service.py` → `RENDER_BUDGET_S` |

`style.css` carries a few `!important` overrides for Streamlit's own widgets
(selects, sliders, expanders) because those compute their colours internally and
will not follow the CSS variables.

---

## Design decisions

**Rows, not a matrix.** `cosine_similarity()` on 4,800 films materialises ~184 MB
and costs seconds per cold start. Normalising rows once and scoring
`row @ matrix.T` returns identical numbers in ~2 ms.

**Diversity is opt-in and anchored.** MMR with λ = 0.85, at most 3 titles per
genre, and a relevance floor at 25% of the top score. The best match is always
kept first; if the floor starves the pool, remaining slots are backfilled in
similarity order so asking for eight results returns eight. `lam=1.0` reproduces
the original ranking exactly — that is what the before/after table uses.

**Poster fetching is time-boxed.** Each render gets one 0.7 s budget shared by
every shelf on the page. Cached posters appear instantly; anything left over is
picked up on a later render. A page can never block on the network.

**Enrichment never blocks.** No `TMDB_API_KEY` → no rating filters and an
explanatory caption. With a key: one request per film, cached in SQLite forever,
every failure degrading to "no data".

**Navigation is stateless-safe.** Streamlit forbids writing a widget's session key
after the widget exists, so navigation requests are parked under `_nav_target` and
applied at the top of the next run.

---

## Performance

Measured with `streamlit.testing` before and after the fixes:

| Page | Before | After |
| --- | --- | --- |
| Explore | 11.4 s | 0.9 s |
| Recommendations | 11.6 s | 1.1 s |
| Mood Discovery | 10.0 s | 2.2 s |
| Home (revisit) | 0.1 s | 0.1 s |

The cause was synchronous poster downloads: every grid fetched its images before
rendering. Three changes fixed it:

1. **A per-render time budget** (`RENDER_BUDGET_S = 0.7`).
2. **The second vectoriser is gated** behind a checkbox — building TF-IDF cost
   ~2 s on *every* Recommendations render, because an `st.expander` still
   executes its body.
3. **`cache_resource` instead of `cache_data`** for the catalogue — `cache_data`
   pickles tens of MB on every call just to hand back a copy.

Cold start is ~5–8 s (imports, engine, metadata cache); every page after that is
about a second.

---

## Testing

```
$ python -m pytest
171 passed
```

| Suite | Covers |
| --- | --- |
| `test_engine.py` | Loading, self-similarity, symmetry, k results, self-exclusion, `exclude_ids`, `allowed_ids`, ordering, MMR invariants, explanations, profile ranking, legacy `.pkl` adapter, BoW↔notebook parity |
| `test_filters.py` | Derivation edge cases, search, genre/combined filters, unavailable-filter fallback, sorting, pagination |
| `test_watchlist.py` | Add/remove, duplicate rejection, collections, flags, persistence, reset |
| `test_mood.py` | Keyword reachability, coverage, scoring bounds, threshold behaviour, determinism, empty input |
| `test_comparison.py` | Shared/distinct genres, missing-metadata flags, symmetry, orchestration, surprise-me, taste profile |
| `test_dataset_locator.py` | Search order, env override, empty files, metadata extraction, zero-budget handling, catalogue merge with and without metadata |
| `test_posters.py` | Cache hits, transient-versus-permanent misses, offline behaviour |
| `test_app_smoke.py` | Every page renders via `AppTest`, save/seed/detail/mood flows, graceful failure with no dataset |

Not tested: live TMDB calls (no key, no network in CI). The disabled path is
tested; the enabled path is written defensively and untested.

---

## Known limitations

- No ratings or users → no collaborative filtering, no popularity metric.
- Similarity inherits dataset bias: sequels dominate (shared cast and keywords),
  and films with short tag strings get weak neighbours.
- Genre derivation is a heuristic; 14 films end up unclassified.
- Moods are documented rules, not a trained classifier.
- No offline evaluation: precision@k, recall@k and NDCG do not exist here.
- Wikimedia rate-limits bursts. A throttled lookup is deliberately **not** cached
  as a miss, so it retries later; the About page has a "Retry films with no
  poster" button.
- A custom hamburger that toggles the sidebar is not possible in Streamlit — there
  is no API to open or close it from Python, and components run in a sandboxed
  iframe that cannot reach the page. The menu button is Streamlit's native toggle,
  restyled.

---

## Credits

- Dataset: [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (Kaggle).
- Posters: Wikipedia film articles, used for identification and cached locally.
  For production use, the official TMDB API is the correct source.
- Built with [Streamlit](https://streamlit.io), [scikit-learn](https://scikit-learn.org),
  [Plotly](https://plotly.com/python/) and [Pillow](https://python-pillow.org).
