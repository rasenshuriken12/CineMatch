"""Dataset discovery and rebuild: the app must find the CSV or explain itself."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from services import dataset_locator as dl

NAME = dl.DATASET_NAME


def _write(path: Path, rows=3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"movie_id": range(rows), "title": [f"T{i}" for i in range(rows)],
         "tags": ["action space"] * rows}
    ).to_csv(path, index=False)
    return path


# ── Locator ──────────────────────────────────────────────────────────────────
def test_prefers_the_shipped_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "cinematch"
    expected = _write(root / "data" / NAME)
    assert dl.find_dataset(root) == expected


def test_finds_dataset_next_to_app(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "cinematch"
    root.mkdir()
    expected = _write(root / NAME)
    assert dl.find_dataset(root) == expected


def test_finds_dataset_in_a_parent_project(tmp_path, monkeypatch):
    """The common split: <repo>/cinematch/ next to <repo>/data/."""
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    repo = tmp_path / "Movie"
    (repo / "cinematch").mkdir(parents=True)
    expected = _write(repo / "data" / NAME)
    assert dl.find_dataset(repo / "cinematch") == expected


def test_finds_dataset_under_data_raw(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    repo = tmp_path / "Movie"
    (repo / "cinematch").mkdir(parents=True)
    expected = _write(repo / "data" / "raw" / NAME)
    assert dl.find_dataset(repo / "cinematch") == expected


def test_env_override_wins(tmp_path, monkeypatch):
    root = tmp_path / "cinematch"
    _write(root / "data" / NAME)
    elsewhere = _write(tmp_path / "anywhere" / "my_movies.csv")
    monkeypatch.setenv("CINEMATCH_DATA", str(elsewhere))
    assert dl.find_dataset(root) == elsewhere


def test_returns_none_when_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    assert dl.find_dataset(tmp_path / "cinematch") is None


def test_empty_file_is_not_a_dataset(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "cinematch"
    (root / "data").mkdir(parents=True)
    (root / "data" / NAME).write_text("")
    assert dl.find_dataset(root) is None


def test_message_lists_searched_paths_and_a_fix(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    message = dl.missing_dataset_message(tmp_path / "cinematch")
    assert "Searched:" in message
    assert NAME in message
    assert "CINEMATCH_DATA" in message
    assert "build_dataset.py" in message


def test_message_mentions_raw_files_when_present(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "Movie"
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / dl.RAW_MOVIES).write_text("x")
    (raw / dl.RAW_CREDITS).write_text("x")
    message = dl.missing_dataset_message(root / "cinematch")
    assert "tmdb_5000_movies.csv" in message


# ── Rebuild from raw TMDB files ──────────────────────────────────────────────
def _raw_pair(tmp_path: Path) -> tuple[Path, Path]:
    movies = pd.DataFrame(
        {
            "id": [1, 2, 3],  # the real movies file keys films as `id`
            "title": ["Alpha", "Beta", "Gamma"],
            "overview": ["A  spaced   overview.", "Second film.", None],
            "genres": [
                json.dumps([{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]),
                json.dumps([{"id": 35, "name": "Comedy"}]),
                json.dumps([{"id": 18, "name": "Drama"}]),
            ],
            "keywords": [json.dumps([{"name": "space war"}]), json.dumps([]), json.dumps([])],
        }
    )
    credits = pd.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "title": ["Alpha", "Beta", "Gamma"],
            "cast": [
                json.dumps([{"name": "Sam Worthington"}, {"name": "Zoe Saldana"},
                            {"name": "Sigourney Weaver"}, {"name": "Fourth Actor"}]),
                json.dumps([{"name": "Solo Actor"}]),
                json.dumps([]),
            ],
            "crew": [
                json.dumps([{"name": "James Cameron", "job": "Director"}]),
                json.dumps([{"name": "Other Person", "job": "Producer"}]),
                json.dumps([]),
            ],
        }
    )
    movies_path = tmp_path / "tmdb_5000_movies.csv"
    credits_path = tmp_path / "tmdb_5000_credits.csv"
    movies.to_csv(movies_path, index=False)
    credits.to_csv(credits_path, index=False)
    return movies_path, credits_path


def test_build_produces_the_expected_columns(tmp_path):
    from tools.build_dataset import build

    frame = build(*_raw_pair(tmp_path))
    assert list(frame.columns) == ["movie_id", "title", "tags"]


def test_build_drops_rows_with_nulls(tmp_path):
    from tools.build_dataset import build

    frame = build(*_raw_pair(tmp_path))
    assert len(frame) == 2, "the row with a null overview must be dropped"


def test_build_joins_multiword_names_without_spaces(tmp_path):
    from tools.build_dataset import build

    tags = build(*_raw_pair(tmp_path)).iloc[0]["tags"]
    assert "sciencefiction" not in tags  # not a genre here
    assert "action" in tags and "adventure" in tags
    assert "samworthington" in tags
    assert "spacewar" in tags, "multi-word keywords are joined"
    assert "jamescameron" in tags


def test_build_keeps_only_the_first_three_cast_members(tmp_path):
    from tools.build_dataset import build

    tags = build(*_raw_pair(tmp_path)).iloc[0]["tags"]
    assert "sigourneyweaver" in tags
    assert "fourthactor" not in tags


def test_build_normalises_overview_whitespace(tmp_path):
    from tools.build_dataset import build

    tags = build(*_raw_pair(tmp_path)).iloc[0]["tags"]
    assert "a spaced overview." in tags


def test_build_output_is_readable_by_the_catalogue_loader(tmp_path):
    from tools.build_dataset import build
    from services.movie_service import load_catalogue

    out = tmp_path / "movies_clean.csv"
    build(*_raw_pair(tmp_path)).to_csv(out, index=False)

    cat = load_catalogue(str(out))
    assert len(cat) == 2
    assert "Action" in cat.row(1)["genres"]
    assert cat.row(1)["overview"].startswith("A spaced overview")


def test_finds_dataset_under_data_processed(tmp_path, monkeypatch):
    """The raw/ → processed/ split that most notebooks use."""
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "cinematch"
    expected = _write(root / "data" / "processed" / NAME)
    assert dl.find_dataset(root) == expected


def test_finds_dataset_under_data_clean(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "cinematch"
    expected = _write(root / "data" / "clean" / NAME)
    assert dl.find_dataset(root) == expected


def test_shipped_layout_wins_over_processed(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    root = tmp_path / "cinematch"
    shipped = _write(root / "data" / NAME)
    _write(root / "data" / "processed" / NAME)
    assert dl.find_dataset(root) == shipped


def test_finds_processed_dataset_in_a_parent_project(tmp_path, monkeypatch):
    monkeypatch.delenv("CINEMATCH_DATA", raising=False)
    repo = tmp_path / "Movie"
    (repo / "cinematch").mkdir(parents=True)
    expected = _write(repo / "data" / "processed" / NAME)
    assert dl.find_dataset(repo / "cinematch") == expected


def test_raw_files_found_under_data_raw(tmp_path):
    root = tmp_path / "cinematch"
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / dl.RAW_MOVIES).write_text("x")
    (raw / dl.RAW_CREDITS).write_text("x")
    found = dl.find_raw_tmdb(root)
    assert found is not None and found[0].name == dl.RAW_MOVIES


# ── Local metadata from the raw TMDB files ──────────────────────────────────
def _raw_metadata_pair(tmp_path: Path):
    movies = pd.DataFrame(
        {
            "id": [155, 862],
            "budget": [185000000, 30000000],
            "revenue": [1004558444, 373554033],
            "runtime": [152, 81],
            "release_date": ["2008-07-16", "1995-10-30"],
            "original_language": ["en", "en"],
            "popularity": [120.5, 84.2],
            "vote_average": [8.2, 7.7],
            "vote_count": [12002, 5415],
            "tagline": ["Why So Serious?", ""],
            "status": ["Released", "Released"],
            "keywords": ['[{"name": "dc comics"}, {"name": "crime"}]', '[{"name": "toy"}]'],
        }
    )
    credits = pd.DataFrame(
        {
            "movie_id": [155, 862],
            "title": ["The Dark Knight", "Toy Story"],
            "cast": [
                '[{"name": "Christian Bale"}, {"name": "Heath Ledger"}]',
                '[{"name": "Tom Hanks"}]',
            ],
            "crew": [
                '[{"job": "Producer", "name": "X"}, {"job": "Director", "name": "Christopher Nolan"}]',
                '[{"job": "Director", "name": "John Lasseter"}]',
            ],
        }
    )
    m = tmp_path / "tmdb_5000_movies.csv"
    c = tmp_path / "tmdb_5000_credits.csv"
    movies.to_csv(m, index=False)
    credits.to_csv(c, index=False)
    return m, c


def test_metadata_builds_expected_fields(tmp_path):
    from services import local_metadata as lm

    frame = lm.build(*_raw_metadata_pair(tmp_path))
    row = frame[frame.movie_id == 155].iloc[0]
    assert int(row["year"]) == 2008
    assert float(row["rating"]) == 8.2
    assert int(row["runtime"]) == 152
    assert row["language"] == "en"
    assert float(row["budget"]) == 185_000_000
    assert row["director"] == "Christopher Nolan"
    assert "Christian Bale" in row["cast"]


def test_metadata_zero_budget_becomes_null(tmp_path):
    from services import local_metadata as lm

    m, c = _raw_metadata_pair(tmp_path)
    movies = pd.read_csv(m)
    movies.loc[0, "budget"] = 0
    movies.to_csv(m, index=False)
    frame = lm.build(m, c)
    assert pd.isna(frame[frame.movie_id == 155].iloc[0]["budget"])


def test_metadata_reports_available_columns(tmp_path):
    from services import local_metadata as lm

    frame = lm.build(*_raw_metadata_pair(tmp_path))
    availability = lm.availability(frame)
    assert availability["rating"] and availability["year"] and availability["director"]


def test_catalogue_merges_metadata(monkeypatch):
    """With metadata present the catalogue gains year, rating and runtime."""
    from services import local_metadata as lm
    from services.movie_service import _build_frame

    fake = pd.DataFrame(
        {
            "movie_id": [155, 862],
            "year": [2008.0, 1995.0],
            "rating": [8.2, 7.7],
            "vote_count": [12002, 5415],
            "runtime": [152.0, 81.0],
            "language": ["en", "en"],
            "budget": [185000000.0, 30000000.0],
            "revenue": [1004558444.0, 373554033.0],
            "popularity": [120.5, 84.2],
            "tagline": ["Why So Serious?", None],
            "status": ["Released", "Released"],
            "director": ["Christopher Nolan", "John Lasseter"],
            "cast": ["Christian Bale", "Tom Hanks"],
            "keywords": ["dc comics, crime", "toy"],
            "release_date": ["2008-07-16", "1995-10-30"],
        }
    )
    monkeypatch.setattr(lm, "load_metadata", lambda: fake)
    df = _build_frame(
        pd.DataFrame(
            {
                "movie_id": [155, 862],
                "title": ["The Dark Knight", "Toy Story"],
                "tags": ["action crime batman", "animation family toys"],
            }
        )
    )
    assert df.loc[df.movie_id == 155, "year"].iloc[0] == 2008
    assert df.loc[df.movie_id == 155, "rating"].iloc[0] == 8.2
    assert df.loc[df.movie_id == 155, "director"].iloc[0] == "Christopher Nolan"


def test_catalogue_without_metadata_still_works(monkeypatch):
    """No raw files: the columns exist but are null, so the UI hides them."""
    from services import local_metadata as lm
    from services.movie_service import _build_frame

    monkeypatch.setattr(lm, "load_metadata", lambda: None)
    df = _build_frame(
        pd.DataFrame({"movie_id": [1], "title": ["A"], "tags": ["action"]})
    )
    assert "rating" in df.columns and df["rating"].isna().all()
    assert "year" in df.columns and df["year"].isna().all()
