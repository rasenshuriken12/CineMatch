"""Shared fixtures.

The database path is redirected to a temporary file *before* `config` is
imported, so no test ever touches a real user database.
"""

from __future__ import annotations

import os
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["CINEMATCH_DB"] = str(Path(tempfile.mkdtemp()) / "test_cinematch.db")

warnings.filterwarnings("ignore")

import pytest  # noqa: E402

import config  # noqa: E402
from database import database  # noqa: E402
from models.model_loader import load_engine  # noqa: E402


@pytest.fixture(scope="session")
def engine():
    """The real engine, built once for the whole session."""
    return load_engine()


@pytest.fixture(autouse=True)
def clean_db():
    """Every test starts from an empty watchlist and interaction log."""
    database.reset()
    database.reset_cache()
    yield
    database.reset()
    database.reset_cache()


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Point the database at a throwaway file for persistence tests."""
    path = tmp_path / "persist.db"
    monkeypatch.setattr(config, "DB_PATH", path)
    yield path
