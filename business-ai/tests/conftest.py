"""Shared fixtures: a fresh in-memory SQLite database per test. Sample data is made up."""

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine

from suniylash_ai.storage import Repository, init_db, make_engine, make_session_factory


@pytest.fixture
def engine() -> Iterator[Engine]:
    eng = make_engine("sqlite://")
    init_db(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def repo(engine: Engine) -> Repository:
    return Repository(make_session_factory(engine))
