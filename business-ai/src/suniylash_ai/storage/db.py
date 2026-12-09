"""Engine and session setup."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from suniylash_ai.config import Settings
from suniylash_ai.storage.models import Base


def _is_sqlite_memory(database: str | None) -> bool:
    return database in (None, "", ":memory:") or (database or "").startswith("file::memory:")


def make_engine(url: str, *, echo: bool = False) -> Engine:
    """Create an engine for ``url``.

    For SQLite, foreign keys are switched on for every connection, and an in-memory
    database (``sqlite://``) uses a single shared connection so every session sees
    the same data.
    """
    parsed = make_url(url)
    kwargs: dict[str, Any] = {"echo": echo}
    is_sqlite = parsed.get_backend_name() == "sqlite"
    if is_sqlite and _is_sqlite_memory(parsed.database):
        kwargs["poolclass"] = StaticPool
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(parsed, **kwargs)
    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create all tables that do not exist yet."""
    Base.metadata.create_all(engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def from_settings(settings: Settings) -> sessionmaker[Session]:
    """Engine + tables + session factory for ``settings.database_url``."""
    engine = make_engine(settings.database_url)
    init_db(engine)
    return make_session_factory(engine)
