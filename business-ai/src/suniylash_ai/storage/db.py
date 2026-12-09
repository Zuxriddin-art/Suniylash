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

    For SQLite, foreign keys are switched on for every connection. An in-memory
    database (``sqlite://``) uses one shared connection (``StaticPool``) so every
    session sees the same data; that mode is for tests only, since all threads then
    share a single connection and the data is lost when the engine is disposed.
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


def from_settings(settings: Settings) -> tuple[Engine, sessionmaker[Session]]:
    """Create the engine and tables for ``settings.database_url``.

    Returns ``(engine, session_factory)``; call ``engine.dispose()`` on shutdown.
    """
    engine = make_engine(settings.database_url)
    init_db(engine)
    return engine, make_session_factory(engine)
