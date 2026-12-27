"""Database connection for the ``robo43 db`` commands.

The URL comes from ``ROBO43_DB_URL``, else ``[db] url``.  It never carries a password: libpq
reads ``~/.pgpass`` (or ``PGPASSFILE``) and enforces mode 0600 itself.
"""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

from robo43.exceptions import DatabaseError

if TYPE_CHECKING:
    from sqlalchemy.engine import URL, Engine

    from robo43.config import Settings

__all__ = ["database_url", "make_engine", "require_db", "require_sqlalchemy"]


def _require_module(name: str) -> None:
    try:
        importlib.import_module(name)
    except ImportError as exc:
        msg = f"{name} is not installed; install the [db] extra: pip install 'robo43[db]'"
        raise DatabaseError(msg) from exc


def require_sqlalchemy() -> None:
    """Raise :class:`DatabaseError` when the ``[db]`` extra is not installed."""
    _require_module("sqlalchemy")


def database_url(settings: Settings) -> str:
    """The configured URL string (``ROBO43_DB_URL`` wins over ``[db] url``)."""
    url = os.environ.get("ROBO43_DB_URL") or settings.db.url
    if not url:
        msg = "no database URL: set ROBO43_DB_URL or [db] url (the password goes in ~/.pgpass)"
        raise DatabaseError(msg)
    return url


def require_db(settings: Settings) -> URL:
    """Check that the ``[db]`` extra and a usable URL are there; return the parsed URL.

    Raises :class:`DatabaseError` otherwise.  A bare ``postgresql://`` URL is mapped to the
    psycopg (v3) driver.  Error messages never echo the URL.
    """
    require_sqlalchemy()
    from sqlalchemy.engine import make_url

    text = database_url(settings)
    try:
        url = make_url(text)
    except Exception as exc:
        msg = "the database URL cannot be parsed"
        raise DatabaseError(msg) from exc
    if url.password is not None or "password" in url.query:
        msg = "the database URL must not carry a password; put it in ~/.pgpass (mode 0600)"
        raise DatabaseError(msg)
    if url.drivername in ("postgresql", "postgres"):
        url = url.set(drivername="postgresql+psycopg")
    if url.drivername == "postgresql+psycopg":
        _require_module("psycopg")
    return url


def make_engine(settings: Settings) -> Engine:
    """An engine with ``[db]`` ``pool_pre_ping`` / ``statement_timeout_ms`` applied."""
    url = require_db(settings)
    from sqlalchemy import create_engine

    kwargs: dict[str, Any] = {"pool_pre_ping": settings.db.pool_pre_ping}
    if url.get_backend_name() == "postgresql":
        kwargs["pool_size"] = settings.db.pool_size
        if settings.db.statement_timeout_ms > 0:
            timeout = int(settings.db.statement_timeout_ms)
            kwargs["connect_args"] = {"options": f"-c statement_timeout={timeout}"}
    return create_engine(url, **kwargs)
