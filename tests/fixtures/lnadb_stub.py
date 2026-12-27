"""A SQLite stand-in for lnadb: stub raw tables in an attached ``dev`` schema (no live database).

The raw column names are lnadb's own (quoted upper case, with the hyphen in ``"DATE-OBS"``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from robo43.config import DatabaseSettings, Settings
from robo43.db.models import TABLE_NAMES, build_metadata, create_tables, reduced_tables
from robo43.logging_setup import ROOT_LOGGER_NAME

_RAW_DDL = (
    """CREATE TABLE dev.primary_table (
        id INTEGER PRIMARY KEY, "FILENAME" TEXT, "INSTRUME" TEXT, "OBJECT" TEXT,
        "OBSTYPE" TEXT, "EXPTIME" DOUBLE, "DATE-OBS" TEXT, "TELESCOP" TEXT,
        raw_path TEXT UNIQUE, ra_deg DOUBLE, dec_deg DOUBLE)""",
    """CREATE TABLE dev.splusinst (
        id INTEGER PRIMARY KEY REFERENCES primary_table(id) ON DELETE CASCADE,
        "FILTER" TEXT, "INSTMODE" TEXT)""",
)


@contextmanager
def restored_logging() -> Iterator[None]:
    """Undo what ``main()`` does to the package logger, so later tests see it untouched."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    try:
        yield
    finally:
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def db_settings(**changes) -> Settings:
    return Settings(db=DatabaseSettings(schema_raw="dev", schema_reduced="dev"), **changes)


def make_engine(*, tables: bool = True) -> Engine:
    """In-memory SQLite with ``dev`` attached, foreign keys on, raw (and new) tables."""
    engine = create_engine("sqlite://", poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _on_connect(connection, _record):
        cursor = connection.cursor()
        cursor.execute("ATTACH DATABASE ':memory:' AS dev")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    with engine.begin() as conn:
        for statement in _RAW_DDL:
            conn.execute(text(statement))
    if tables:
        create_tables(engine, db_settings())
    return engine


def add_raw(
    engine: Engine,
    raw_id: int,
    raw_path: str,
    *,
    obj: str = "MC0087",
    obstype: str = "OBJECT",
    filt: str = "R",
    exptime: float = 100.0,
    date_obs: str | None = None,
    instmode: str | None = "PHOTOMETRY",
    filename: str | None = None,
) -> str:
    with engine.begin() as conn:
        conn.execute(
            text(
                'INSERT INTO dev.primary_table (id, "FILENAME", "INSTRUME", "OBJECT", "OBSTYPE",'
                ' "EXPTIME", "DATE-OBS", "TELESCOP", raw_path) VALUES (:id, :filename,'
                " 'SPLUSINST', :obj, :obstype, :exptime, :date_obs, 'T80S', :raw_path)"
            ),
            {
                "id": raw_id,
                "filename": filename or Path(raw_path).name,
                "obj": obj,
                "obstype": obstype,
                "exptime": exptime,
                "date_obs": date_obs or f"2025-11-08T01:{raw_id % 60:02d}:00",
                "raw_path": raw_path,
            },
        )
        conn.execute(
            text('INSERT INTO dev.splusinst (id, "FILTER", "INSTMODE") VALUES (:id, :f, :m)'),
            {"id": raw_id, "f": filt, "m": instmode},
        )
    return raw_path


def table(name: str):
    return reduced_tables(build_metadata("dev", "dev"))[name]


def rows(engine: Engine, name: str) -> list[dict]:
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(select(table(name)))]


def counts(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        return {
            name: conn.execute(select(func.count()).select_from(table(name))).scalar_one()
            for name in TABLE_NAMES
        }
