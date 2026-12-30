"""A SQLite stand-in for lnadb: stub tables in an attached ``dev`` schema (no live database).

The raw column names are lnadb's own (quoted upper case, with the hyphen in ``"DATE-OBS"``).
The others are the lnapgdb loader's tables that robo43 reads, with the columns it reads.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from robo43.config import DatabaseSettings, Settings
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

_LNAPGDB_DDL = {
    "processed_table": "raw_id INTEGER, config_hash TEXT, proc_status TEXT, is_current BOOLEAN",
    "processed_reproc": "id INTEGER PRIMARY KEY, kind TEXT, rawpath TEXT, raw_id INTEGER, "
    "uuid TEXT, night TEXT, instrume TEXT, requested_at TEXT, status TEXT",
    "raw_problem": "raw_path TEXT PRIMARY KEY, status TEXT",
    "processed_pinned": "produuid TEXT, cat_uuid TEXT",
}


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
    return Settings(db=DatabaseSettings(schema_raw="dev"), **changes)


def make_engine(*, tables: bool = True) -> Engine:
    """In-memory SQLite with ``dev`` attached, foreign keys on, raw (and lnapgdb's) tables."""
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
            for name, columns in _LNAPGDB_DDL.items():
                conn.execute(text(f"CREATE TABLE dev.{name} ({columns})"))
    return engine


def execute(engine: Engine, statement: str, **values) -> None:
    with engine.begin() as conn:
        conn.execute(text(statement), values)


def add_request(
    engine: Engine,
    kind: str,
    *,
    night: str = "2025-11-07",
    rawpath: str | None = None,
    uuid: str | None = None,
    instrume: str | None = "SPLUSINST",
    status: str = "pending",
) -> None:
    execute(
        engine,
        "INSERT INTO dev.processed_reproc (kind, rawpath, uuid, night, instrume, requested_at,"
        " status) VALUES (:kind, :rawpath, :uuid, :night, :instrume, '2025-11-09', :status)",
        kind=kind, rawpath=rawpath, uuid=uuid, night=night, instrume=instrume, status=status,
    )


def add_problem(engine: Engine, raw_path: str, status: str) -> None:
    execute(
        engine,
        "INSERT INTO dev.raw_problem (raw_path, status) VALUES (:p, :s)",
        p=raw_path, s=status,
    )


def pin(engine: Engine, produuid: str | None = None, cat_uuid: str | None = None) -> None:
    execute(
        engine,
        "INSERT INTO dev.processed_pinned (produuid, cat_uuid) VALUES (:p, :c)",
        p=produuid, c=cat_uuid,
    )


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


def counts(engine: Engine) -> dict[str, int]:
    """Rows of each lnapgdb table: robo43 must leave them as they are."""
    with engine.connect() as conn:
        return {
            name: conn.execute(text(f"SELECT count(*) FROM dev.{name}")).scalar_one()
            for name in _LNAPGDB_DDL
        }
