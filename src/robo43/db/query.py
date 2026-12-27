"""Which raw frames to process: a selection on lnadb's raw tables.

``primary_table`` holds the common header keywords as quoted upper-case columns; the
instrument child table (``INSTRUME.lower()``) holds ``FILTER`` and ``INSTMODE``.  There is no
night column: the night is the ``/YYYYMMDD/`` folder of ``raw_path``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from sqlalchemy import Column, Float, Integer, MetaData, Table, Text, exists, or_, select

from robo43.db.models import RAW_PARENT, build_metadata, reduced_tables
from robo43.exceptions import DatabaseError

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings

__all__ = [
    "RawFrame",
    "frames_by_path",
    "instrument_table_name",
    "night_of",
    "parse_night",
    "raw_tables",
    "select_raw",
]

#: ``processed_table.proc_status`` values that count as "already processed".
DONE_STATUSES: tuple[str, ...] = ("reduced", "reduced_degraded")


@dataclass(frozen=True, slots=True)
class RawFrame:
    """One selected raw frame."""

    id: int
    raw_path: str
    filename: str | None = None
    instrume: str | None = None
    object: str | None = None
    obstype: str | None = None
    exptime: float | None = None
    date_obs: str | None = None
    telescop: str | None = None
    filter: str | None = None
    instmode: str | None = None

    @property
    def night(self) -> str | None:
        return night_of(self.raw_path, self.date_obs)


def _is_night(text: str) -> bool:
    if len(text) != 8 or not text.isdigit():
        return False
    try:
        datetime.strptime(text, "%Y%m%d")
    except ValueError:
        return False
    return True


def _folder_night(raw_path: str) -> str | None:
    for part in reversed(PurePosixPath(raw_path).parts[:-1]):
        if _is_night(part):
            return part
    return None


def night_of(raw_path: str, date_obs: str | None = None) -> str | None:
    """``YYYYMMDD`` from the folder of ``raw_path``, else from ``DATE-OBS`` minus 12 h."""
    night = _folder_night(raw_path)
    if night is not None or not date_obs:
        return night
    try:
        when = datetime.fromisoformat(date_obs.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (when - timedelta(hours=12)).strftime("%Y%m%d")


def parse_night(text: str) -> str:
    """``YYYYMMDD`` or ``YYYY-MM-DD`` -> ``YYYYMMDD``."""
    value = text.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        value = value.replace("-", "")
    if not _is_night(value):
        msg = f"not a night (YYYYMMDD or YYYY-MM-DD): {text!r}"
        raise DatabaseError(msg)
    return value


def _nights_between(first: str, last: str) -> list[str]:
    start = datetime.strptime(parse_night(first), "%Y%m%d").date()
    end = datetime.strptime(parse_night(last), "%Y%m%d").date()
    if end < start:
        msg = f"night range {first!r} .. {last!r} is reversed"
        raise DatabaseError(msg)
    days = (end - start).days
    return [date.fromordinal(start.toordinal() + i).strftime("%Y%m%d") for i in range(days + 1)]


def instrument_table_name(instrume: str, raw_table: str | None = None) -> str:
    """The instrument child table: ``raw_table`` or ``instrume.lower()``."""
    name = raw_table or instrume.strip().lower()
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        msg = f"not a usable instrument table name: {name!r} (use --raw-table)"
        raise DatabaseError(msg)
    return name


def raw_tables(schema_raw: str, instrument_table: str | None = None) -> tuple[Table, Table | None]:
    """The columns of the lnadb raw tables that robo43 reads (never created by robo43)."""
    md = MetaData()
    schema = schema_raw or None
    primary = Table(
        RAW_PARENT,
        md,
        Column("id", Integer, primary_key=True),
        Column("FILENAME", Text, quote=True),
        Column("INSTRUME", Text, quote=True),
        Column("OBJECT", Text, quote=True),
        Column("OBSTYPE", Text, quote=True),
        Column("EXPTIME", Float, quote=True),
        Column("DATE-OBS", Text, quote=True),
        Column("TELESCOP", Text, quote=True),
        Column("raw_path", Text),
        schema=schema,
    )
    if instrument_table is None:
        return primary, None
    child = Table(
        instrument_table,
        md,
        Column("id", Integer, primary_key=True),
        Column("FILTER", Text, quote=True),
        Column("INSTMODE", Text, quote=True),
        schema=schema,
    )
    return primary, child


def select_raw(
    engine: Engine,
    settings: Settings,
    *,
    instrume: str,
    night: str | None = None,
    night_range: tuple[str, str] | None = None,
    obstype: str | None = "OBJECT",
    object: str | None = None,
    filter: str | None = None,
    raw_ids: Sequence[int] | None = None,
    exptime_min: float | None = None,
    unprocessed_config_hash: str | None = None,
    limit: int | None = None,
    raw_table: str | None = None,
) -> list[RawFrame]:
    """Raw frames of ``instrume`` matching every given criterion, ordered by ``DATE-OBS``.

    ``unprocessed_config_hash`` drops frames that already have a ``processed_table`` row with
    that hash and a status of ``reduced`` / ``reduced_degraded``.  Frames without a
    ``raw_path`` cannot be processed and are never returned.
    """
    p, s = raw_tables(
        settings.db.schema_raw, instrument_table_name(instrume, raw_table)
    )
    query = (
        select(
            p.c.id,
            p.c.raw_path,
            p.c["FILENAME"].label("filename"),
            p.c["INSTRUME"].label("instrume"),
            p.c["OBJECT"].label("object"),
            p.c["OBSTYPE"].label("obstype"),
            p.c["EXPTIME"].label("exptime"),
            p.c["DATE-OBS"].label("date_obs"),
            p.c["TELESCOP"].label("telescop"),
            s.c["FILTER"].label("filter"),
            s.c["INSTMODE"].label("instmode"),
        )
        .select_from(p.join(s, s.c.id == p.c.id))
        .where(p.c["INSTRUME"] == instrume, p.c.raw_path.is_not(None))
        .order_by(p.c["DATE-OBS"], p.c.id)
    )

    nights: set[str] = set()
    if night is not None:
        nights = {parse_night(night)}
    if night_range is not None:
        in_range = set(_nights_between(*night_range))
        nights = nights & in_range if night is not None else in_range
    if night is not None or night_range is not None:
        if not nights:
            return []
        query = query.where(or_(*[p.c.raw_path.like(f"%/{n}/%") for n in sorted(nights)]))

    if obstype is not None:
        query = query.where(p.c["OBSTYPE"] == obstype)
    if object is not None:
        query = query.where(p.c["OBJECT"] == object)
    if filter is not None:
        query = query.where(s.c["FILTER"] == filter)
    if raw_ids is not None:
        query = query.where(p.c.id.in_(list(raw_ids)))
    if exptime_min is not None:
        query = query.where(p.c["EXPTIME"] >= exptime_min)
    if unprocessed_config_hash is not None:
        md = build_metadata(settings.db.schema_reduced, settings.db.schema_raw)
        done = reduced_tables(md)["processed_table"]
        query = query.where(
            ~exists()
            .where(
                done.c.raw_id == p.c.id,
                done.c.config_hash == unprocessed_config_hash,
                done.c.proc_status.in_(DONE_STATUSES),
            )
            .correlate(p)
        )

    with engine.connect() as conn:
        frames = [RawFrame(**row._asdict()) for row in conn.execute(query)]
    if nights:
        # The LIKE above is only a prefilter: the night is the folder the file sits in.
        frames = [f for f in frames if _folder_night(f.raw_path) in nights]
    return frames[:limit] if limit is not None else frames


def frames_by_path(
    engine: Engine,
    settings: Settings,
    paths: Sequence[str],
    *,
    raw_table: str | None = None,
) -> dict[str, RawFrame]:
    """``raw_path -> RawFrame`` for the paths the database knows."""
    if not paths:
        return {}
    primary, _ = raw_tables(settings.db.schema_raw)
    query = select(primary.c.id, primary.c["INSTRUME"]).where(primary.c.raw_path.in_(list(paths)))
    by_instrument: dict[str, list[int]] = {}
    with engine.connect() as conn:
        for row in conn.execute(query):
            by_instrument.setdefault(row[1], []).append(row[0])

    found: dict[str, Any] = {}
    for instrume, ids in by_instrument.items():
        for frame in select_raw(
            engine,
            settings,
            instrume=instrume,
            obstype=None,
            raw_ids=ids,
            raw_table=raw_table,
        ):
            found[frame.raw_path] = frame
    return found
