"""Which raw frames to process: a selection on lnadb's raw tables.

``primary_table`` holds the common header keywords as quoted upper-case columns; the
instrument child table (``INSTRUME.lower()``) holds ``FILTER`` and ``INSTMODE``.  There is no
night column: the night is the ``/YYYYMMDD/`` folder of ``raw_path``.

Which frames count as processed is read, never written, from ``processed_table`` of the raw
schema (lnapgdb fills it) and from the manifests lnapgdb has not loaded yet.  lnapgdb's
``raw_problem`` names the raw files that are not processed, ``processed_pinned`` the released
files a delivery must not delete.  robo43 writes no table.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
    exists,
    inspect,
    or_,
    select,
    true,
)

from robo43.exceptions import DatabaseError
from robo43.products.manifest import MANIFEST_ARCHIVE, MANIFEST_NAME

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings

logger = logging.getLogger(__name__)

__all__ = [
    "RAW_PARENT",
    "RawFrame",
    "delivered_frames",
    "instrument_table_name",
    "night_of",
    "nights_of",
    "optional_table",
    "parse_night",
    "pinned_uuids",
    "problem_paths",
    "raw_tables",
    "select_raw",
]

#: The lnadb joined-inheritance parent of every raw frame.
RAW_PARENT = "primary_table"
#: ``processed_table.proc_status`` values that count as "already processed".
DONE_STATUSES: tuple[str, ...] = ("reduced", "reduced_degraded")
#: ``raw_problem.status`` values of a raw file that is not processed (``cleared`` ones are).
PROBLEM_STATUSES: tuple[str, ...] = ("suspect", "corrupted")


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


def nights_of(night: str | None, night_range: Sequence[str] | None) -> set[str] | None:
    """The nights ``--night`` / ``--night-range`` allow; None: any night."""
    if night is None and night_range is None:
        return None
    nights: set[str] = set()
    if night is not None:
        nights = {parse_night(night)}
    if night_range is not None:
        in_range = set(_nights_between(*night_range))
        nights = nights & in_range if night is not None else in_range
    return nights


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


def optional_table(
    engine: Engine, name: str, schema: str | None, *columns: Column
) -> Table | None:
    """A table lnapgdb may not have created yet: None when it is not there."""
    if not inspect(engine).has_table(name, schema=schema):
        return None
    return Table(name, MetaData(), *columns, schema=schema)


def delivered_frames(
    engine: Engine, settings: Settings, outroot: str | Path, config_hash: str
) -> tuple[set[str], set[tuple[str | None, str]]]:
    """Frames delivered but not loaded: their raw paths and ``(night, rawfile)`` pairs.

    Taken from the ``ok`` / ``degraded`` entries of every manifest (current and replaced) of
    the nights under ``outroot`` made with ``config_hash``. A manifest that ``processed_load``
    records as loaded is skipped: ``processed_table`` speaks for its frames.
    """
    loads = optional_table(
        engine, "processed_load", settings.db.schema_raw or None,
        Column("manifest_uuid", Text), Column("status", Text),
    )
    loaded: set[str] = set()
    if loads is not None:
        with engine.connect() as conn:
            query = select(loads.c.manifest_uuid).where(loads.c.status == "loaded")
            loaded = {str(row[0]) for row in conn.execute(query)}

    paths: set[str] = set()
    names: set[tuple[str | None, str]] = set()
    root = Path(outroot)
    # The archive of delivered nights is one level deeper: <archive_root>/<instrument>/<night>.
    archive = settings.delivery.archive_root
    night = "*/*" if archive is not None and root == archive else "*"
    found = [
        *root.glob(f"{night}/{MANIFEST_NAME}"),
        *root.glob(f"{night}/{MANIFEST_ARCHIVE}/*.json"),
    ]
    for path in sorted(found):
        try:
            manifest = json.loads(path.read_text())
            if (
                manifest["pipeline"]["config_hash"] != config_hash
                or manifest["manifest_uuid"] in loaded
            ):
                continue
            for frame in manifest["frames"]:
                if frame["status"] in ("ok", "degraded"):
                    paths.add(os.path.abspath(frame["rawpath"]))  # noqa: PTH100
                    names.add((manifest["night"], frame["rawfile"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("cannot read the manifest %s: %s", path, exc)
    return paths, names


def problem_paths(engine: Engine, settings: Settings) -> set[str]:
    """``raw_path`` of the raw files lnapgdb holds to be suspect or corrupted."""
    schema = settings.db.schema_raw or None
    table = optional_table(
        engine, "raw_problem", schema, Column("raw_path", Text), Column("status", Text)
    )
    if table is None:
        logger.warning(
            "no raw_problem in schema %s: no raw frame is excluded as corrupted", schema
        )
        return set()
    query = select(table.c.raw_path).where(table.c.status.in_(PROBLEM_STATUSES))
    with engine.connect() as conn:
        return {str(row[0]) for row in conn.execute(query)}


def pinned_uuids(settings: Settings, schemas: Sequence[str]) -> set[str]:
    """Every uuid in ``processed_pinned`` of ``schemas``: the files of any release, lower case.

    Raises when the view of any of them cannot be read, so that the caller deletes nothing.
    """
    from robo43.db.session import make_engine

    engine = make_engine(settings)
    found: set[str] = set()
    try:
        for schema in schemas:
            view = Table(
                "processed_pinned",
                MetaData(),
                Column("produuid", Text),
                Column("cat_uuid", Text),
                schema=schema or None,
            )
            with engine.connect() as conn:
                for row in conn.execute(select(view.c.produuid, view.c.cat_uuid)):
                    found.update(str(value).lower() for value in row if value is not None)
    finally:
        engine.dispose()
    return found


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
    raw_paths: Sequence[str] | None = None,
    exptime_min: float | None = None,
    unprocessed_config_hash: str | None = None,
    limit: int | None = None,
    raw_table: str | None = None,
    outroot: str | Path | None = None,
    exclude_problems: bool = True,
) -> list[RawFrame]:
    """Raw frames of ``instrume`` matching every given criterion, ordered by ``DATE-OBS``.

    ``unprocessed_config_hash`` drops frames that already have a current ``processed_table`` row
    (raw schema; a missing table means none) with that hash and a status of ``reduced`` /
    ``reduced_degraded``, and with ``outroot`` those of :func:`delivered_frames`.  Frames
    without a ``raw_path`` cannot be processed and are never returned, and with
    ``exclude_problems`` neither are those of :func:`problem_paths`.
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

    nights = nights_of(night, night_range)
    if nights is not None:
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
    if raw_paths is not None:
        query = query.where(p.c.raw_path.in_(list(raw_paths)))
    if exptime_min is not None:
        query = query.where(p.c["EXPTIME"] >= exptime_min)
    if unprocessed_config_hash is not None:
        schema = settings.db.schema_raw or None
        done = optional_table(
            engine, "processed_table", schema,
            Column("raw_id", Integer), Column("config_hash", Text),
            Column("proc_status", Text), Column("is_current", Boolean),
        )
        if done is None:
            logger.warning(
                "no processed_table in schema %s: no frame counts as processed there", schema
            )
        else:
            query = query.where(
                ~exists()
                .where(
                    done.c.raw_id == p.c.id,
                    done.c.config_hash == unprocessed_config_hash,
                    done.c.is_current.is_(true()),
                    done.c.proc_status.in_(DONE_STATUSES),
                )
                .correlate(p)
            )

    with engine.connect() as conn:
        frames = [RawFrame(**row._asdict()) for row in conn.execute(query)]
    if nights:
        # The LIKE above is only a prefilter: the night is the folder the file sits in.
        frames = [f for f in frames if _folder_night(f.raw_path) in nights]
    if unprocessed_config_hash is not None and outroot is not None:
        paths, names = delivered_frames(engine, settings, outroot, unprocessed_config_hash)
        frames = [
            f
            for f in frames
            if os.path.abspath(f.raw_path) not in paths  # noqa: PTH100
            and (f.night, f.filename) not in names
        ]
    if exclude_problems:
        bad = problem_paths(engine, settings)
        n_before = len(frames)
        frames = [f for f in frames if f.raw_path not in bad]
        if len(frames) < n_before:
            logger.warning(
                "%d frame(s) skipped: raw file suspect or corrupted (raw_problem)",
                n_before - len(frames),
            )
    return frames[:limit] if limit is not None else frames
