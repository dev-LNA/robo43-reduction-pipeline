"""lnapgdb's reprocessing requests (``processed_reproc``) as a selection of raw frames.

lnapgdb queues a request when a delivered file is missing or fails its checks, and closes it
when a later manifest delivers a verified one.  robo43 only reads the table.  What a request
needs is taken from the manifests robo43 wrote for that night:

* ``frame``: the request's raw frame;
* ``sequence``: every input frame of the polarimetry sequence, or none of them;
* ``master``: the frames whose current product names the master, so that it is built again and
  no current product keeps naming the bad file.  When no manifest names it, every ``OBJECT``
  frame of the night.

A request whose file a later delivery has already replaced is waiting for lnapgdb to load that
delivery and is not processed again.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import Column, Integer, Text, select

from robo43.db.query import (
    RawFrame,
    nights_of,
    optional_table,
    problem_paths,
    select_raw,
)
from robo43.exceptions import DatabaseError
from robo43.products.manifest import MANIFEST_ARCHIVE, MANIFEST_NAME

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings

__all__ = ["KINDS", "ReprocSelection", "Request", "pending_requests", "select_reprocess"]

logger = logging.getLogger(__name__)

KINDS: tuple[str, ...] = ("frame", "master", "sequence")


@dataclass(frozen=True, slots=True)
class Request:
    """One pending row of ``processed_reproc``."""

    id: int
    kind: str
    night: str
    rawpath: str | None = None
    raw_id: int | None = None
    uuid: str | None = None

    def __str__(self) -> str:
        return f"request {self.id} ({self.kind}, night {self.night})"


@dataclass(slots=True)
class ReprocSelection:
    """What the queue asks a run to do."""

    frames: list[RawFrame] = field(default_factory=list)
    n_pending: int = 0  # requests of this instrument and these nights
    n_taken: int = 0  # requests with frames in the selection
    sequences: bool = False  # the run needs the polarimetry stage
    rebuild_masters: tuple[str, ...] = ()


def pending_requests(engine: Engine, settings: Settings, instrume: str) -> list[Request]:
    """The ``pending`` requests of ``instrume`` (or of no named instrument), oldest first."""
    schema = settings.db.schema_raw or None
    table = optional_table(
        engine,
        "processed_reproc",
        schema,
        Column("id", Integer),
        Column("kind", Text),
        Column("rawpath", Text),
        Column("raw_id", Integer),
        Column("uuid", Text),
        Column("night", Text),
        Column("instrume", Text),
        Column("requested_at", Text),
        Column("status", Text),
    )
    if table is None:
        msg = f"no processed_reproc in schema {schema}: there is no reprocessing queue there"
        raise DatabaseError(msg)
    query = (
        select(table)
        .where(table.c.status == "pending")
        .order_by(table.c.requested_at, table.c.id)
    )
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    return [
        Request(
            id=row.id,
            kind=row.kind,
            night=str(row.night).replace("-", "")[:8],
            rawpath=row.rawpath,
            raw_id=row.raw_id,
            uuid=None if row.uuid is None else str(row.uuid).lower(),
        )
        for row in rows
        if row.instrume is None or row.instrume.lower() == instrume.lower()
    ]


def _manifests(root: Path | None, night: str) -> list[dict[str, Any]]:
    """The manifests of ``night`` under the archive or an ``--outroot``, newest first."""
    if root is None:
        return []
    found = []
    for directory in (night, f"*/{night}"):  # <outroot>/<night>, <archive>/<instrument>/<night>
        for pattern in (MANIFEST_NAME, f"{MANIFEST_ARCHIVE}/*.json"):
            for path in root.glob(f"{directory}/{pattern}"):
                try:
                    found.append(json.loads(path.read_text()))
                except (OSError, ValueError) as exc:
                    logger.warning("cannot read the manifest %s: %s", path, exc)
    return sorted(found, key=lambda m: m.get("created_utc", ""), reverse=True)


def _replaced(uid: str | None, manifests: Sequence[Mapping[str, Any]]) -> bool:
    """A delivery has already replaced the version ``uid``."""
    return uid is not None and any(
        str(entry.get("uuid")).lower() == uid
        for manifest in manifests
        for entry in manifest.get("superseded") or []
    )


def _frames_using(uid: str | None, manifests: Sequence[Mapping[str, Any]]) -> list[str]:
    """``rawpath`` of the frames whose current product names the master ``uid``."""
    current: dict[str, Mapping[str, Any]] = {}
    for manifest in manifests:
        for frame in manifest.get("frames") or []:
            if frame.get("product"):
                current.setdefault(frame["rawpath"], frame.get("masters") or {})
    return [
        rawpath
        for rawpath, masters in current.items()
        if uid in {str(value).lower() for value in masters.values() if value}
    ]


def _sequence_inputs(uid: str | None, manifests: Sequence[Mapping[str, Any]]) -> set[str]:
    """``rawfile`` of every input of the sequence ``uid``."""
    for manifest in manifests:
        for sequence in manifest.get("sequences") or []:
            if uid is not None and str(sequence.get("uuid")).lower() == uid:
                return {frame["rawfile"] for frame in sequence.get("frames") or []}
    return set()


def _candidates(
    engine: Engine,
    settings: Settings,
    request: Request,
    manifests: Sequence[Mapping[str, Any]],
    query: Mapping[str, Any],
) -> tuple[list[RawFrame], int]:
    """The raw rows ``request`` needs and how many of the ones it needs are not there."""

    def rows(**criteria: Any) -> list[RawFrame]:
        return select_raw(
            engine, settings, obstype=None, exclude_problems=False, **query, **criteria
        )

    if request.kind == "frame":
        if request.rawpath is None:
            found = rows(raw_ids=[] if request.raw_id is None else [request.raw_id])
        else:
            found = rows(raw_paths=[request.rawpath])
        return found, int(not found)
    if request.kind == "sequence":
        names = _sequence_inputs(request.uuid, manifests)
        if not names:
            logger.warning("%s skipped: no manifest lists sequence %s", request, request.uuid)
            return [], 0
        found = [f for f in rows(night=request.night) if f.filename in names]
        return found, len(names - {f.filename for f in found})
    paths = _frames_using(request.uuid, manifests)
    if paths:
        found = rows(raw_paths=paths)
        return found, len(set(paths) - {f.raw_path for f in found})
    if _replaced(request.uuid, manifests):
        logger.info("%s skipped: already built again, waiting for lnapgdb to load it", request)
        return [], 0
    logger.warning(
        "%s: no manifest frame names master %s: every OBJECT frame of the night",
        request,
        request.uuid,
    )
    found = select_raw(engine, settings, night=request.night, exclude_problems=False, **query)
    return found, int(not found)


def select_reprocess(
    engine: Engine,
    settings: Settings,
    *,
    instrume: str,
    root: str | Path | None,
    night: str | None = None,
    night_range: Sequence[str] | None = None,
    obstype: str | None = None,
    object: str | None = None,
    filter: str | None = None,
    raw_ids: Sequence[int] | None = None,
    exptime_min: float | None = None,
    limit: int | None = None,
    raw_table: str | None = None,
) -> ReprocSelection:
    """The raw frames the pending requests of ``instrume`` need, ordered by ``DATE-OBS``.

    ``root`` holds the manifests (the archive, or the ``--outroot``).  The nights filter the
    requests and ``limit`` counts requests; the other criteria filter their frames, and a
    sequence that would lose an input by them is left alone.  Every skip is logged.
    """
    root = None if root is None else Path(root)
    requests = pending_requests(engine, settings, instrume)
    nights = nights_of(night, night_range)
    if nights is not None:
        requests = [r for r in requests if r.night in nights]
    result = ReprocSelection(n_pending=len(requests))
    requests = requests[:limit]
    if not requests:
        return result

    query = {"instrume": instrume, "raw_table": raw_table}
    narrow = {
        "obstype": obstype,
        "object": object,
        "filter": filter,
        "raw_ids": raw_ids,
        "exptime_min": exptime_min,
    }
    problems = problem_paths(engine, settings)
    chosen: dict[int, RawFrame] = {}
    masters: set[str] = set()
    for request in requests:
        if request.kind not in KINDS:
            logger.warning("%s skipped: unknown kind", request)
            continue
        manifests = _manifests(root, request.night)
        if request.kind != "master" and _replaced(request.uuid, manifests):
            logger.info("%s skipped: already replaced, waiting for lnapgdb to load it", request)
            continue
        found, n_missing = _candidates(engine, settings, request, manifests, query)
        if n_missing:
            logger.warning(
                "%s: %d raw frame(s) not in the %s raw tables", request, n_missing, instrume
            )
        usable = []
        for frame in found:
            if not Path(frame.raw_path).is_file():
                logger.warning("%s: raw file missing: %s", request, frame.raw_path)
            elif frame.raw_path in problems:
                logger.warning(
                    "%s: raw file suspect or corrupted (raw_problem): %s", request, frame.raw_path
                )
            else:
                usable.append(frame)
        if usable and any(value is not None for value in narrow.values()):
            matching = select_raw(
                engine,
                settings,
                raw_paths=[f.raw_path for f in usable],
                exclude_problems=False,
                **query,
                **narrow,
            )
            keep = {f.id for f in matching}
            if len(keep) < len(usable):
                logger.info(
                    "%s: %d frame(s) outside the other selectors", request, len(usable) - len(keep)
                )
            usable = [f for f in usable if f.id in keep]
        if request.kind == "sequence" and (n_missing or len(usable) < len(found)):
            logger.warning("%s skipped: not every input frame of the sequence is usable", request)
            continue
        if not usable:
            logger.warning("%s skipped: no frame left to process", request)
            continue
        logger.info("%s: %d frame(s) selected", request, len(usable))
        result.n_taken += 1
        chosen.update((f.id, f) for f in usable)
        result.sequences = result.sequences or request.kind == "sequence"
        if request.kind == "master" and request.uuid:
            masters.add(request.uuid)

    result.frames = sorted(chosen.values(), key=lambda f: (f.date_obs or "", f.id))
    result.rebuild_masters = tuple(sorted(masters))
    return result
