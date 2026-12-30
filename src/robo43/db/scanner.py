"""Database-backed calibration pooling: skip the headers of science frames.

:class:`robo43.calib.pool.NightScanner` reads the FITS header of every file of a
night directory, science frames included, and keeps the valid bias and flat frames.
:class:`DbNightScanner` asks the raw tables which files are science frames first:

* only files whose ``raw_path`` the database knows **and** whose ``OBSTYPE`` (stripped,
  upper-cased) is in ``skip_obstypes`` (default ``("OBJECT",)``) are skipped, without
  reading their headers;
* files unknown to the database, and files whose ``OBSTYPE`` is NULL, are read with
  ``read_meta`` exactly as the disk scanner reads them, so the pools are identical;
* files whose ``raw_path`` (literal or resolved) is in lnapgdb's ``raw_problem`` with status
  ``suspect`` or ``corrupted`` are left out of the pools without reading their headers, with a
  WARNING each; ``cleared`` rows are pooled; a missing ``raw_problem`` table excludes nothing
  (warning); a failed lookup excludes nothing and is logged;
* rows are matched on ``raw_path`` equal to ``str(path)`` or to ``str(path.resolve())``;
* if the database query fails (``SQLAlchemyError`` or :class:`robo43.exceptions.DatabaseError`),
  one WARNING is logged and from then on every file is treated as unknown, i.e. the
  scanner behaves exactly like the disk scanner.  A database problem never raises out of
  ``calib_frames``.

:func:`make_night_scanner` picks the scanner for a run: the disk scanner unless
``[db] calib_pool_from_db`` is on, and the disk scanner again when the database cannot
be opened.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from robo43.calib.pool import NightScanner
from robo43.db.query import problem_paths, raw_tables
from robo43.exceptions import DatabaseError
from robo43.io.fits_io import iter_fits_files

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings
    from robo43.instruments.profile import InstrumentProfile
    from robo43.io.meta import FrameMeta

logger = logging.getLogger(__name__)

#: Candidate paths per ``IN (...)`` query.
_CHUNK = 500

__all__ = ["DbNightScanner", "make_night_scanner"]


class DbNightScanner(NightScanner):
    """A :class:`NightScanner` that skips the headers of science frames known to lnadb."""

    def __init__(
        self,
        profile: InstrumentProfile,
        settings: Settings,
        engine: Engine,
        *,
        skip_obstypes: Iterable[str] = ("OBJECT",),
        owns_engine: bool = False,
    ) -> None:
        super().__init__(profile, settings)
        #: Files whose header was not read because the database labels them science frames.
        self.skipped_by_db: int = 0
        #: Files the database does not know (their headers are read).
        self.unknown_to_db: int = 0
        #: Files left out of the pools because lnapgdb marks them suspect or corrupted.
        self.excluded_as_problem: int = 0
        self._engine = engine
        self._owns_engine = owns_engine
        self._db_failed: bool = False
        self._problems: set[str] | None = None
        self._skip = frozenset(s.strip().upper() for s in skip_obstypes)

    def calib_frames(self, night_path: Path) -> tuple[FrameMeta, ...]:
        key = night_path.resolve()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self.scanned.append(night_path)
        paths = list(iter_fits_files([night_path], recursive=False))
        problems = self._problem_paths()
        labels = self._obstypes(paths)
        frames = []
        skipped = unknown = read = excluded = 0
        for path in paths:
            literal, resolved = str(path), str(path.resolve())
            if literal in problems or resolved in problems:
                excluded += 1
                # The run's shared set logs and counts each calibration file once.
                label = labels.get(literal, labels.get(resolved))
                if self.problem_frames is None or (
                    (label is None or label.strip().upper() not in self._skip)
                    and self.problem_frames.add(path)
                ):
                    logger.warning(
                        "calibration pool: %s skipped: raw file suspect or corrupted "
                        "(raw_problem)",
                        path,
                    )
                continue
            if literal in labels:
                label = labels[literal]
            elif resolved in labels:
                label = labels[resolved]
            else:
                label = None
                unknown += 1
            if label is not None and label.strip().upper() in self._skip:
                skipped += 1
                continue
            read += 1
            meta = self._read_calib(path)
            if meta is not None:
                frames.append(meta)
        self.skipped_by_db += skipped
        self.unknown_to_db += unknown
        self.excluded_as_problem += excluded
        logger.debug(
            "calib pool scan of %s: %d file(s), %d skipped by the database, "
            "%d excluded as suspect or corrupted, %d read",
            night_path.name, len(paths), skipped, excluded, read,
        )
        result = tuple(sorted(frames, key=lambda m: m.path.name))
        self._cache[key] = result
        return result

    def _problem_paths(self) -> set[str]:
        """``raw_path`` of the raw files lnapgdb marks suspect or corrupted; loaded once.

        The run's set (``problem_frames``) is used when the caller gave one: no second query.
        """
        if self.problem_frames is not None:
            return set(self.problem_frames.raw_paths)
        if self._db_failed:
            return set()
        if self._problems is None:
            try:
                self._problems = problem_paths(self._engine, self._settings)
            except (SQLAlchemyError, DatabaseError) as exc:
                self._db_failed = True
                logger.warning(
                    "calibration pool: cannot read raw_problem (%s); "
                    "suspect or corrupted calibration frames are NOT excluded",
                    exc,
                )
                self._problems = set()
        return self._problems

    def _obstypes(self, paths: Sequence[Path]) -> dict[str, str | None]:
        """``raw_path`` -> ``OBSTYPE`` for the paths the database knows (literal or resolved)."""
        if self._db_failed or not paths:
            return {}
        candidates = list(dict.fromkeys(
            text for path in paths for text in (str(path), str(path.resolve()))
        ))
        labels: dict[str, str | None] = {}
        try:
            primary, _ = raw_tables(self._settings.db.schema_raw)
            with self._engine.connect() as conn:
                for start in range(0, len(candidates), _CHUNK):
                    chunk = candidates[start : start + _CHUNK]
                    query = select(primary.c.raw_path, primary.c["OBSTYPE"]).where(
                        primary.c.raw_path.in_(chunk)
                    )
                    for raw_path, obstype in conn.execute(query):
                        labels[raw_path] = obstype
        except (SQLAlchemyError, DatabaseError) as exc:
            self._db_failed = True
            logger.warning(
                "calibration pool: database lookup failed (%s); reading every header from disk",
                exc,
            )
            return {}
        return labels

    def close(self) -> None:
        if self._owns_engine:
            self._engine.dispose()

    def summary(self) -> str:
        text = (
            f"{super().summary()}; {self.skipped_by_db} science header(s) skipped by the "
            f"database, {self.unknown_to_db} file(s) unknown to it, "
            f"{self.excluded_as_problem} raw file(s) skipped as suspect or corrupted"
        )
        if self._db_failed:
            text += "; database lookup FAILED, read from disk"
        return text


def make_night_scanner(profile: InstrumentProfile, settings: Settings) -> NightScanner:
    """The disk scanner, or a :class:`DbNightScanner` when ``[db] calib_pool_from_db`` is on."""
    if not settings.db.calib_pool_from_db:
        return NightScanner(profile, settings)
    try:
        from robo43.db.session import make_engine

        engine = make_engine(settings)
    except Exception as exc:
        logger.warning(
            "calibration pool: cannot open the database (%s); "
            "scanning night directories from disk",
            exc,
        )
        return NightScanner(profile, settings)
    return DbNightScanner(profile, settings, engine, owns_engine=True)
