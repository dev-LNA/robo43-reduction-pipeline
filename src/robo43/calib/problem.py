"""Raw calibration frames lnapgdb marks ``suspect`` or ``corrupted`` never enter a master.

``robo43 reduce`` loads ``raw_problem`` once (:func:`load_problem_frames`) and applies the
result wherever a calibration frame comes from: its own inputs, the previous-night fallback
and the calibration pools.  Importable without the ``[db]`` extra.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from robo43.exceptions import DatabaseError

if TYPE_CHECKING:
    from robo43.config import Settings
    from robo43.io.meta import FrameMeta

logger = logging.getLogger(__name__)

__all__ = ["ProblemFrames", "load_problem_frames"]

_CALIB_TYPES = ("bias", "dark", "flat")


class ProblemFrames:
    """The problem raw paths of one run, and the frames skipped because of them."""

    def __init__(self, raw_paths: Iterable[str] = ()) -> None:
        self.raw_paths: frozenset[str] = frozenset(raw_paths)
        #: Resolved paths of the files already logged as skipped.
        self.skipped: set[str] = set()

    def matches(self, path: str | Path) -> bool:
        """Whether ``path``, as given or resolved, is a problem raw file."""
        if not self.raw_paths:
            return False
        return str(path) in self.raw_paths or str(Path(path).resolve()) in self.raw_paths

    def add(self, path: str | Path) -> bool:
        """Count ``path`` as skipped; False when it already was."""
        key = str(Path(path).resolve())
        if key in self.skipped:
            return False
        self.skipped.add(key)
        return True

    def excludes(self, path: str | Path) -> bool:
        """For a calibration frame: True when it must not be used (logged once per file)."""
        if not self.matches(path):
            return False
        if self.add(path):
            logger.warning(
                "calibration frame %s skipped: raw file suspect or corrupted (raw_problem)",
                path,
            )
        return True

    def drop(self, metas: Sequence[FrameMeta]) -> list[FrameMeta]:
        """``metas`` without the problem bias, dark and flat frames."""
        return [
            m for m in metas if m.frame_type not in _CALIB_TYPES or not self.excludes(m.path)
        ]

    def log_summary(self) -> None:
        if self.skipped:
            logger.info(
                "%d calibration frame(s) skipped: raw file suspect or corrupted (raw_problem)",
                len(self.skipped),
            )


def load_problem_frames(settings: Settings) -> ProblemFrames:
    """Read ``raw_problem`` when a database is configured.  Never raises for a database problem:
    without a database, the ``[db]`` extra or a readable table, nothing is excluded."""
    db = settings.db
    if db is None or not (os.environ.get("ROBO43_DB_URL") or db.url):
        logger.info("no database configured: raw_problem was not checked")
        return ProblemFrames()
    try:
        from sqlalchemy.exc import SQLAlchemyError

        from robo43.db.query import problem_paths
        from robo43.db.session import make_engine
    except ImportError:
        logger.info("the [db] extra is not installed: raw_problem was not checked")
        return ProblemFrames()
    try:
        engine = make_engine(settings)
        try:
            return ProblemFrames(problem_paths(engine, settings))
        finally:
            engine.dispose()
    except (SQLAlchemyError, DatabaseError, ImportError) as exc:
        logger.warning(
            "cannot read raw_problem (%s); suspect or corrupted calibration frames "
            "are NOT excluded",
            exc,
        )
        return ProblemFrames()
