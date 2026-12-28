"""``robo43 db run``: select, process night by night with the normal CLI, ingest.

The stages are subprocesses of ``python -m robo43.cli.main``, so the database path and the file
path run the same code.  Each night ``N`` goes to ``OUT = ROOT/N`` with masters in
``OUT/calib`` and one log per stage in ``OUT/logs``.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import update

import robo43
from robo43.cli.reduce import proc_filename
from robo43.db.ingest import STATUS_CSV, IngestSummary, ingest_outdir, settings_provenance
from robo43.db.models import build_metadata, reduced_tables
from robo43.exceptions import ConfigError, DatabaseError

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings
    from robo43.db.query import RawFrame

__all__ = [
    "STAGES",
    "RunResult",
    "execute_run",
    "finish_run",
    "group_by_night",
    "parse_stages",
    "plan_commands",
    "start_run",
]

logger = logging.getLogger(__name__)

STAGES: tuple[str, ...] = ("reduce", "astrometry", "photometry", "polarimetry")
UNKNOWN_NIGHT = "unknown"


@dataclass(slots=True)
class RunResult:
    run_id: int
    status: str
    n_selected: int
    summary: IngestSummary
    error: str | None = None


def parse_stages(text: str) -> tuple[str, ...]:
    """``'reduce,photometry'`` -> the named stages, in pipeline order."""
    names = {s.strip() for s in text.split(",") if s.strip()}
    unknown = names - set(STAGES)
    if unknown or not names:
        msg = f"--stages takes a comma-separated subset of {','.join(STAGES)}, not {text!r}"
        raise ConfigError(msg)
    return tuple(s for s in STAGES if s in names)


def group_by_night(frames: Sequence[RawFrame]) -> dict[str, list[RawFrame]]:
    groups: dict[str, list[RawFrame]] = {}
    for frame in frames:
        groups.setdefault(frame.night or UNKNOWN_NIGHT, []).append(frame)
    return dict(sorted(groups.items()))


def _stage_command(
    stage: str,
    outdir: Path,
    frames: Sequence[RawFrame],
    *,
    common: Sequence[str],
    rms_max: float | None,
    existing_only: bool,
) -> list[str] | None:
    """The command line of one stage, or ``None`` when it has nothing to work on."""
    command = [sys.executable, "-m", "robo43.cli.main", stage, *common]
    if stage == "reduce":
        command += ["--outdir", str(outdir), "--calibdir", str(outdir / "calib")]
        return command + [f.raw_path for f in frames]
    products = [outdir / proc_filename(f.raw_path) for f in frames]
    if existing_only:
        products = [p for p in products if p.is_file()]
    if not products:
        return None
    if stage == "polarimetry":
        # Writes new files under <outdir>/polarimetry/; the products stay as they are.
        return [*command, "--outdir", str(outdir), *map(str, products)]
    command.append("--in-place")
    if stage == "astrometry" and rms_max is not None:
        command += ["--rms-max", str(rms_max)]
    return command + [str(p) for p in products]


def plan_commands(
    frames: Sequence[RawFrame],
    outroot: str | Path,
    stages: Sequence[str],
    *,
    common: Sequence[str] = (),
    rms_max: float | None = None,
) -> list[tuple[str, str, list[str]]]:
    """``(night, stage, command)`` for every stage of a run (writes nothing)."""
    root = Path(outroot).resolve()
    plan = []
    for night, group in group_by_night(frames).items():
        for stage in stages:
            command = _stage_command(
                stage,
                root / night,
                group,
                common=common,
                rms_max=rms_max,
                existing_only=False,
            )
            plan.append((night, stage, command))
    return plan


def _child_env() -> dict[str, str]:
    """The environment of a stage, importing the same ``robo43`` as this process."""
    env = dict(os.environ)
    package_root = Path(robo43.__file__).resolve().parents[1]
    if "site-packages" not in package_root.parts:
        previous = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{package_root}{os.pathsep}{previous}" if previous else str(package_root)
        )
    return env


def _run_stage(command: Sequence[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        done = subprocess.run(
            list(command), stdout=handle, stderr=subprocess.STDOUT, env=_child_env(), check=False
        )
    return done.returncode


def start_run(
    engine: Engine,
    settings: Settings,
    *,
    instrument: str,
    stages: Sequence[str],
    selection: Mapping[str, Any],
    n_selected: int,
    outdir: str | Path,
) -> int:
    """Insert a ``processing_run`` row with status ``running``; return its id."""
    md = build_metadata(settings.db.schema_reduced, settings.db.schema_raw)
    run = reduced_tables(md)["processing_run"]
    values = {
        **settings_provenance(settings),
        "instrument": instrument,
        "stages": ",".join(stages),
        "selection": dict(selection),
        "n_selected": n_selected,
        "outdir": str(outdir),
        "host": socket.gethostname(),
        "status": "running",
        "started_at": datetime.now(UTC),
    }
    with engine.begin() as conn:
        return conn.execute(run.insert().values(**values)).inserted_primary_key[0]


def finish_run(
    engine: Engine,
    settings: Settings,
    run_id: int,
    *,
    status: str,
    n_selected: int,
    summary: IngestSummary,
    wall_s: float,
    error: str | None = None,
) -> None:
    """Record the outcome and the counts on the run row."""
    md = build_metadata(settings.db.schema_reduced, settings.db.schema_raw)
    run = reduced_tables(md)["processing_run"]
    with engine.begin() as conn:
        conn.execute(
            update(run)
            .where(run.c.id == run_id)
            .values(
                status=status,
                n_ok=summary.n_ok,
                n_degraded=summary.n_degraded,
                n_failed=max(0, n_selected - summary.n_ok - summary.n_degraded),
                finished_at=datetime.now(UTC),
                wall_s=wall_s,
                error=error,
            )
        )


def _process_night(
    engine: Engine,
    settings: Settings,
    outdir: Path,
    frames: Sequence[RawFrame],
    *,
    stages: Sequence[str],
    common: Sequence[str],
    rms_max: float | None,
    run_id: int,
    raw_table: str | None,
) -> tuple[IngestSummary, list[str]]:
    errors: list[str] = []
    outdir.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        command = _stage_command(
            stage, outdir, frames, common=common, rms_max=rms_max, existing_only=True
        )
        if command is None:
            logger.warning("night %s: no product for stage %s", outdir.name, stage)
            continue
        status_csv = outdir / STATUS_CSV
        if stage == "reduce" and status_csv.exists():
            # Never ingest the table of an earlier run as if it were this one's.
            status_csv.replace(outdir / f"{STATUS_CSV}.prev")
        log = outdir / "logs" / f"{stage}.log"
        logger.info("night %s: running %s on %d frame(s)", outdir.name, stage, len(frames))
        returncode = _run_stage(command, log)
        if returncode != 0:
            errors.append(f"night {outdir.name}: {stage} exited {returncode} (see {log})")
            logger.error("%s", errors[-1])
            if stage == "reduce":
                return IngestSummary(), errors
            break
    summary = ingest_outdir(
        engine, settings, outdir, frames=frames, run_id=run_id, raw_table=raw_table
    )
    return summary, errors


def execute_run(
    engine: Engine,
    settings: Settings,
    frames: Sequence[RawFrame],
    *,
    outroot: str | Path,
    stages: Sequence[str],
    instrument: str,
    selection: Mapping[str, Any],
    common: Sequence[str] = (),
    rms_max: float | None = None,
    clobber: bool = False,
    raw_table: str | None = None,
) -> RunResult:
    """Process ``frames`` and ingest the results under one ``processing_run`` row.

    Without ``clobber`` a run that would reduce onto existing products is refused before
    anything is written: ``reduce`` could not replace them, and the frames would be recorded
    as failed over their good rows.
    """
    root = Path(outroot).resolve()
    groups = group_by_night(frames)
    if "reduce" in stages and not clobber:
        existing = [
            path
            for night, group in groups.items()
            for f in group
            if (path := root / night / proc_filename(f.raw_path)).exists()
        ]
        if existing:
            msg = (
                f"{len(existing)} product(s) already exist (first: {existing[0]}); use "
                "--clobber, another --outroot, or 'robo43 db ingest' to register them"
            )
            raise DatabaseError(msg)

    start = time.monotonic()
    run_id = start_run(
        engine,
        settings,
        instrument=instrument,
        stages=stages,
        selection=selection,
        n_selected=len(frames),
        outdir=root,
    )
    summary = IngestSummary()
    errors: list[str] = []
    try:
        for night, group in groups.items():
            night_summary, night_errors = _process_night(
                engine,
                settings,
                root / night,
                group,
                stages=stages,
                common=common,
                rms_max=rms_max,
                run_id=run_id,
                raw_table=raw_table,
            )
            summary.add(night_summary)
            errors.extend(night_errors)
    except BaseException as exc:
        finish_run(
            engine,
            settings,
            run_id,
            status="failed",
            n_selected=len(frames),
            summary=summary,
            wall_s=time.monotonic() - start,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    status = "failed" if errors else "done"
    error = "; ".join(errors) or None
    finish_run(
        engine,
        settings,
        run_id,
        status=status,
        n_selected=len(frames),
        summary=summary,
        wall_s=time.monotonic() - start,
        error=error,
    )
    return RunResult(run_id, status, len(frames), summary, error)
