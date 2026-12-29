"""``robo43 db run``: select, process night by night with the normal CLI, write manifests.

The stages are subprocesses of ``python -m robo43.cli.main``, so the database path and the file
path run the same code.  Each night ``N`` goes to ``OUT = ROOT/N`` with masters in
``OUT/calib`` and one log per stage in ``OUT/logs``.  Nothing is written to the database:
``OUT/manifest.json`` (``docs/CONTRACT_lnapgdb.md``) is what lnapgdb loads, through
``db.loader_command`` when that is set.  ``start_run``/``finish_run`` serve ``db ingest``.

With ``delivery.archive_root`` set, ``ROOT`` is ``<delivery.staging_root>/<instrument>`` and a
night whose stages reached photometry or polarimetry is delivered to the archive
(:mod:`robo43.products.delivery`); only the delivered manifest goes to the loader.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import update

import robo43
from robo43.cli.reduce import proc_filename
from robo43.db.ingest import STATUS_CSV, IngestSummary, read_status_csv, settings_provenance
from robo43.db.models import build_metadata, reduced_tables
from robo43.exceptions import ConfigError, DatabaseError, DeliveryRefused
from robo43.instruments.profile import resolve_profile
from robo43.products.delivery import SCIENCE_STAGES, deliver_night, delivery_enabled
from robo43.products.manifest import MANIFEST_NAME, archive_manifest, build_manifest

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings
    from robo43.db.query import RawFrame

__all__ = [
    "STAGES",
    "RunResult",
    "call_loader",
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
#: The status tables a stage makes stale: a reduction invalidates those of the later stages.
_STALE_TABLES: dict[str, tuple[str, ...]] = {
    "reduce": (
        STATUS_CSV,
        "astrometry_status.csv",
        "photometry_status.csv",
        "polarimetry_status.csv",
    ),
    "astrometry": ("astrometry_status.csv",),
    "photometry": ("photometry_status.csv",),
    "polarimetry": ("polarimetry_status.csv",),
}


@dataclass(slots=True)
class RunResult:
    status: str
    n_selected: int
    n_ok: int = 0
    n_degraded: int = 0
    n_failed: int = 0
    manifests: tuple[Path, ...] = ()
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


def _set_aside(path: Path) -> None:
    """Keep an earlier run's file as ``<name>.prev`` so it is never read as this run's."""
    if path.exists():
        path.replace(path.with_name(f"{path.name}.prev"))


def _reduced(outdir: Path, frames: Sequence[RawFrame]) -> list[RawFrame]:
    """The frames this reduction wrote a product for (all of them without a status table)."""
    rows = read_status_csv(outdir)
    if not rows:
        return list(frames)
    done = {os.path.abspath(row["path"]) for row in rows if row.get("product_path")}  # noqa: PTH100
    return [f for f in frames if os.path.abspath(f.raw_path) in done]  # noqa: PTH100


def _process_night(
    outdir: Path,
    frames: Sequence[RawFrame],
    *,
    stages: Sequence[str],
    common: Sequence[str],
    rms_max: float | None,
) -> list[str]:
    """Run the stages of one night; return the errors."""
    errors: list[str] = []
    outdir.mkdir(parents=True, exist_ok=True)
    # The batch is incomplete until its manifest is written again.
    archive_manifest(outdir)
    _set_aside(outdir / MANIFEST_NAME)
    for name in {name for stage in stages for name in _STALE_TABLES[stage]}:
        _set_aside(outdir / name)
    todo = list(frames)
    for stage in stages:
        command = _stage_command(
            stage, outdir, todo, common=common, rms_max=rms_max, existing_only=True
        )
        if command is None:
            logger.warning("night %s: no product for stage %s", outdir.name, stage)
            continue
        log = outdir / "logs" / f"{stage}.log"
        logger.info("night %s: running %s on %d frame(s)", outdir.name, stage, len(todo))
        returncode = _run_stage(command, log)
        if returncode != 0:
            errors.append(f"night {outdir.name}: {stage} exited {returncode} (see {log})")
            logger.error("%s", errors[-1])
            break
        if stage == "reduce":
            # A frame whose reduction failed keeps its old product exactly as it was.
            todo = _reduced(outdir, todo)
    return errors


def call_loader(command: str, manifest: Path) -> int | None:
    """``<command> <manifest>``; the exit code (None: no command, or it did not start)."""
    if not command.strip():
        return None
    try:
        done = subprocess.run([*shlex.split(command), str(manifest)], check=False)
    except (OSError, ValueError) as exc:
        logger.error("cannot run the loader %r on %s: %s", command, manifest, exc)
        return None
    level = logging.INFO if done.returncode == 0 else logging.ERROR
    logger.log(level, "loader exited %d for %s", done.returncode, manifest)
    return done.returncode


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_delivered(
    settings: Settings,
    root: Path,
    groups: Mapping[str, Sequence[RawFrame]],
    stages: Sequence[str],
    *,
    clobber: bool,
) -> None:
    """Refuse to silently replace a delivered frame, or to re-run one without ``reduce``."""
    archive = settings.delivery.archive_root / root.name
    delivered = [
        (night, f.raw_path)
        for night, group in groups.items()
        for f in group
        if (archive / night / f"{proc_filename(f.raw_path)}.fz").is_file()
    ]
    if "reduce" not in stages:
        unstaged = [
            raw for night, raw in delivered if not (root / night / proc_filename(raw)).is_file()
        ]
        if unstaged:
            msg = (
                f"{len(unstaged)} frame(s) are delivered (first: {unstaged[0]}): a re-run "
                "starts from the raw frame, include reduce in --stages"
            )
            raise DatabaseError(msg)
    elif delivered and not clobber:
        msg = (
            f"{len(delivered)} frame(s) are already delivered (first: {delivered[0][1]}); use "
            "--clobber to replace them (the delivered files are deleted)"
        )
        raise DatabaseError(msg)


def execute_run(
    settings: Settings,
    frames: Sequence[RawFrame],
    *,
    outroot: str | Path,
    stages: Sequence[str],
    instrument: str,
    common: Sequence[str] = (),
    rms_max: float | None = None,
    clobber: bool = False,
    command: str | None = None,
    allow_unfrozen: bool = False,
    force_replace: bool = False,
) -> RunResult:
    """Process ``frames`` night by night and write each night's ``manifest.json``.

    Without ``clobber`` a run that would reduce onto existing products is refused before
    anything is written: ``reduce`` could not replace them, and the frames would be reported
    as failed.  With delivery on, the same holds for a frame already in the archive (delivering
    the new version deletes the old one), and a delivered frame can only be re-run from raw.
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
                "--clobber, another --outroot, or 'robo43 manifest' to describe them"
            )
            raise DatabaseError(msg)
    if delivery_enabled(settings):
        _check_delivered(settings, root, groups, stages, clobber=clobber)

    profile_version = resolve_profile(name=instrument).version
    result = RunResult(status="done", n_selected=len(frames))
    errors: list[str] = []
    for night, group in groups.items():
        outdir = root / night
        started = _utc_now()
        night_errors = _process_night(
            outdir, group, stages=stages, common=common, rms_max=rms_max
        )
        errors.extend(night_errors)
        run_info = {
            "source_schema": settings.db.schema_raw or None,
            "started_utc": started,
            "finished_utc": _utc_now(),
            "host": socket.gethostname(),
            "stages": list(stages),
            "command": command,
            "config_hash": settings.config_hash(),
            "instrument_profile": instrument,
            "profile_version": profile_version,
            "night": None if night == UNKNOWN_NIGHT else night,
            "instrume": group[0].instrume,
            "telescop": group[0].telescop,
        }
        expected = [
            {"rawpath": f.raw_path, "rawfile": f.filename, "instmode": f.instmode}
            for f in group
        ]
        try:
            manifest = build_manifest(outdir, run_info=run_info, expected=expected)
            entries = json.loads(manifest.read_text())["frames"]
        except Exception as exc:
            logger.exception("night %s: cannot write the manifest", night)
            errors.append(f"night {night}: manifest not written: {exc}")
            result.n_failed += len(group)
            continue
        statuses = [entry["status"] for entry in entries]
        result.n_ok += statuses.count("ok")
        result.n_degraded += statuses.count("degraded")
        result.n_failed += statuses.count("failed")
        if delivery_enabled(settings):
            complete = not night_errors and any(s in SCIENCE_STAGES for s in stages)
            if not complete:
                logger.warning("night %s: not delivered, the files stay in %s", night, outdir)
                result.manifests += (manifest,)
                continue
            try:
                manifest = deliver_night(
                    outdir,
                    settings,
                    instrument=instrument,
                    allow_unfrozen=allow_unfrozen,
                    force_replace=force_replace,
                )
            except DeliveryRefused as exc:
                errors.append(str(exc))
                if exc.manifest is None:
                    result.manifests += (manifest,)
                    continue
                manifest = exc.manifest  # the rest was delivered: load it
            except Exception as exc:
                logger.exception("night %s: not delivered", night)
                errors.append(f"night {night}: not delivered: {exc}")
                result.manifests += (manifest,)
                continue
        result.manifests += (manifest,)
        call_loader(settings.db.loader_command, manifest)

    if errors:
        result.status, result.error = "failed", "; ".join(errors)
    return result
