"""``robo43 db`` -- the database-driven front end.

``db init`` creates the processed-data tables, ``db list`` shows which raw frames a selection
picks, ``db run`` processes them with the normal stages and writes each night's manifest for
lnapgdb to load, ``db ingest`` records existing products in robo43's own tables.  SQLAlchemy
is imported only when an action runs, so this module is safe to import without the ``[db]``
extra.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robo43.cli.common import add_common_arguments, configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.db.session import make_engine, require_sqlalchemy
from robo43.exceptions import ConfigError, DatabaseError, DeliveryError
from robo43.instruments.profile import resolve_profile
from robo43.products.delivery import SCIENCE_STAGES, code_problems, delivery_enabled

if TYPE_CHECKING:
    from robo43.config import Settings
    from robo43.db.query import RawFrame

__all__ = ["SUBCOMMAND"]

_LIST_COLUMNS = ("id", "night", "object", "filter", "exptime", "date_obs", "raw_path")


def _add_action(
    actions: Any, name: str, help_text: str, handler: Any
) -> argparse.ArgumentParser:
    parser = actions.add_parser(name, help=help_text, description=help_text)
    add_common_arguments(parser)
    # The common flags may also come before the action (`db --np 4 run`): an action-level
    # default must not overwrite them.
    for action in parser._actions:
        if action.dest != "help":
            action.default = argparse.SUPPRESS
    parser.add_argument("--schema", default=None, help="schema of both raw and new tables")
    parser.add_argument("--raw-schema", default=None, help="schema of the raw tables")
    parser.add_argument("--reduced-schema", default=None, help="schema of the new tables")
    parser.set_defaults(_db_handler=handler)
    return parser


def _add_selection(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("selection")
    group.add_argument("--instrume", required=True, help="raw INSTRUME, e.g. SPLUSINST")
    group.add_argument("--night", default=None, help="YYYYMMDD or YYYY-MM-DD")
    group.add_argument("--night-range", nargs=2, default=None, metavar=("FIRST", "LAST"))
    group.add_argument("--obstype", default="OBJECT", help="raw OBSTYPE (default: OBJECT)")
    group.add_argument("--object", dest="object_", default=None)
    group.add_argument("--filter", dest="filter_", default=None)
    group.add_argument("--raw-id", type=int, action="append", default=None, help="repeatable")
    group.add_argument("--exptime-min", type=float, default=None, help="seconds")
    group.add_argument(
        "--unprocessed",
        action="store_true",
        help="only frames not yet reduced with the current configuration: neither in "
        "processed_table nor (db run) in an unloaded manifest under --outroot",
    )
    group.add_argument("--limit", type=int, default=None)
    group.add_argument(
        "--raw-table", default=None, help="instrument table (default: INSTRUME in lower case)"
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(
        dest="action", required=True, metavar="{init,list,run,ingest}"
    )

    _add_action(actions, "init", "Create the processed-data tables.", _init)

    listing = _add_action(actions, "list", "Show the raw frames a selection picks.", _list)
    _add_selection(listing)
    listing.add_argument("--csv", default=None, help="write the selection to this file")

    run = _add_action(actions, "run", "Process a selection, write its manifests.", _process)
    _add_selection(run)
    run.add_argument(
        "--outroot",
        default=None,
        help="one sub-directory per night is made here (required unless delivery.archive_root "
        "is set: then <delivery.staging_root>/<instrument>)",
    )
    run.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="deliver with uncommitted or unpushed code (tests only; manifest 'frozen': false)",
    )
    run.add_argument(
        "--force-replace",
        action="store_true",
        help="deliver over a product also when the new version lost calibration or astrometry",
    )
    run.add_argument("--stages", default="reduce,astrometry,photometry")
    run.add_argument("--rms-max", type=float, default=None, help="passed to astrometry")

    ingest = _add_action(actions, "ingest", "Record existing products (idempotent).", _ingest)
    ingest.add_argument("outdir", help="a night's output directory, or an --outroot")
    ingest.add_argument("--run-id", type=int, default=None, help="attach to this run")
    ingest.add_argument("--raw-table", default=None, help="instrument table")


def _with_schemas(settings: Settings, args: argparse.Namespace) -> Settings:
    changes: dict[str, str] = {}
    for key, flag in (("schema_raw", args.raw_schema), ("schema_reduced", args.reduced_schema)):
        value = flag or args.schema
        if value:
            changes[key] = value
    if not changes:
        return settings
    return settings.replace(db=dataclasses.replace(settings.db, **changes))


def _selection(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    """The query parameters, as given to ``select_raw``."""
    return {
        "instrume": args.instrume,
        "night": args.night,
        "night_range": list(args.night_range) if args.night_range else None,
        "obstype": args.obstype,
        "object": args.object_,
        "filter": args.filter_,
        "raw_ids": args.raw_id,
        "exptime_min": args.exptime_min,
        "unprocessed_config_hash": settings.config_hash() if args.unprocessed else None,
        "limit": args.limit,
        "raw_table": args.raw_table,
        "outroot": getattr(args, "outroot", None),
    }


def _print_frames(frames: Sequence[RawFrame]) -> None:
    print("  ".join(_LIST_COLUMNS))
    for frame in frames:
        print("  ".join(str(getattr(frame, name)) for name in _LIST_COLUMNS))
    print(f"{len(frames)} frame(s) selected")


def _profile_name(instrument: str | None, frames: Sequence[RawFrame]) -> str:
    """``--instrument``, else the profile matching the raw ``INSTRUME``/``TELESCOP``."""
    if instrument:
        return instrument
    first = frames[0]
    header = {
        key: value
        for key, value in (("INSTRUME", first.instrume), ("TELESCOP", first.telescop))
        if value
    }
    profile = resolve_profile(header=header)
    if profile.name == "generic":
        msg = f"no instrument profile matches {header}; give --instrument"
        raise DatabaseError(msg)
    return profile.name


def _stage_flags(args: argparse.Namespace, instrument: str, settings: Settings) -> list[str]:
    """The common flags handed on to every stage."""
    flags: list[str] = []
    for name in ("config", "overrides", "loglevel", "diagnostics", "np"):
        value = getattr(args, name, None)
        if value is not None:
            flags += [f"--{name}", str(value)]
    # The stages read the same raw tables as this run, and pool calibrations from them;
    # the user's own --set items come after and win.
    flags += ["--set", f"db.schema_raw={settings.db.schema_raw}",
              "--set", f"db.schema_reduced={settings.db.schema_reduced}",
              "--set", "db.calib_pool_from_db=true"]
    for item in args.set or []:
        flags += ["--set", item]
    for name in ("verbose", "strict", "permissive", "assume_profile_defaults", "clobber"):
        if getattr(args, name, False):
            flags.append("--" + name.replace("_", "-"))
    return [*flags, "--instrument", instrument]


def _check_outroot(args: argparse.Namespace, settings: Settings) -> None:
    """``--outroot`` without delivery; with it the staging area, and no per-run astrometry."""
    if not delivery_enabled(settings):
        if args.outroot is None:
            msg = "--outroot is required (or set delivery.archive_root)"
            raise ConfigError(msg)
        return
    if args.outroot is not None:
        msg = "delivery.archive_root is set: the run works in delivery.staging_root, drop --outroot"
        raise ConfigError(msg)
    if args.rms_max is not None:
        msg = (
            "--rms-max is not in PIPECFG: for a delivery use "
            "--set astrometry.rms_max_arcsec=VALUE"
        )
        raise ConfigError(msg)


def _init(args: argparse.Namespace, settings: Settings) -> int:
    from robo43.db.models import create_tables

    if args.dry_run:
        for statement in create_tables(None, settings, dry_run=True):
            print(f"{statement};\n")
        return 0
    engine = make_engine(settings)
    try:
        names = create_tables(engine, settings)
    finally:
        engine.dispose()
    print("tables present: " + ", ".join(names))
    return 0


def _list(args: argparse.Namespace, settings: Settings) -> int:
    from robo43.db.query import select_raw

    engine = make_engine(settings)
    try:
        frames = select_raw(engine, settings, **_selection(args, settings))
    finally:
        engine.dispose()
    if args.csv:
        with Path(args.csv).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(_LIST_COLUMNS)
            writer.writerows([getattr(f, n) for n in _LIST_COLUMNS] for f in frames)
        print(f"wrote {len(frames)} frame(s) to {args.csv}")
    else:
        _print_frames(frames)
    return 0


def _process(args: argparse.Namespace, settings: Settings) -> int:
    from robo43.db.query import select_raw
    from robo43.db.run import execute_run, parse_stages, plan_commands

    stages = parse_stages(args.stages)
    delivering = delivery_enabled(settings)
    _check_outroot(args, settings)
    selection = _selection(args, settings)
    if delivering:
        selection["outroot"] = settings.delivery.archive_root
    engine = make_engine(settings)
    try:
        frames = select_raw(engine, settings, **selection)
        _print_frames(frames)
        if not frames:
            return 0
        instrument = _profile_name(args.instrument, frames)
        common = _stage_flags(args, instrument, settings)
        outroot = args.outroot
        if delivering:
            outroot = settings.delivery.staging_root / resolve_profile(name=instrument).name
        if args.dry_run:
            for night, stage, command in plan_commands(
                frames, outroot, stages, common=common, rms_max=args.rms_max
            ):
                print(f"[{night} {stage}] {shlex.join(command)}")
            return 0
        # Better to refuse before processing than after.
        if delivering and not args.allow_unfrozen and set(stages) & set(SCIENCE_STAGES):
            problems = code_problems()
            if problems:
                msg = "cannot deliver unfrozen code: " + "; ".join(problems)
                raise DeliveryError(msg)
        result = execute_run(
            settings,
            frames,
            outroot=outroot,
            stages=stages,
            instrument=instrument,
            common=common,
            rms_max=args.rms_max,
            clobber=settings.runtime.clobber,
            command=shlex.join(["robo43", *sys.argv[1:]]),
            allow_unfrozen=args.allow_unfrozen,
            force_replace=args.force_replace,
        )
    finally:
        engine.dispose()
    print(
        f"run {result.status}: {result.n_ok} reduced, {result.n_degraded} degraded, "
        f"{result.n_failed} failed of {result.n_selected}"
    )
    for manifest in result.manifests:
        print(f"manifest: {manifest}")
    if result.error:
        print(f"error: {result.error}")
    return 0 if result.status == "done" else 1


def _ingest_dirs(outdir: Path) -> list[Path]:
    """``outdir`` itself, or its night sub-directories when it is an ``--outroot``."""
    if (outdir / "proc_status.csv").is_file() or (outdir / "calib").is_dir():
        return [outdir]
    return sorted(p.parent for p in outdir.glob("*/proc_status.csv"))


def _ingest(args: argparse.Namespace, settings: Settings) -> int:
    from robo43.db.ingest import (
        IngestSummary,
        ingest_outdir,
        master_files,
        read_status_csv,
        run_provenance,
    )
    from robo43.db.query import frames_by_path
    from robo43.db.run import finish_run, start_run

    outdir = Path(args.outdir).resolve()
    directories = _ingest_dirs(outdir)
    if not directories:
        msg = f"nothing to ingest under {outdir}: no proc_status.csv and no calib/"
        raise DatabaseError(msg)
    paths = [row["path"] for d in directories for row in read_status_csv(d)]

    if args.dry_run:
        for directory in directories:
            print(
                f"{directory}: {len(read_status_csv(directory))} frame row(s), "
                f"{len(master_files(directory / 'calib'))} master(s)"
            )
        return 0

    engine = make_engine(settings)
    try:
        known = list(frames_by_path(engine, settings, paths, raw_table=args.raw_table).values())
        if not known:
            msg = f"no frame listed under {outdir} is in the raw tables"
            raise DatabaseError(msg)
        run_id = args.run_id
        provenance = None
        if run_id is None:
            run_id = start_run(
                engine,
                settings,
                instrument=_profile_name(args.instrument, known),
                stages=("ingest",),
                selection={"ingest": str(outdir)},
                n_selected=len(paths),
                outdir=outdir,
            )
        else:
            provenance = run_provenance(engine, settings, run_id)

        start = time.monotonic()
        total = IngestSummary()
        status, error = "failed", "interrupted"
        try:
            for directory in directories:
                total.add(
                    ingest_outdir(
                        engine,
                        settings,
                        directory,
                        run_id=run_id,
                        provenance=provenance,
                        raw_table=args.raw_table,
                    )
                )
            status, error = "done", None
        finally:
            if args.run_id is None:
                finish_run(
                    engine,
                    settings,
                    run_id,
                    status=status,
                    n_selected=len(paths),
                    summary=total,
                    wall_s=time.monotonic() - start,
                    error=error,
                )
    finally:
        engine.dispose()
    print(
        f"run {run_id}: ingested {total.n_masters} master(s) and "
        f"{total.n_ok + total.n_degraded + total.n_failed} frame(s), skipped {total.n_skipped}"
    )
    return 0


def _run(args: argparse.Namespace) -> int:
    settings = _with_schemas(configure_from_args(args), args)
    require_sqlalchemy()
    from sqlalchemy.exc import SQLAlchemyError

    try:
        return args._db_handler(args, settings)
    except SQLAlchemyError as exc:
        # The driver's own message, without SQLAlchemy's statement and parameter dump.
        msg = f"database error: {getattr(exc, 'orig', None) or exc}"
        raise DatabaseError(msg) from exc


SUBCOMMAND = Subcommand(
    name="db",
    help="Process frames selected from the database and record the results.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
