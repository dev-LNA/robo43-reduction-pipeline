"""``robo43 db`` -- the database-driven front end.

``db list`` shows which raw frames a selection picks, ``db run`` processes them with the normal
stages and writes each night's manifest for lnapgdb to load.  With ``--reprocess-queue`` the
selection is what lnapgdb asks to be processed again.  The database is only read.  SQLAlchemy
is imported only when an action runs, so this module is safe to import without the ``[db]``
extra.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import shlex
import sys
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
    from robo43.db.reprocess import ReprocSelection

__all__ = ["SUBCOMMAND"]

logger = logging.getLogger(__name__)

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
    parser.add_argument("--schema", default=None, help="lnapgdb schema (raw tables and loader's)")
    parser.add_argument("--raw-schema", default=None, help="the same, wins over --schema")
    parser.set_defaults(_db_handler=handler)
    return parser


def _add_selection(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("selection")
    group.add_argument("--instrume", required=True, help="raw INSTRUME, e.g. SPLUSINST")
    group.add_argument("--night", default=None, help="YYYYMMDD or YYYY-MM-DD")
    group.add_argument("--night-range", nargs=2, default=None, metavar=("FIRST", "LAST"))
    group.add_argument(
        "--obstype",
        default=None,
        help="raw OBSTYPE (default: OBJECT; with --reprocess-queue any)",
    )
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
    group.add_argument(
        "--reprocess-queue",
        action="store_true",
        help="the frames lnapgdb's pending processed_reproc requests need; the other criteria "
        "narrow them and --limit counts requests (db run: from raw, implies --clobber)",
    )
    group.add_argument("--limit", type=int, default=None)
    group.add_argument(
        "--raw-table", default=None, help="instrument table (default: INSTRUME in lower case)"
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True, metavar="{list,run}")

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


def _with_schemas(settings: Settings, args: argparse.Namespace) -> Settings:
    schema = args.raw_schema or args.schema
    if not schema:
        return settings
    return settings.replace(db=dataclasses.replace(settings.db, schema_raw=schema))


def _selection(args: argparse.Namespace, settings: Settings) -> dict[str, Any]:
    """The query parameters, as given to ``select_raw``."""
    return {
        "instrume": args.instrume,
        "night": args.night,
        "night_range": list(args.night_range) if args.night_range else None,
        "obstype": args.obstype or "OBJECT",
        "object": args.object_,
        "filter": args.filter_,
        "raw_ids": args.raw_id,
        "exptime_min": args.exptime_min,
        "unprocessed_config_hash": settings.config_hash() if args.unprocessed else None,
        "limit": args.limit,
        "raw_table": args.raw_table,
        "outroot": getattr(args, "outroot", None),
    }


def _select(
    engine: Any,
    args: argparse.Namespace,
    settings: Settings,
    selection: dict[str, Any],
    root: str | Path | None,
) -> tuple[list[RawFrame], ReprocSelection | None]:
    """The frames of the selection, from the reprocessing queue when asked for."""
    if not args.reprocess_queue:
        from robo43.db.query import select_raw

        return select_raw(engine, settings, **selection), None
    if args.unprocessed:
        msg = "--reprocess-queue asks for processed frames again: drop --unprocessed"
        raise ConfigError(msg)
    from robo43.db.reprocess import select_reprocess

    keys = ("instrume", "night", "night_range", "object", "filter", "raw_ids", "exptime_min",
            "limit", "raw_table")
    queue = select_reprocess(
        engine, settings, root=root, obstype=args.obstype, **{k: selection[k] for k in keys}
    )
    print(f"reprocess queue: {queue.n_pending} pending request(s), {queue.n_taken} taken")
    return queue.frames, queue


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


def _stage_flags(
    args: argparse.Namespace,
    instrument: str,
    settings: Settings,
    rebuild_masters: Sequence[str] = (),
) -> list[str]:
    """The common flags handed on to every stage."""
    flags: list[str] = []
    for name in ("config", "overrides", "loglevel", "diagnostics", "np"):
        value = getattr(args, name, None)
        if value is not None:
            flags += [f"--{name}", str(value)]
    # The stages read the same raw tables as this run, and pool calibrations from them;
    # the user's own --set items come after and win.
    flags += ["--set", f"db.schema_raw={settings.db.schema_raw}",
              "--set", "db.calib_pool_from_db=true"]
    if rebuild_masters:
        flags += ["--set", f"delivery.rebuild_masters={','.join(rebuild_masters)}"]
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


def _list(args: argparse.Namespace, settings: Settings) -> int:
    engine = make_engine(settings)
    try:
        frames, _ = _select(
            engine, args, settings, _selection(args, settings), settings.delivery.archive_root
        )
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
    from robo43.db.run import execute_run, parse_stages, plan_commands

    stages = parse_stages(args.stages)
    delivering = delivery_enabled(settings)
    _check_outroot(args, settings)
    if args.reprocess_queue:
        if "reduce" not in stages:
            msg = "--reprocess-queue starts from the raw frames: include reduce in --stages"
            raise ConfigError(msg)
        args.clobber = True  # a queued frame has been processed before
    selection = _selection(args, settings)
    if delivering:
        selection["outroot"] = settings.delivery.archive_root
    engine = make_engine(settings)
    try:
        root = settings.delivery.archive_root if delivering else args.outroot
        frames, queue = _select(engine, args, settings, selection, root)
        _print_frames(frames)
        if not frames:
            return 0
        instrument = _profile_name(args.instrument, frames)
        rebuild = () if queue is None else queue.rebuild_masters
        if queue is not None and queue.sequences and "polarimetry" not in stages:
            logger.info("the queue asks for a polarimetry sequence: adding the polarimetry stage")
            stages = (*stages, "polarimetry")
        common = _stage_flags(args, instrument, settings, rebuild)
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
            clobber=settings.runtime.clobber or args.reprocess_queue,
            command=shlex.join(["robo43", *sys.argv[1:]]),
            allow_unfrozen=args.allow_unfrozen,
            force_replace=args.force_replace,
            rebuild_masters=rebuild,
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
    help="Process frames selected from the database and write their manifests.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
