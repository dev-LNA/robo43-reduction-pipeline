"""``robo43 deliver`` -- move a finished night from staging to the archive (contract section 6).

``db run`` does this itself when ``delivery.archive_root`` is set; the command is for a night
that was left in staging (a failed delivery, stages run by hand).  Give it the configuration
the night was processed with.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from robo43.cli.common import configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.exceptions import ConfigError, DeliveryRefused
from robo43.instruments.profile import resolve_profile
from robo43.products.delivery import deliver_night, delivery_enabled

__all__ = ["SUBCOMMAND"]


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("night", help="YYYYMMDD, or a night directory in delivery.staging_root")
    parser.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="deliver with uncommitted or unpushed code (tests only; manifest 'frozen': false)",
    )
    parser.add_argument(
        "--force-replace",
        action="store_true",
        help="replace delivered products also when the new version lost calibration or astrometry",
    )


def _night_dir(night: str, staging: Path, instrument: str | None) -> Path:
    if Path(night).is_dir():
        return Path(night)
    if instrument:
        return staging / resolve_profile(name=instrument).name / night
    found = sorted(staging.glob(f"*/{night}/manifest.json"))
    if len(found) != 1:
        msg = f"{len(found)} staged night(s) {night} under {staging}: give --instrument"
        raise ConfigError(msg)
    return found[0].parent


def _run(args: argparse.Namespace) -> int:
    settings = configure_from_args(args)
    if not delivery_enabled(settings):
        msg = "delivery.archive_root is not set"
        raise ConfigError(msg)
    night_dir = _night_dir(args.night, settings.delivery.staging_root, args.instrument)
    refusal = None
    try:
        manifest = deliver_night(
            night_dir,
            settings,
            instrument=args.instrument,
            allow_unfrozen=args.allow_unfrozen,
            force_replace=args.force_replace,
        )
    except DeliveryRefused as exc:
        refusal, manifest = exc, exc.manifest
    if manifest is not None:
        print(f"manifest: {manifest}")
        if settings.db.loader_command.strip():
            from robo43.db.run import call_loader  # needs the [db] extra

            call_loader(settings.db.loader_command, manifest)
    if refusal is not None:
        raise refusal
    return 0


SUBCOMMAND = Subcommand(
    name="deliver",
    help="Move a finished night from staging to the archive.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
