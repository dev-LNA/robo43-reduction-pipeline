"""``robo43 manifest`` -- (re)build the ``manifest.json`` of one night's output directory."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from robo43.cli.registry import Subcommand, register
from robo43.exceptions import ConfigError
from robo43.products.manifest import build_manifest

__all__ = ["SUBCOMMAND"]

logger = logging.getLogger(__name__)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("night_dir", help="a night's output directory")
    parser.add_argument(
        "--run-info",
        default=None,
        metavar="JSON",
        help="run information as a JSON object, or a file holding one",
    )
    parser.add_argument(
        "--source-schema",
        default=None,
        help="lnapgdb schema the raw frames were selected from (default: none)",
    )


def _run_info(text: str) -> dict[str, Any]:
    try:
        if not text.lstrip().startswith("{"):
            text = Path(text).read_text()
        value = json.loads(text)
    except (OSError, ValueError) as exc:
        msg = f"--run-info: {exc}"
        raise ConfigError(msg) from exc
    if not isinstance(value, dict):
        msg = "--run-info must be a JSON object"
        raise ConfigError(msg)
    return value


def _run(args: argparse.Namespace) -> int:
    night_dir = Path(args.night_dir)
    if not night_dir.is_dir():
        logger.error("not a directory: %s", night_dir)
        return 2
    info = _run_info(args.run_info) if args.run_info else {}
    if args.source_schema:
        info["source_schema"] = args.source_schema
    print(build_manifest(night_dir, run_info=info))
    return 0


SUBCOMMAND = Subcommand(
    name="manifest",
    help="(Re)build the manifest.json of a night's output directory.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
