"""``robo43 polarimetry`` -- dual-beam polarimetry of reduced waveplate sequences.

Reads the headers of reduced ``_proc.fits`` products, keeps the science frames
taken through a waveplate (Cam1 + IAGPOL or SPARC4), groups them into sequences
and writes one product per sequence under
``<outdir>/<night>/polarimetry/`` (``<outdir>/polarimetry/`` when ``--outdir`` is
the night directory), plus ``polarimetry_status.csv`` in each night directory (next
to its ``polarimetry/``), where ``robo43 manifest`` reads it.  A product that is
replaced (``--clobber``) is kept under ``<night>/superseded/``.  The inputs are
never modified.  The measurement itself is in :mod:`robo43.polarimetry.stage`.
"""

from __future__ import annotations

import argparse
import csv
import functools
import logging
import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from astropy.io import fits

from robo43.cli.common import configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.instruments.profile import available_profiles, resolve_profile
from robo43.io.fits_io import iter_fits_files
from robo43.io.headers import classify_frame_type
from robo43.logging_setup import log_listener, worker_log_config
from robo43.memory import log_peak_rss_summary, safe_worker_count
from robo43.polarimetry.sequences import group_cam1, group_sparc4, pol_frame_from_header
from robo43.polarimetry.stage import (
    STATUS_FIELDNAMES,
    measure_sequence,
    prepare_sequence,
    product_path,
    reference_offsets,
)
from robo43.products.delivery import guard_stage_paths

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from robo43.config import Settings
    from robo43.polarimetry.sequences import PolFrame, RejectedGroup

__all__ = ["SUBCOMMAND"]

logger = logging.getLogger(__name__)

STATUS_CSV_NAME = "polarimetry_status.csv"

#: Generous estimate of one worker's memory (one 2-D frame at a time).
_WORKER_MB = 800.0


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("inputs", nargs="+", help="reduced _proc.fits files or directories")
    parser.add_argument("--outdir", required=True, help="directory for products and status CSV")


def _instrument(header: fits.Header, requested: str | None) -> str | None:
    """``'cam1'``, ``'sparc4'`` or ``None``, from --instrument, INSTPROF or INSTRUME."""
    for value in (requested, header.get("INSTPROF"), header.get("INSTRUME")):
        name = str(value or "").strip().lower()
        for known in ("cam1", "sparc4"):
            if name.startswith(known):
                return known
    return None


def _read_frames(
    paths: Sequence[Path], requested: str | None, retarder: str
) -> dict[str, list[PolFrame]]:
    """The science waveplate frames among ``paths``, per instrument."""
    names = available_profiles()
    profiles = {
        kind: resolve_profile(name=kind if kind in names else "generic")
        for kind in ("cam1", "sparc4")
    }
    frames: dict[str, list[PolFrame]] = {"cam1": [], "sparc4": []}
    skipped = 0
    for path in paths:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", fits.verify.VerifyWarning)
                header = fits.getheader(path, "SCI")
        except (OSError, KeyError, ValueError) as exc:
            logger.error("cannot read %s: %s", path, exc)
            continue
        kind = _instrument(header, requested)
        frame = None
        if kind is not None and classify_frame_type(header, profiles[kind])[0] == "science":
            frame = pol_frame_from_header(header, path.resolve(), kind, retarder=retarder)
        if frame is None:
            skipped += 1
        else:
            frames[kind].append(frame)
    if skipped:
        logger.info("%d input(s) are not science frames taken through a waveplate", skipped)
    return frames


def _log_rejected(rejected: Sequence[RejectedGroup]) -> None:
    for group in rejected:
        names = [f.raw_name for f in group.frames]
        logger.warning(
            "rejected %d frame(s), %s .. %s: %s", len(names), names[0], names[-1], group.reason
        )


def _map(
    function: Callable[..., Any], items: Sequence[Any], nprocs: int, settings: Settings
) -> list[Any]:
    """``[function(*item) for item in items]``, in worker processes when asked."""
    if nprocs <= 1 or len(items) <= 1:
        return [function(*item) for item in items]
    context = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue = context.Queue()
    listener = log_listener(queue)
    try:
        with ProcessPoolExecutor(
            max_workers=min(nprocs, len(items)),
            mp_context=context,
            initializer=worker_log_config,
            initargs=(queue, settings.runtime.loglevel),
        ) as pool:
            return list(pool.map(function, *zip(*items, strict=True)))
    finally:
        listener.stop()


def _run(args: argparse.Namespace) -> int:
    settings = configure_from_args(args)
    pol = settings.polarimetry
    paths = list(iter_fits_files(args.inputs, patterns=["*_proc.fits"], recursive=False))
    if not paths:
        logger.error("no _proc.fits files found among %s", args.inputs)
        return 2
    outdir = Path(args.outdir).resolve()
    guard_stage_paths(settings, reads=[*paths, outdir])

    frames = _read_frames(paths, args.instrument, pol.retarder_cam1)
    sequences, rejected = group_cam1(
        frames["cam1"], min_positions=pol.min_positions, max_gap_s=pol.max_gap_s
    )
    more, more_rejected = group_sparc4(frames["sparc4"], min_positions=pol.min_positions)
    sequences += more
    _log_rejected([*rejected, *more_rejected])
    jobs = [(sequence, product_path(outdir, sequence)) for sequence in sequences]
    logger.info("%d waveplate sequence(s) found", len(jobs))

    if settings.runtime.dry_run:
        for sequence, path in jobs:
            logger.info(
                "dry-run: %d frame(s), positions %s -> %s",
                len(sequence.frames),
                list(sequence.positions),
                path,
            )
        return 0

    nprocs = safe_worker_count(
        max(1, settings.runtime.nprocs),
        _WORKER_MB,
        settings.runtime.memory_reserve_mb,
        stage="polarimetry",
    )
    clobber = settings.runtime.clobber
    prepare = functools.partial(prepare_sequence, settings=settings, clobber=clobber)
    prepared = _map(prepare, jobs, nprocs, settings)
    measure = functools.partial(
        measure_sequence,
        references=reference_offsets(prepared),
        settings=settings,
        clobber=clobber,
    )
    rows = _map(measure, [(p,) for p in prepared], nprocs, settings)

    # One status CSV per night directory (the parent of its polarimetry/), which is where
    # the manifest builder looks; with no sequence at all, an empty one in outdir.
    by_night: dict[Path, list[dict[str, Any]]] = {}
    for row in rows:
        by_night.setdefault(Path(row["product"]).parent.parent, []).append(row)
    try:
        for night_dir, night_rows in (by_night or {outdir: []}).items():
            night_dir.mkdir(parents=True, exist_ok=True)
            csv_path = night_dir / STATUS_CSV_NAME
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDNAMES)
                writer.writeheader()
                writer.writerows(night_rows)
            logger.info("wrote status CSV: %s", csv_path)
    except OSError as exc:
        logger.error("failed to write status CSV: %s", exc)
        return 2
    failed = sum(1 for row in rows if row["status"] == "failed")
    logger.info("polarimetry complete: %d sequence(s), %d failed", len(rows), failed)
    log_peak_rss_summary("polarimetry")
    return 0


SUBCOMMAND = Subcommand(
    name="polarimetry",
    help="Dual-beam polarimetry of reduced waveplate sequences.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
