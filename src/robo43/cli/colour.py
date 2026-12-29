"""``robo43 colour`` -- a Lupton RGB composite from three channels.

Each of ``--r``, ``--g`` and ``--b`` takes either one product (a ``robo43 coadd`` output or a
single ``_proc.fits``) or several ``_proc.fits`` frames/directories, which are coadded through
:mod:`robo43.products.coadd` onto the common grid.  Outputs, in ``--outdir`` (default: the
directory of the first ``--g`` file), named after ``--name`` (default: the ``OBJECT``):

* ``<NAME>_colour.png`` -- the annotated composite; ``--for-print`` adds
  ``<NAME>_colour_print.png``, the bare image at print resolution;
* ``<NAME>_colour.fits`` -- a 3-plane (R, G, B) cube of the exposure-scaled rate images with WCS
  and the parameters in the header;
* ``<NAME>_colour.json`` -- the parameters, the channels' inputs and the measured values.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from robo43.cli.common import configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.exceptions import ProductError
from robo43.io.fits_io import iter_fits_files, read_header
from robo43.products.coadd import profile_rms_max, rms_limit
from robo43.products.colour import (
    CHANNELS,
    make_colour,
    output_paths,
    prepare_channel,
    write_colour,
)

if TYPE_CHECKING:
    from robo43.config import Settings

__all__ = ["SUBCOMMAND"]

logger = logging.getLogger(__name__)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    for name in ("r", "g", "b"):
        parser.add_argument(
            f"--{name}",
            nargs="+",
            required=True,
            metavar="FILE",
            dest=f"chan_{name}",
            help=f"{name.upper()} channel: one coadd product, or several _proc.fits frames "
            "(files or directories) to coadd",
        )
    parser.add_argument(
        "--outdir",
        default=None,
        help="output directory (default: the directory of the first --g file)",
    )
    parser.add_argument(
        "--name", default=None, help="output name stem (default: the OBJECT of the channels)"
    )
    parser.add_argument(
        "--wcs-from",
        choices=("r", "g", "b"),
        default="g",
        dest="wcs_from",
        help="channel whose WCS defines the common grid (default: g)",
    )
    parser.add_argument(
        "--cutout",
        nargs=4,
        type=float,
        default=None,
        metavar=("RA", "DEC", "WIDTH", "HEIGHT"),
        help="cut the composite: centre RA/DEC in degrees, size in pixels",
    )
    parser.add_argument(
        "--match-psf",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="match_psf",
        help="convolve the sharper channels to the worst channel's FWHM",
    )
    parser.add_argument(
        "--low-perc",
        type=float,
        default=None,
        dest="low_percentile",
        help="override colour.low_percentile (black point)",
    )
    parser.add_argument(
        "--high-perc",
        type=float,
        default=None,
        dest="high_percentile",
        help="override colour.high_percentile",
    )
    parser.add_argument(
        "--stretch",
        type=float,
        default=None,
        help="override colour.stretch (multiplies the automatic stretch range)",
    )
    parser.add_argument("--q", type=float, default=None, help="override colour.q (Lupton Q)")
    parser.add_argument(
        "--rgb-weights",
        nargs=3,
        type=float,
        default=None,
        metavar=("R", "G", "B"),
        dest="rgb_weights",
        help="channel weights in R G B order (the legacy script used B G R)",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=None,
        dest="smooth_sigma",
        help="Gaussian smoothing sigma in pixels before the stretch",
    )
    parser.add_argument(
        "--no-sky-subtract",
        action="store_true",
        default=False,
        dest="no_sky_subtract",
        help="do not subtract each channel's median before the stretch",
    )
    parser.add_argument(
        "--for-print",
        action="store_true",
        default=False,
        dest="for_print",
        help="also write the bare composite at print resolution",
    )
    parser.add_argument("--dpi", type=int, default=None, help="override colour.dpi")
    parser.add_argument(
        "--print-dpi", type=int, default=None, dest="print_dpi", help="override colour.print_dpi"
    )
    parser.add_argument(
        "--astrom-rms-max",
        type=float,
        default=None,
        dest="astrom_rms_max",
        help="astrometric RMS limit for frame channels, arcsec",
    )
    parser.add_argument(
        "--scratch-dir",
        default=None,
        dest="scratch_dir",
        help="where coadd stages its reprojected planes (default: $TMPDIR)",
    )


_COLOUR_OVERRIDES = (
    "match_psf",
    "low_percentile",
    "high_percentile",
    "stretch",
    "q",
    "smooth_sigma",
    "dpi",
    "print_dpi",
)


def _settings_with_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    overrides = {k: getattr(args, k) for k in _COLOUR_OVERRIDES if getattr(args, k) is not None}
    if args.rgb_weights is not None:
        overrides["rgb_weights"] = tuple(args.rgb_weights)
    if overrides:
        settings = settings.replace(colour=dataclasses.replace(settings.colour, **overrides))
    if args.astrom_rms_max is not None:
        coadd = dataclasses.replace(settings.coadd, astrom_rms_max_arcsec=args.astrom_rms_max)
        settings = settings.replace(coadd=coadd)
    return settings


def _channel_files(tokens: list[str]) -> list[Path]:
    return list(iter_fits_files(tokens, patterns=["*_proc.fits"], recursive=False))


def _run(args: argparse.Namespace) -> int:
    settings = configure_from_args(args)
    settings = _settings_with_overrides(settings, args)

    files = {name: _channel_files(getattr(args, f"chan_{name.lower()}")) for name in CHANNELS}
    for name, paths in files.items():
        if not paths:
            logger.error("no FITS files found for channel %s", name)
            return 2
    rms_max = rms_limit(settings, profile_rms_max(files["G"][0], args.instrument))
    outdir = Path(args.outdir) if args.outdir else files["G"][0].parent
    try:
        specs = {
            name: prepare_channel(name, paths, settings, rms_max=rms_max)
            for name, paths in files.items()
        }
    except ProductError as exc:
        logger.error("%s", exc)
        return 2

    name = args.name or read_header(files["G"][0], profile=None).get("OBJECT") or "colour"
    targets = output_paths(outdir, str(name), for_print=args.for_print)
    clobber = settings.runtime.clobber
    existing = [p.name for p in targets.values() if p.exists()]
    if existing and not clobber and not settings.runtime.dry_run:
        logger.error(
            "%s already exist(s) in %s (pass --clobber to replace)", ", ".join(existing), outdir
        )
        return 2
    if settings.runtime.dry_run:
        logger.info(
            "dry-run: would build %s from R=%d G=%d B=%d input file(s)",
            ", ".join(p.name for p in targets.values()),
            *(len(f) for f in files.values()),
        )
        return 0

    try:
        result = make_colour(
            specs,
            settings,
            wcs_from=args.wcs_from,
            cutout=args.cutout,
            subtract_sky=not args.no_sky_subtract,
            scratch_dir=args.scratch_dir,
        )
        paths = write_colour(
            result,
            outdir,
            str(name),
            overwrite=clobber,
            for_print=args.for_print,
        )
    except ProductError as exc:
        logger.error("%s", exc)
        return 2
    for kind, path in paths.items():
        logger.info("colour: wrote %s (%s)", path, kind)
    return 0


SUBCOMMAND = Subcommand(
    name="colour",
    help="Lupton RGB composite from three channels (products or frame lists).",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
