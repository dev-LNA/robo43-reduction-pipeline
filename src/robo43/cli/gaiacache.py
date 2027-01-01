"""``robo43 gaiacache`` -- fill the persistent Gaia DR3 cache ahead of a run.

``robo43 gaiacache --center 77.51 -68.49 --area 2 --xp`` caches the Gaia stars of
every tile within the half diagonal of a 2 deg^2 square around the centre, then the
XP spectra of those stars, brightest first; ``robo43 gaiacache *_proc.fits`` caches
the fields of products (the cone the calibration itself uses).  Each tile is one
small query, so a field is filled even while the archive aborts whole-field cones.
Nothing already cached is fetched again, so an interrupted fill is resumed by
running it again.  The cache is ``photometry.gaia_cache_root`` unless ``--root``.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from robo43.cli.common import configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.exceptions import Robo43Error
from robo43.photometry.gaia_cache import GaiaCache, cone_radius_for_area, tiles_for_cone

__all__ = ["SUBCOMMAND", "product_cone"]

logger = logging.getLogger(__name__)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("products", nargs="*", help="_proc.fits products whose fields to cache")
    parser.add_argument(
        "--center", nargs=2, type=float, action="append", default=[], metavar=("RA", "DEC"),
        help="field centre, deg (repeatable); covers --area around it",
    )
    parser.add_argument(
        "--area", type=float, default=2.0,
        help="deg^2 of the square field around each --center (default 2)",
    )
    parser.add_argument(
        "--cone", nargs=3, type=float, action="append", default=[],
        metavar=("RA", "DEC", "RADIUS"), help="a cone to cache, deg (repeatable)",
    )
    parser.add_argument(
        "--root", default=None, help="cache root (default photometry.gaia_cache_root)"
    )
    parser.add_argument(
        "--gmax", type=float, default=None, help="G limit (default photometry.gaia_gmax)"
    )
    parser.add_argument("--xp", action="store_true", help="also cache the XP spectra of the stars")
    parser.add_argument("--xp-batch", type=int, default=200, help="XP spectra per request")
    parser.add_argument(
        "--xp-hours", type=float, default=None, help="stop fetching XP spectra after this long"
    )
    parser.add_argument(
        "--xp-max", type=int, default=None, help="at most this many XP spectra (brightest first)"
    )


def product_cone(path: Path) -> tuple[float, float, float]:
    """``(ra, dec, radius)`` of the cone covering a product's footprint, deg (x 1.05)."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.header.get("NAXIS", 0) != 2 and not isinstance(hdu, fits.CompImageHDU):
                continue
            wcs = WCS(hdu.header)
            if not wcs.has_celestial:
                continue
            ny, nx = hdu.header.get("ZNAXIS2", hdu.header["NAXIS2"]), hdu.header.get(
                "ZNAXIS1", hdu.header["NAXIS1"]
            )
            x = np.array([(nx - 1) / 2.0, 0, nx - 1, 0, nx - 1])
            y = np.array([(ny - 1) / 2.0, 0, 0, ny - 1, ny - 1])
            sky = wcs.celestial.pixel_to_world(x, y)
            radius = float(np.max(sky[0].separation(sky[1:]).deg)) * 1.05
            return float(sky[0].ra.deg), float(sky[0].dec.deg), radius
    msg = f"{path}: no image extension with a celestial WCS"
    raise Robo43Error(msg)


def _run(args: argparse.Namespace) -> int:
    settings = configure_from_args(args)
    ps = settings.photometry
    root = args.root or ps.gaia_cache_root
    if not root:
        msg = "no cache root: set photometry.gaia_cache_root or pass --root"
        raise Robo43Error(msg)
    gmax = ps.gaia_gmax if args.gmax is None else args.gmax

    cones: list[tuple[str, float, float, float]] = []
    for ra, dec in args.center:
        cones.append((f"centre {ra:.4f} {dec:+.4f}", ra, dec, cone_radius_for_area(args.area)))
    for ra, dec, radius in args.cone:
        cones.append((f"cone {ra:.4f} {dec:+.4f}", ra, dec, radius))
    for product in args.products:
        ra, dec, radius = product_cone(Path(product))
        cones.append((Path(product).name, ra, dec, radius))
    if not cones:
        msg = "nothing to cache: give products, --center or --cone"
        raise Robo43Error(msg)

    tiles: set[int] = set()
    for name, ra, dec, radius in cones:
        field_tiles = tiles_for_cone(ra, dec, radius)
        tiles.update(field_tiles)
        logger.info("%s: r=%.3f deg, %d tiles", name, radius, len(field_tiles))
    ordered = sorted(tiles)

    cache = GaiaCache(Path(root), catalog=ps.gaia_catalog, timeout_s=ps.gaia_query_timeout_s)
    start = time.monotonic()
    report = cache.ensure_tiles(ordered, gmax=gmax)
    print(
        f"{len(cones)} field(s), {len(ordered)} tiles at G < {gmax:g}: {report.cached} cached, "
        f"{report.fetched} fetched, {len(report.failed)} failed "
        f"({time.monotonic() - start:.0f} s) under {root}"
    )
    if report.failed:
        print("failed tiles: " + " ".join(str(p) for p in report.failed))

    if args.xp:
        ids = cache.xp_candidates(ordered, gmax=gmax)
        if args.xp_max is not None:
            ids = ids[: args.xp_max]
        deadline = None if args.xp_hours is None else time.monotonic() + args.xp_hours * 3600.0
        t0 = time.monotonic()
        _, answered = cache.xp_lookup(
            ids, batch=args.xp_batch, deadline=deadline, frame=False
        )
        left = len(cache.xp_candidates(ordered, gmax=gmax))
        print(
            f"XP spectra: {len(answered)} of {len(ids)} requested now stored "
            f"({time.monotonic() - t0:.0f} s); {left} still to fetch for these tiles"
        )
    return 1 if report.failed else 0


SUBCOMMAND = Subcommand(
    name="gaiacache",
    help="Fill the persistent Gaia DR3 star and XP-spectrum cache for fields.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
