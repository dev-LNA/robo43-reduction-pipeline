"""``robo43 photometry`` -- measure photometry (source detection, aperture/auto
fluxes, FWHM, Gaia zero point) on existing _proc.fits products.

Reads each input's ``SCI``/``ERR``/``DQ`` planes and header, runs
:func:`robo43.photometry.catalog.measure_sources` and, for astrometry-solved frames
(``ASTRSOLV = T``), the Gaia DR3 zero point; writes the CATALOG and CATFLAGS HDUs
and the ``ZP*``/``APER*`` cards into the product, plus ``<raw stem>_cat.fits``
(docs/CONTRACT_lnapgdb.md §5) next to it.  An unsolved frame is still measured into
the product but gets no catalogue file (status ``skipped``).  With
``photometry.psf`` (the default) each frame also gets PSF photometry
(:mod:`robo43.photometry.psf_stage`); its failure sets FAILFLAG bit 20 and keeps
the aperture catalogue.  The aperture correction (:mod:`robo43.photometry.apcor`)
goes into the ``APCOR*`` cards only; no column includes it.  By default nothing is
modified in place: a measured copy is written under ``--outdir`` (or a sibling
``photometry`` directory next to the input), and only ``--in-place`` overwrites the
input itself.  A per-input ``photometry_status.csv`` (status, FAILFLAG bits 17-20,
``zpmeth``, catalogue path) is written alongside the outputs, following the
convention ``robo43 reduce`` uses for ``proc_status.csv``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import functools
import logging
import multiprocessing
import os
import time
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning

from robo43.cli.common import configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.config import zp_aperture_in_list
from robo43.instruments.profile import resolve_profile
from robo43.io.fits_io import iter_fits_files, read_header, write_fits
from robo43.logging_setup import log_listener, worker_log_config
from robo43.memory import (
    STAGE_BYTES_PER_PIXEL,
    log_peak_rss_summary,
    release_memory,
    safe_worker_count,
)
from robo43.photometry import gaia_zp
from robo43.photometry.apcor import aperture_correction
from robo43.photometry.catalog import measure_sources, pixel_scale_arcsec
from robo43.photometry.gaia_cache import GaiaCache
from robo43.photometry.psf_stage import (
    PSF_COLUMNS,
    flag_psf_failures,
    measure_psf,
    psf_tools_missing,
)
from robo43.products.catalog import (
    aperture_cards,
    build_catalog_file,
    build_catalog_hdu,
    catalog_file_path,
    clear_photometry_cards,
    flux_unit_from_bunit,
    photometry_cards,
)
from robo43.products.delivery import guard_stage_paths
from robo43.products.dq import DQ_DTYPE, dq_bintable
from robo43.products.failflag import PHOTOMETRY_BITS, FailFlag, flag_names

if TYPE_CHECKING:
    from collections.abc import Iterator

    from robo43.config import Settings
    from robo43.instruments.profile import InstrumentProfile

__all__ = ["SUBCOMMAND"]

logger = logging.getLogger(__name__)

STATUS_CSV_NAME = "photometry_status.csv"

_BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


STATUS_FIELDNAMES: tuple[str, ...] = (
    "path",
    "raw_name",
    "output_path",
    "n_sources",
    "fwhm_px",
    "fwhm_arcsec",
    "sky_level",
    "sky_rms",
    "zp",
    "n_satur",
    "n_badpix",
    "zp_abs",
    "zp_abs_err",
    "zp_abs_n",
    "zp_abs_rms",
    "catalog_csv",
    "duration_s",
    "error",
    "status",
    "failflag",
    "fail_bits",
    "zpmeth",
    "photomet",
    "lim_mag5",
    "catalog_file",
    "catalog_uuid",
)

#: The CATALOG columns that are true 2-D (N_sources, N_apertures) vectors --
#: see robo43.products.catalog.CATALOG_COLUMNS.
_APERTURE_VECTOR_COLUMNS: tuple[str, ...] = (
    "FLUX_APER",
    "FLUXERR_APER",
    "MAG_APER",
    "MAGERR_APER",
    "MAG_APER_CAL",
    "MAGERR_APER_CAL",
)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("inputs", nargs="+", help="_proc.fits files or directories")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument(
        "--in-place", action="store_true", default=False, help="modify each input file in place"
    )
    placement.add_argument(
        "--outdir",
        default=None,
        help="directory for updated products (default: <input dir>/photometry)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="allow overwriting an existing output file",
    )
    parser.add_argument(
        "--zp",
        type=float,
        default=None,
        help="override settings.photometry.instrumental_zp",
    )
    parser.add_argument(
        "--detect-thresh",
        type=float,
        default=None,
        dest="detect_thresh",
        help="override settings.photometry.detect_thresh",
    )
    parser.add_argument(
        "--aper",
        default=None,
        help=(
            "comma-separated aperture DIAMETERS in arcsec, overriding "
            "settings.photometry.aperture_diameters_arcsec"
        ),
    )
    parser.add_argument(
        "--catalog-csv",
        action="store_true",
        default=False,
        dest="catalog_csv",
        help="also write a sibling <stem>_catalog.csv next to each output",
    )
    parser.add_argument(
        "--gaia-zp",
        action="store_true",
        default=False,
        dest="gaia_zp",
        help=(
            "force the Gaia DR3 absolute zero-point calibration on (the default; "
            "disable with --set photometry.abs_calibration=false)"
        ),
    )


def _settings_with_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    if args.zp is not None:
        overrides["instrumental_zp"] = args.zp
    if args.detect_thresh is not None:
        overrides["detect_thresh"] = args.detect_thresh
    if args.aper is not None:
        overrides["aperture_diameters_arcsec"] = tuple(
            sorted(float(a) for a in args.aper.split(","))
        )
    if getattr(args, "gaia_zp", False):
        overrides["abs_calibration"] = True
    if not overrides:
        return settings
    photometry = dataclasses.replace(settings.photometry, **overrides)
    if args.aper is not None:
        photometry = zp_aperture_in_list(photometry)
    return settings.replace(photometry=photometry)


def _resolved_gain(header: fits.Header) -> float | None:
    """``GAINVAL``, or ``None`` when absent or the literal string ``"NONE"``.

    ``GAIN`` must never be used: ``GAINVAL`` is the only correct source.
    """
    gainval = header.get("GAINVAL")
    if gainval is None:
        return None
    if isinstance(gainval, str) and gainval.strip().upper() == "NONE":
        return None
    try:
        return float(gainval)
    except (TypeError, ValueError):
        return None


def _frame_filter(header: fits.Header, profile: InstrumentProfile) -> str | None:
    """The frame's canonical filter name, via the profile's own alias/keyword
    resolution -- the same lookup robo43.io.headers uses for
    FrameMeta.filter, reused here so gaia_zp's
    [instrument.filters.gaia_xp]/[gaia_transform] lookup keys match exactly.
    """
    for alias in profile.aliases_for("filter"):
        if alias in header:
            return profile.canonical_filter(str(header[alias]))
    return profile.canonical_filter(header.get("FILTER"))


def _output_path(path: Path, *, in_place: bool, outdir: Path | None) -> Path:
    if in_place:
        return path
    target_dir = outdir if outdir is not None else path.parent / "photometry"
    return target_dir / path.name


def _status_row(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "raw_name": path.name,
        "output_path": None,
        "n_sources": None,
        "fwhm_px": None,
        "fwhm_arcsec": None,
        "sky_level": None,
        "sky_rms": None,
        "zp": None,
        "n_satur": None,
        "n_badpix": None,
        "zp_abs": None,
        "zp_abs_err": None,
        "zp_abs_n": None,
        "zp_abs_rms": None,
        "catalog_csv": "",
        "duration_s": None,
        "error": None,
        "status": None,
        "failflag": 0,
        "fail_bits": "",
        "zpmeth": None,
        "photomet": None,
        "lim_mag5": None,
        "catalog_file": "",
        "catalog_uuid": "",
    }


def _set_failflag(row: dict[str, Any], flag: int) -> None:
    row["failflag"] = flag
    row["fail_bits"] = ";".join(flag_names(flag))


def _limiting_mag(zp: float, sky_rms: float, radius_px: float) -> float | None:
    """5-sigma limiting magnitude in a circular aperture of ``radius_px``:
    ``zp - 2.5 log10(5 sky_rms sqrt(pi r**2))`` (sky noise only, no aperture
    correction: ``zp`` is the zero point of that aperture's own magnitudes)."""
    noise = sky_rms * np.sqrt(np.pi) * radius_px
    if not np.isfinite(noise) or noise <= 0:
        return None
    return float(zp - 2.5 * np.log10(5.0 * noise))


def _flatten_aperture_columns_for_csv(table: Table) -> Table:
    """Expand the CATALOG table's 2-D per-aperture columns into scalar columns.

    ``FLUX_APER``, ``FLUXERR_APER``, ``MAG_APER`` and ``MAGERR_APER`` are
    true ``(N_sources, N_apertures)`` vector columns in the CATALOG HDU, but
    astropy's plain CSV writer refuses any column with dimension > 1
    ("column(s) with dimension > 1 cannot be written with this format, try
    using 'ecsv'"). Rather than switching the sibling export to ECSV, each
    vector column is unpacked here into one scalar column per aperture
    radius, 1-based (``FLUX_APER_1`` ... ``FLUX_APER_N``), on a *copy* of
    the table -- the caller's table (the one build_catalog_hdu also
    receives, and that ends up in the FITS CATALOG HDU) is never mutated,
    so the FITS product keeps the original true vector columns unchanged.
    """
    flat = table.copy()
    for name in _APERTURE_VECTOR_COLUMNS:
        if name not in flat.colnames:
            continue
        column = flat[name]
        if column.ndim < 2:
            continue
        n_aper = column.shape[-1]
        for i in range(n_aper):
            flat[f"{name}_{i + 1}"] = column[:, i]
        del flat[name]
    return flat


@contextlib.contextmanager
def _single_threaded_blas() -> Iterator[None]:
    """One BLAS/OpenMP thread in the worker processes spawned inside this block."""
    saved = {name: os.environ.get(name) for name in _BLAS_THREAD_VARS}
    os.environ.update(dict.fromkeys(_BLAS_THREAD_VARS, "1"))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _process_one(
    path: Path,
    *,
    profile: InstrumentProfile,
    settings: Settings,
    in_place: bool,
    outdir: Path | None,
    overwrite: bool,
    catalog_csv: bool,
    dry_run: bool,
    psf_available: bool = True,
) -> dict[str, Any]:
    row = _status_row(path)
    start = time.monotonic()
    out_path = _output_path(path, in_place=in_place, outdir=outdir)
    row["output_path"] = str(out_path)
    result = None

    try:
        with fits.open(path) as hdul:
            sci = np.array(hdul["SCI"].data, dtype=np.float32)
            err = np.array(hdul["ERR"].data, dtype=np.float32)
            dq = np.array(hdul["DQ"].data, dtype=DQ_DTYPE)
            header = hdul["SCI"].header

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                wcs = WCS(header, hdul)
            gain = _resolved_gain(header)

            result = measure_sources(
                sci, err, dq, header=header, settings=settings, profile=profile, wcs=wcs,
                gain_e_per_adu=gain,
            )

            row.update(
                n_sources=result.n_sources,
                fwhm_px=result.fwhm_px,
                fwhm_arcsec=result.fwhm_arcsec,
                sky_level=result.sky_level,
                sky_rms=result.sky_rms,
                # The effective instrumental zero point actually used for
                # this frame (after any --zp override), not
                # result.metrics.zp -- that field is the *calibrated* zero
                # point from a reference-catalog fit and is None whenever
                # no such calibration ran, which left this status column
                # blank on every real run.
                zp=settings.photometry.instrumental_zp,
                n_satur=result.metrics.n_satur,
                n_badpix=result.metrics.n_badpix,
            )

            if dry_run:
                logger.info('dry-run: %s would measure -> %s', path, out_path)
                row["status"] = "skipped"
                row["duration_s"] = time.monotonic() - start
                return row

            ps = settings.photometry
            solved = header.get("ASTRSOLV") is True
            celestial = wcs if wcs.has_celestial else None
            scale = pixel_scale_arcsec(header, celestial, profile)
            filter_name = _frame_filter(header, profile)
            flux_unit = flux_unit_from_bunit(header.get("BUNIT"))
            diameters = ps.aperture_diameters_arcsec

            # Before the calibration, which fits ZPPSF on these columns.
            psf = None
            if ps.psf:
                psf = measure_psf(
                    sci, err, dq, result.table, scale=scale, ps=ps, name=path.name,
                    available=psf_available,
                )
                result = dataclasses.replace(result, table=psf.table)

            # Calibration needs the solved positions; its failure never loses
            # the instrumental photometry (ZPMETH=none, ZP_FAILED).
            gzp = None
            table = result.table
            if ps.abs_calibration and solved:
                cache_dir = out_path.parent / gaia_zp.DEFAULT_GAIA_CACHE_DIRNAME
                store = (
                    GaiaCache(
                        Path(ps.gaia_cache_root), catalog=ps.gaia_catalog,
                        timeout_s=ps.gaia_query_timeout_s,
                    )
                    if ps.gaia_cache_root
                    else None
                )
                try:
                    gzp, table = gaia_zp.calibrate_frame(
                        result.table, header=header, wcs=celestial, settings=settings,
                        profile=profile, gain_e_per_adu=gain, scale=scale,
                        filter_name=filter_name, cache_dir=cache_dir, store=store,
                    )
                except Exception as exc:
                    logger.warning("zero-point calibration failed for %s: %s", path, exc)
                    gzp, table = None, result.table

            metrics = result.metrics
            metrics.zp_meth = "none"
            metrics.photomet = False
            metrics.zp_band = filter_name
            metrics.zp_aper = ps.gaia_zp_aperture_arcsec or "AUTO"
            if psf is not None:
                for name, value in psf.metrics.items():
                    setattr(metrics, name, value)
            if gzp is not None:
                metrics.zp_nstar = gzp.n
                metrics.zp_nxp = gzp.n_xp
                row.update(
                    zp_abs=gzp.zp, zp_abs_err=gzp.zp_err, zp_abs_n=gzp.n, zp_abs_rms=gzp.zp_rms,
                )
            if gzp is not None and gzp.calibrated:
                metrics.zp = gzp.zp
                metrics.zp_err = gzp.zp_err
                metrics.zp_rms = gzp.zp_rms
                metrics.zp_cat = "gaia_dr3"
                metrics.zp_meth = gzp.method
                metrics.zp_colb = gzp.color_coef
                metrics.zp_colc0 = gzp.color_c0
                metrics.zp_colnm = "BP-RP" if gzp.color_coef is not None else None
                metrics.zp_surfo = gzp.surface_order
                metrics.zp_surf = gzp.surface_coef or None
                metrics.photomet = True
                metrics.magsys = "AB"
                # MAG_AUTO fits have no fixed aperture: quote the limit in one of
                # radius FWHM.
                radius_px = (
                    ps.gaia_zp_aperture_arcsec / 2.0 / scale
                    if ps.gaia_zp_aperture_arcsec
                    else result.fwhm_px
                )
                metrics.lim_mag5 = _limiting_mag(gzp.zp, result.sky_rms, radius_px)
                if gzp.zp_psf is not None:
                    metrics.zp_psf = gzp.zp_psf
                    metrics.zp_psf_err = gzp.zp_psf_err
                    metrics.zp_psf_n = gzp.zp_psf_n
                    metrics.zp_psf_colb = gzp.color_psf_coef
                    metrics.zp_psf_colc0 = gzp.color_psf_c0
                    metrics.zp_psf_surf = gzp.surface_psf_coef or None
            # After the calibration, so bit 128 never changes the reference stars.
            if psf is not None and not psf.failed:
                flag_psf_failures(table)
            result = dataclasses.replace(result, table=table)

            # After the calibration, which adds the Gaia matches.  Instrumental, so it is
            # recorded for uncalibrated frames too.
            apcor = aperture_correction(
                table, diameters=diameters, reference=ps.gaia_zp_aperture_arcsec,
                scale=scale, min_stars=ps.apcor_min_stars, sigma=ps.zp_sigma_clip,
                psf_energy=psf.encircled_energy if psf is not None else (),
            )
            metrics.apcor = apcor.values or None
            metrics.apcor_err = apcor.errors or None
            metrics.apcor_n = apcor.n
            metrics.apcor_meth = apcor.method

            flag = 0
            if solved:
                if result.n_sources < ps.min_sources:
                    flag |= int(FailFlag.FEW_SOURCES)
                if metrics.zp_meth == "none":
                    flag |= int(FailFlag.ZP_FAILED)
            if psf is not None and psf.failed:
                flag |= int(FailFlag.PSF_FAILED)

            clear_photometry_cards(header)
            if gzp is not None:
                for key, value, comment in gaia_zp.header_cards(gzp):
                    header[key] = (value, comment)
            for key, value, comment in photometry_cards(metrics, diameters=diameters, scale=scale):
                header[key] = (value, comment)
            if "FAILFLAG" in header:
                header["FAILFLAG"] = (int(header["FAILFLAG"]) & ~int(PHOTOMETRY_BITS)) | flag

            catalog_hdu = build_catalog_hdu(
                table, metrics, aperture_radii=ps.aperture_radii_arcsec, flux_unit=flux_unit
            )
            for key, value, comment in aperture_cards(diameters, scale):
                catalog_hdu.header[key] = (value, comment)
            catflags_hdu = dq_bintable()

            for name in ("CATALOG", "CATFLAGS"):
                while name in hdul:
                    del hdul[name]
            hdul.append(catalog_hdu)
            hdul.append(catflags_hdu)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_fits(out_path, hdul, overwrite=overwrite or in_place)

            # The delivered per-frame catalogue: astrometry-solved frames only.
            cat_path = catalog_file_path(out_path)
            if solved:
                catalog_uuid = str(uuid.uuid4())
                cat_hdul = build_catalog_file(
                    table, metrics, sci_header=header, image_shape=sci.shape,
                    diameters=diameters, scale=scale, flux_unit=flux_unit,
                    catalog_uuid=catalog_uuid,
                )
                write_fits(cat_path, cat_hdul, overwrite=True)
                row.update(status="ok", catalog_file=str(cat_path), catalog_uuid=catalog_uuid)
            else:
                row["status"] = "skipped"
                logger.info("%s: astrometry not solved; no catalogue file", path)
                if cat_path.exists():
                    logger.warning(
                        "%s: %s is left over from an earlier solved run", path, cat_path
                    )
            row.update(
                zpmeth=metrics.zp_meth, photomet=metrics.photomet, lim_mag5=metrics.lim_mag5
            )
            _set_failflag(row, flag)

    except Exception as exc:  # never let one frame's error abort the whole batch
        logger.error("photometry failed for %s: %s", path, exc)
        row["error"] = str(exc)
        row["status"] = "failed"
        _set_failflag(row, int(FailFlag.PHOT_FAILED))
        row["duration_s"] = time.monotonic() - start
        return row

    # The product write above already succeeded (this point is only reached
    # after a successful, non-dry-run write). The sibling CSV export is an
    # optional convenience layered on top of that already-written product,
    # so a failure here must never turn an already-successful frame into a
    # reported failure -- it gets its own try/except and only ever affects
    # the catalog_csv status field, never row["error"].
    if catalog_csv:
        csv_path = out_path.parent / f"{out_path.stem}_catalog.csv"
        try:
            flat = _flatten_aperture_columns_for_csv(result.table)
            # The CSV keeps its aperture-only layout: the forced stage writes the same one.
            flat.remove_columns([name for name in PSF_COLUMNS if name in flat.colnames])
            flat.write(csv_path, format="csv", overwrite=True)
            row["catalog_csv"] = str(csv_path)
        except Exception as exc:
            logger.warning("failed to write catalog CSV %s for %s: %s", csv_path, path, exc)

    row["duration_s"] = time.monotonic() - start
    return row


def _run(args: argparse.Namespace) -> int:
    settings = configure_from_args(args)
    settings = _settings_with_overrides(settings, args)

    paths = list(iter_fits_files(args.inputs, patterns=["*_proc.fits"], recursive=False))
    if not paths:
        logger.error("no _proc.fits files found among %s", args.inputs)
        return 2

    try:
        if args.instrument:
            profile = resolve_profile(name=args.instrument)
        else:
            profile = resolve_profile(header=read_header(paths[0], profile=None))
    except Exception as exc:
        logger.error("failed to resolve instrument profile: %s", exc)
        return 2

    outdir = Path(args.outdir) if args.outdir else None
    guard_stage_paths(
        settings,
        reads=[*paths, *([outdir] if outdir else [])],
        in_place=paths if args.in_place else (),
    )
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)

    logger.info("measuring photometry for %d frame(s)", len(paths))

    sample_header = read_header(paths[0], profile=None)
    naxis1 = int(sample_header.get("NAXIS1", 0) or 0)
    naxis2 = int(sample_header.get("NAXIS2", 0) or 0)
    per_worker_mb = (
        naxis1 * naxis2 * STAGE_BYTES_PER_PIXEL["photometry"] / (1024.0 * 1024.0)
        if naxis1 and naxis2
        else 0.0
    )
    nprocs = safe_worker_count(
        max(1, settings.runtime.nprocs),
        per_worker_mb,
        settings.runtime.memory_reserve_mb,
        stage="photometry",
    )

    psf_available = True
    if settings.photometry.psf and not settings.runtime.dry_run:
        missing = psf_tools_missing()
        if missing is not None:
            logger.warning("no PSF photometry in this run (PSF_FAILED): %s", missing)
            psf_available = False

    fn = functools.partial(
        _process_one,
        profile=profile,
        settings=settings,
        in_place=args.in_place,
        outdir=outdir,
        overwrite=args.overwrite,
        catalog_csv=args.catalog_csv,
        dry_run=settings.runtime.dry_run,
        psf_available=psf_available,
    )

    if settings.runtime.release_memory:
        release_memory("photometry.before_pool", level=logging.INFO)

    rows: list[dict[str, Any]] = []
    if nprocs > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        mp_queue: multiprocessing.Queue = mp_ctx.Queue()
        listener = log_listener(mp_queue)
        try:
            with _single_threaded_blas(), ProcessPoolExecutor(
                max_workers=nprocs,
                mp_context=mp_ctx,
                max_tasks_per_child=1,
                initializer=worker_log_config,
                initargs=(mp_queue, settings.runtime.loglevel),
            ) as pool:
                for row in pool.map(fn, paths):
                    rows.append(row)
                    if settings.runtime.release_memory:
                        release_memory("photometry.frame")
        finally:
            listener.stop()
    else:
        for path in paths:
            rows.append(fn(path))
            if settings.runtime.release_memory:
                release_memory("photometry.frame")

    status_dir = outdir if outdir is not None else paths[0].parent
    csv_path = status_dir / STATUS_CSV_NAME
    try:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("wrote status CSV: %s", csv_path)
    except OSError as exc:
        logger.error("failed to write status CSV: %s", exc)
        return 2

    n_ok = sum(1 for row in rows if row["error"] is None)
    logger.info("photometry complete: %d/%d frame(s) measured", n_ok, len(rows))
    log_peak_rss_summary("photometry")
    return 0


SUBCOMMAND = Subcommand(
    name="photometry",
    help="Measure photometry for _proc.fits products.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
