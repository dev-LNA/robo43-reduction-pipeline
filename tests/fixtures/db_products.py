"""Synthetic ``db run`` output trees: masters, products and ``proc_status.csv``."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from robo43.calib.masks import build_mask
from robo43.calib.master import MasterFrame, input_cards
from robo43.cli.reduce import proc_filename
from robo43.config import CalibSettings
from robo43.products.catalog import CatalogMetrics
from tests.fixtures.synthetic_proc import SHAPE, noisy_frame, write_proc

FIELDS = (
    "path", "raw_name", "proc_code", "proc_status", "steps_applied", "steps_skipped", "error",
    "product_path", "wcs_solved", "astrom_rms_arcsec", "fwhm_arcsec", "zeropoint",
    "is_photometric", "duration_s",
)


class _Input:
    def __init__(self, path: str) -> None:
        self.path = Path(path)


def write_masters(
    calibdir: Path, *, bias_inputs: Sequence[str], flat_inputs: Sequence[str],
    rejected: Sequence[str] = (),
) -> None:
    """A master bias, a master R sky flat with its cold-pixel file, and ``mask.fits``."""
    calibdir.mkdir(parents=True, exist_ok=True)
    data = np.ones(SHAPE, dtype=np.float32)
    MasterFrame(
        data=data,
        header_cards=[
            ("NCOMBINE", len(bias_inputs), ""),
            ("COMBMETH", "median", ""),
            ("GAINVAL", "NONE", ""),
            ("OSCANLVL", 1001.5, ""),
            ("BIASNGT", "20251106,20251107", ""),
            ("CALFBACK", True, ""),
            *input_cards([_Input(p) for p in bias_inputs]),
        ],
    ).write(calibdir / "master_bias.fits", overwrite=True)
    MasterFrame(
        data=data,
        header_cards=[
            ("NCOMBINE", len(flat_inputs), ""),
            ("FLATKIND", "twilight", ""),
            ("FLATNREJ", len(rejected), ""),
            ("GAINVAL", 0.93, ""),
            ("REJFRAC", 0.01, ""),
            ("COLDPIX", "coldpix_R_sky.fits", ""),
            *input_cards([_Input(p) for p in flat_inputs], [_Input(p) for p in rejected]),
        ],
    ).write(calibdir / "master_flat_R_sky.fits", overwrite=True)
    cold = fits.ImageHDU(np.zeros(SHAPE, dtype=np.uint8), name="COLDPIX")
    cold.header["NCOLD"] = 7
    cold.header["FRCOLD"] = 0.001
    fits.HDUList([fits.PrimaryHDU(), cold]).writeto(
        calibdir / "coldpix_R_sky.fits", overwrite=True
    )
    build_mask(cold_pixel_mask=np.zeros(SHAPE, dtype=bool), settings=CalibSettings()).write(
        calibdir / "mask.fits", overwrite=True
    )


def sci_cards(config_hash: str) -> dict[str, Any]:
    return {
        "PIPEVER": "9.9", "PIPEGIT": "abc1234", "PIPECFG": config_hash,
        "PIPEDATE": "2025-11-09T10:00:00+00:00", "INSTPROF": "t80s", "INSTPVER": "3",
        "GAINVAL": 0.93, "GAINSRC": "measured", "GAINRN": 4.35, "MEDRAW": 1500.0,
        "OSCANLVL": 1002.0, "MEDBIAS": 3.0, "MEDFLAT": 480.0, "MEDCOSM": 479.0,
        "TRIMREG": "[1:96,1:80]", "DARKMETH": "none", "CALFBACK": False,
        "BIASFIL": "master_bias.fits", "DARKFIL": "NONE",
        "FLATFIL": "master_flat_R_sky.fits", "MASKFIL": "mask.fits",
        "CRNPIX": 12, "CRFRAC": 1.5e-6, "CRSOFT": "astroscrappy",
        "KWSRC1": "gain_setting=header:PG5_2", "KWSRC2": "binning=profile",
        "ASTRNSRC": 80, "ASTRNMAT": 60, "ASTRLODD": 250.0, "ASTRSIP": 3,
        "ASTRSERI": "5200", "ASTRRUNG": "narrow", "ASTRBLND": False,
        "ASTRSOFT": "astrometry", "ASTRSFTV": "4.3",
    }


def write_product(path: Path, *, config_hash: str, catalog: bool = True, **cards: Any) -> Path:
    write_proc(path, noisy_frame(1), extra={**sci_cards(config_hash), **cards})
    if catalog:
        metrics = CatalogMetrics(
            cat_soft="source-extractor", cat_softv="2.28", det_thrsh=1.5, n_sources=120,
            n_stars=90, n_clean=80, n_reject=5, n_satur=2, n_badpix=1, zp=23.1, zp_err=0.02,
            zp_nstar=40, zp_rms=0.05, zp_cat="gaia", zp_band="R", magsys="AB",
            photomet=True, aper_rad=(3.0, 6.0), aper_unit="arcsec", fwhm_pix=2.5,
            fwhm_arc=1.4, ellip=0.08, theta=12.0, sky_lev=480.0, sky_rms=22.0,
            sky_unit="electron", lim_mag3=21.5, lim_mag5=21.0, snr_lim=5.0,
        )
        header = metrics.to_header()
        header["EXTNAME"] = "CATALOG"
        with fits.open(path, mode="append") as hdul:
            hdul.append(fits.BinTableHDU(header=header))
    return path


def status_row(raw_path: str, product: Path | None, status: str = "reduced") -> dict[str, Any]:
    return {
        "path": raw_path,
        "raw_name": Path(raw_path).name,
        "proc_code": {"reduced": 0, "reduced_degraded": 3}.get(status, 4),
        "proc_status": status,
        "steps_applied": "overscan;bias;flat" if product else "",
        "steps_skipped": "",
        "error": "" if product else "boom",
        "product_path": str(product) if product else "",
        "duration_s": 12.5,
    }


def write_status(outdir: Path, status_rows: Sequence[dict[str, Any]]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "proc_status.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(status_rows)


def write_night(
    outdir: Path, raw_paths: Sequence[str], *, config_hash: str,
    bias_inputs: Sequence[str] = (), flat_inputs: Sequence[str] = (),
    rejected: Sequence[str] = (),
) -> list[Path]:
    """Masters, one product per raw path and the status table."""
    write_masters(
        outdir / "calib", bias_inputs=bias_inputs, flat_inputs=flat_inputs, rejected=rejected
    )
    products = [
        write_product(outdir / proc_filename(p), config_hash=config_hash) for p in raw_paths
    ]
    write_status(outdir, [status_row(p, q) for p, q in zip(raw_paths, products, strict=True)])
    return products
