"""Tiny synthetic ``_proc.fits`` products for the coadd / colour tests (no real frames)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from robo43.products.dq import DQ_DTYPE
from robo43.products.mef import ReducedProduct

SHAPE = (80, 96)  # (ny, nx), deliberately not square
PIXEL_SCALE_ARCSEC = 1.0
SKY = 100.0
NOISE = 4.0


def make_wcs(
    shape: tuple[int, int] = SHAPE,
    *,
    shift: tuple[float, float] = (0.0, 0.0),
    crval: tuple[float, float] = (150.0, -10.0),
) -> WCS:
    """A TAN WCS; ``shift`` (dx, dy) moves the sky to ``+dx, +dy`` pixels (CRPIX shift)."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = list(crval)
    wcs.wcs.crpix = [shape[1] / 2.0 + 0.5 + shift[0], shape[0] / 2.0 + 0.5 + shift[1]]
    wcs.wcs.cdelt = [-PIXEL_SCALE_ARCSEC / 3600.0, PIXEL_SCALE_ARCSEC / 3600.0]
    wcs.wcs.radesys = "ICRS"
    wcs.wcs.equinox = 2000.0
    return wcs


def star_field(
    stars: Sequence[tuple[float, float, float]],
    *,
    shape: tuple[int, int] = SHAPE,
    fwhm: float = 3.0,
) -> np.ndarray:
    """Noise-free Gaussian stars ``(x, y, peak)`` (0-based pixel coordinates)."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    sigma = fwhm / 2.3548
    out = np.zeros(shape, dtype=np.float64)
    for x, y, peak in stars:
        out += peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2))
    return out


def write_proc(
    path: str | Path,
    sci: np.ndarray,
    *,
    err: np.ndarray | float | None = None,
    dq: np.ndarray | None = None,
    wcs: WCS | None = None,
    exptime: float | None = 60.0,
    obj: str | None = "Target",
    filt: str | None = "R",
    solved: bool = True,
    rms: float | None = 0.2,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a ``SCI``/``ERR``/``DQ`` product with the cards the coadd stage reads."""
    shape = sci.shape
    if err is None:
        err = NOISE
    err_arr = np.full(shape, err, dtype=np.float32) if np.isscalar(err) else np.asarray(err)
    dq_arr = np.zeros(shape, dtype=DQ_DTYPE) if dq is None else np.asarray(dq, dtype=DQ_DTYPE)
    header = fits.Header()
    header.update((wcs or make_wcs(shape)).to_header(relax=True))
    if exptime is not None:
        header["EXPTIME"] = exptime
    if obj is not None:
        header["OBJECT"] = obj
    if filt is not None:
        header["FILTER"] = filt
    header["ASTRSOLV"] = solved
    if rms is not None:
        header["ASTRRMS"] = rms
    header["ASTRSCL"] = PIXEL_SCALE_ARCSEC
    header["GAINVAL"] = 1.0
    for key, value in (extra or {}).items():
        header[key] = value
    product = ReducedProduct(
        sci=np.asarray(sci, dtype=np.float32), err=err_arr, dq=dq_arr, header=header
    )
    return product.write(path, overwrite=True)


def noisy_frame(
    seed: int,
    stars: Sequence[tuple[float, float, float]] = (),
    *,
    shape: tuple[int, int] = SHAPE,
    sky: float = SKY,
    noise: float = NOISE,
    fwhm: float = 3.0,
    gain_factor: float = 1.0,
) -> np.ndarray:
    """``gain_factor * (sky + stars)`` plus Gaussian noise of ``noise`` (output units)."""
    rng = np.random.default_rng(seed)
    clean = gain_factor * (sky + star_field(stars, shape=shape, fwhm=fwhm))
    return clean + rng.normal(0.0, noise, size=shape)
