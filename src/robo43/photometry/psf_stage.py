"""The PSF step of the photometry stage: model, fit and contract columns of one frame.

:func:`measure_psf` runs the engine (:mod:`robo43.photometry.psfex`,
:mod:`robo43.photometry.psf`) on an already measured frame and appends the PSF
columns of ``docs/CONTRACT_lnapgdb.md`` section 5 to its catalogue table.  It never
raises for a frame the engine cannot handle: the columns are then NaN,
``FLAGS_PSF`` is 32 and the caller records ``FailFlag.PSF_FAILED``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from robo43.exceptions import ExternalToolError
from robo43.external import find_sextractor
from robo43.photometry.catalog import FLAG_PSF_FAILED
from robo43.photometry.psf import F_FAIL, fit_psf, spread_psf
from robo43.photometry.psfex import build_psf_model, find_psfex

if TYPE_CHECKING:
    from astropy.table import Table

    from robo43.config import PhotometrySettings

__all__ = ["PSF_COLUMNS", "PsfStage", "flag_psf_failures", "measure_psf", "psf_tools_missing"]

logger = logging.getLogger(__name__)

#: Every catalogue column this stage (and the PSF zero point) can add.
PSF_COLUMNS: tuple[str, ...] = (
    "FLUX_PSF", "FLUXERR_PSF", "MAG_PSF", "MAGERR_PSF", "FLAGS_PSF", "CHI2_CORE",
    "CHI2_STAMP", "NSRC_FIT", "SKY_FIT", "SPREAD_PSF", "MAG_PSF_CAL", "MAGERR_PSF_CAL",
    "ZPSRC_PSF",
)

#: SPREAD_PSF compares MAG_PSF with the aperture whose radius is closest to this.
_SPREAD_RADIUS_ARCSEC = 3.0

#: PSF card keyword -> CatalogMetrics field.
_CARD_FIELDS: dict[str, str] = {
    "PSFSOFT": "psf_soft",
    "PSFSOFTV": "psf_softv",
    "PSFNSTAR": "psf_nstar",
    "PSFFWHM": "psf_fwhm",
    "PSFCHI2": "psf_chi2",
    "PSFHS": "psf_hs",
}


@dataclass(frozen=True, eq=False)
class PsfStage:
    """The outcome of :func:`measure_psf`."""

    #: The input table plus the PSF columns.
    table: Table
    #: CatalogMetrics field -> value (only ``psf_soft`` when the PSF failed).
    metrics: dict[str, Any]
    failed: bool
    #: Encircled energy of the model (field centre) within each aperture, NaN for one
    #: larger than the model; empty without a model.
    encircled_energy: tuple[float, ...] = ()


def psf_tools_missing() -> str | None:
    """Why SExtractor/PSFEx cannot be run, or ``None`` when both are found."""
    try:
        find_sextractor()
        find_psfex()
    except ExternalToolError as exc:
        return str(exc)
    return None


def _with_columns(table: Table, columns: dict[str, np.ndarray]) -> Table:
    out = table.copy()
    for name, values in columns.items():
        dtype = {"FLAGS_PSF": np.int32, "NSRC_FIT": np.int16}.get(name, np.float32)
        out[name] = np.asarray(values).astype(dtype)
    return out


def _failed(table: Table) -> PsfStage:
    n = len(table)
    nan = np.full(n, np.nan)
    columns = {
        "FLUX_PSF": nan,
        "FLUXERR_PSF": nan,
        "MAG_PSF": nan,
        "MAGERR_PSF": nan,
        "FLAGS_PSF": np.full(n, F_FAIL),
        "CHI2_CORE": nan,
        "CHI2_STAMP": nan,
        "NSRC_FIT": np.zeros(n),
        "SKY_FIT": nan,
        "SPREAD_PSF": nan,
    }
    return PsfStage(_with_columns(table, columns), {"psf_soft": "psfex"}, True)


def _fit(
    sci: np.ndarray,
    err: np.ndarray,
    dq: np.ndarray,
    table: Table,
    *,
    scale: float,
    ps: PhotometrySettings,
) -> PsfStage:
    x = np.asarray(table["X_IMAGE"], dtype=np.float64) - 1.0
    y = np.asarray(table["Y_IMAGE"], dtype=np.float64) - 1.0
    diameters = ps.aperture_diameters_arcsec
    k = int(np.argmin([abs(d / 2.0 - _SPREAD_RADIUS_ARCSEC) for d in diameters]))
    model = build_psf_model(sci, dq, pixel_scale_arcsec=scale)
    result = fit_psf(
        sci,
        err,
        dq,
        x,
        y,
        model,
        pixel_scale_arcsec=scale,
        flux_guess=np.asarray(table["FLUX_APER"], dtype=np.float64)[:, k],
        max_neighbors=ps.psf_max_neighbors,
        edge_margin_px=ps.edge_margin_px,
    )
    mag, magerr = result.magnitudes(ps.instrumental_zp)
    spread = spread_psf(
        mag,
        np.asarray(table["MAG_APER"], dtype=np.float64)[:, k],
        diameters[k] / 2.0 / scale,
        model,
        x,
        y,
    )
    columns = {
        "FLUX_PSF": result.flux,
        "FLUXERR_PSF": result.flux_err,
        "MAG_PSF": mag,
        "MAGERR_PSF": magerr,
        "FLAGS_PSF": result.flags_psf,
        "CHI2_CORE": result.chi2_core,
        "CHI2_STAMP": result.chi2_stamp,
        "NSRC_FIT": result.nsrc_fit,
        "SKY_FIT": result.sky_fit,
        "SPREAD_PSF": spread,
    }
    metrics = {
        _CARD_FIELDS[key]: value for key, value, _ in model.header_cards(result.half_size)
    }
    energy = tuple(
        float(model.encircled_energy(d / 2.0 / scale))
        if d / 2.0 / scale <= model.half_size
        else float("nan")
        for d in diameters
    )
    return PsfStage(_with_columns(table, columns), metrics, False, energy)


def measure_psf(
    sci: np.ndarray,
    err: np.ndarray,
    dq: np.ndarray,
    table: Table,
    *,
    scale: float,
    ps: PhotometrySettings,
    name: str,
    available: bool = True,
) -> PsfStage:
    """PSF photometry of every source of ``table`` (the frame's aperture catalogue).

    ``available=False`` (the external tools are missing, already reported once by the
    caller) gives the failed result without a further message.
    """
    if not available:
        return _failed(table)
    try:
        return _fit(sci, err, dq, table, scale=scale, ps=ps)
    except Exception as exc:  # the aperture catalogue must survive any PSF failure
        logger.warning("PSF photometry failed for %s: %s", name, exc)
        return _failed(table)


def flag_psf_failures(table: Table) -> None:
    """Set catalogue ``FLAGS`` bit 128 on the sources whose own PSF fit failed (in place)."""
    failed = (np.asarray(table["FLAGS_PSF"]) & F_FAIL) != 0
    table["FLAGS"][failed] |= FLAG_PSF_FAILED
