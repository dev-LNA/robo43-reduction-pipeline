"""Per-frame aperture correction (docs/CONTRACT_lnapgdb.md section 5a).

The aperture zero point is fitted against Gaia total magnitudes on the ``ZPAPER``
magnitudes (a fixed aperture, or ``MAG_AUTO``), so those are on the total scale.
``APCORn`` is what puts aperture ``n`` on that scale for a point source::

    APCORn = median(mag_ref - MAG_APER_n)        MAG_APER_TOT_n = MAG_APER_CAL_n + APCORn

with ``mag_ref`` the ``ZPAPER`` magnitude: negative for apertures smaller than the
reference one, positive for larger ones, exactly 0 for itself.  Nothing here changes a
catalogue column.

The median is over isolated, unflagged, high-S/N point sources (Gaia matches when there
are enough of them).  With too few, the curve of growth of the frame's PSF model is used;
without that, there is no correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from astropy.stats import mad_std
from scipy.spatial import cKDTree

from robo43.photometry.catalog import FLAG_PSF_FAILED

if TYPE_CHECKING:
    from collections.abc import Sequence

    from astropy.table import Table

__all__ = ["ApertureCorrection", "aperture_correction"]

#: Stars need FLUX/FLUXERR above this in the reference magnitude.
_SNR_MIN = 50.0
#: Point source: |SPREAD_PSF| below this (mag).
_SPREAD_MAX = 0.1
#: Without a usable SPREAD_PSF: FLUX_RADIUS at most this times the candidates' 25th percentile.
_SIZE_RATIO_MAX = 1.3
_CLIP_ITERATIONS = 5


@dataclass(frozen=True, slots=True)
class ApertureCorrection:
    """``APCORn``/``APCOREn`` of the first ``len(values)`` apertures of one frame."""

    #: ``empirical``, ``psf_cog`` or ``none``.
    method: str
    #: mag; empty with ``none``.  Shorter than the aperture list only with ``psf_cog``,
    #: when the largest apertures exceed the PSF model.
    values: tuple[float, ...] = ()
    #: Standard errors, mag; empty unless ``empirical``.
    errors: tuple[float, ...] = ()
    #: Stars in the median (0 unless ``empirical``).
    n: int = 0


def _stars(
    table: Table,
    good_flux: np.ndarray,
    ref_snr: np.ndarray,
    *,
    radius_px: float,
    min_stars: int,
) -> np.ndarray:
    """Indices of the point sources the empirical correction is measured on."""
    flags = np.asarray(table["FLAGS"], dtype=np.int64)
    base = good_flux & ((flags & ~FLAG_PSF_FAILED) == 0) & (ref_snr > _SNR_MIN)
    if "NIMAFLAGS_ISO" in table.colnames:
        base &= np.asarray(table["NIMAFLAGS_ISO"]) == 0

    # Isolated: no other detection, however faint or flagged, within the largest aperture.
    xy = np.column_stack(
        [np.asarray(table["X_IMAGE"], dtype=float), np.asarray(table["Y_IMAGE"], dtype=float)]
    )
    finite = np.isfinite(xy).all(axis=1)
    base &= finite
    if base.any():
        tree = cKDTree(xy[finite])
        index = np.flatnonzero(base)
        base[index] = tree.query_ball_point(xy[index], radius_px, return_length=True) == 1

    point = np.zeros(len(table), dtype=bool)
    if "SPREAD_PSF" in table.colnames:
        with np.errstate(invalid="ignore"):
            point = base & (np.abs(np.asarray(table["SPREAD_PSF"], dtype=float)) < _SPREAD_MAX)
    if np.count_nonzero(point) < min_stars:
        point = base
        if base.any() and "FLUX_RADIUS" in table.colnames:
            size = np.asarray(table["FLUX_RADIUS"], dtype=float)
            with np.errstate(invalid="ignore"):
                point = base & (size <= _SIZE_RATIO_MAX * np.nanpercentile(size[base], 25))

    if "GAIA_SOURCE_ID" in table.colnames:
        gaia = point & (np.asarray(table["GAIA_SOURCE_ID"]) >= 0)
        if np.count_nonzero(gaia) >= min_stars:
            point = gaia
    return np.flatnonzero(point)


def _clipped_median(diffs: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, int]:
    """``(median, standard error, stars)`` per column of ``diffs`` (stars x apertures).

    A star that is an outlier in any aperture is dropped from all of them, so one star
    count describes every value.
    """
    keep = np.ones(len(diffs), dtype=bool)
    for _ in range(_CLIP_ITERATIONS):
        median = np.median(diffs[keep], axis=0)
        scatter = mad_std(diffs[keep], axis=0)
        clipped = (np.abs(diffs - median) <= sigma * scatter + 1e-4).all(axis=1)
        if not clipped.any() or np.array_equal(clipped, keep):
            break
        keep = clipped
    n = int(np.count_nonzero(keep))
    return np.median(diffs[keep], axis=0), mad_std(diffs[keep], axis=0) / np.sqrt(n), n


def aperture_correction(
    table: Table,
    *,
    diameters: Sequence[float],
    reference: float,
    scale: float,
    min_stars: int,
    sigma: float,
    psf_energy: Sequence[float] = (),
) -> ApertureCorrection:
    """The aperture correction of one frame.

    Args:
        table: The pipeline's catalogue (vector ``*_APER`` columns).
        diameters: Aperture diameters, arcsec, in column order.
        reference: ``gaia_zp_aperture_arcsec``: one of ``diameters``, or 0 for ``MAG_AUTO``.
        scale: arcsec per pixel.
        min_stars: Fewest stars of an empirical correction.
        sigma: Clipping threshold.
        psf_energy: Encircled energy of the PSF model per aperture (NaN beyond the model);
            empty without a model.
    """
    none = ApertureCorrection("none")
    diameters = list(diameters)
    if reference and reference not in diameters:
        return none
    ref = diameters.index(reference) if reference else None

    if len(table):
        flux = np.asarray(table["FLUX_APER"], dtype=float)
        mag = np.asarray(table["MAG_APER"], dtype=float)
        if ref is None:
            ref_mag = np.asarray(table["MAG_AUTO"], dtype=float)
            ref_flux = np.asarray(table["FLUX_AUTO"], dtype=float)
            ref_err = np.asarray(table["FLUXERR_AUTO"], dtype=float)
        else:
            ref_mag, ref_flux = mag[:, ref], flux[:, ref]
            ref_err = np.asarray(table["FLUXERR_APER"], dtype=float)[:, ref]
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = np.where(ref_err > 0, ref_flux / ref_err, 0.0)
        good = np.isfinite(mag).all(axis=1) & np.isfinite(ref_mag)
        stars = _stars(
            table, good, snr, radius_px=max(diameters) / 2.0 / scale, min_stars=min_stars
        )
        if len(stars) >= min_stars:
            values, errors, n = _clipped_median(ref_mag[stars, None] - mag[stars], sigma)
            if n >= min_stars:
                return ApertureCorrection(
                    "empirical",
                    tuple(float(v) for v in values),
                    tuple(float(e) for e in errors),
                    n,
                )

    # The model has no Kron aperture, so there is no curve-of-growth value for MAG_AUTO.
    if ref is None or len(psf_energy) == 0:
        return none
    energy = np.asarray(psf_energy, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cog = 2.5 * np.log10(energy / energy[ref])
    usable = np.isfinite(cog)
    # Radii increase, so the apertures beyond the model are the last ones.
    count = len(cog) if usable.all() else int(np.argmin(usable))
    if count <= ref:
        return none
    return ApertureCorrection("psf_cog", tuple(float(v) for v in cog[:count]))
