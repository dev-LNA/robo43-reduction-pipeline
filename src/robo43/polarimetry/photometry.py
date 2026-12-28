"""Aperture photometry of the two beams and frame-to-frame shifts.

All coordinates are 0-based pixels ``(x, y)`` = (column, row) with integer values
at pixel centres (the photutils convention); add 1 for FITS/SExtractor pixels.

``photometry/forced.py`` measures at sky positions through a WCS; polarimetric
sequences have no WCS, so the pixel-position measurement lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from astropy.stats import sigma_clip
from photutils.aperture import CircularAperture
from scipy.spatial import cKDTree

from robo43.polarimetry.flags import SourceFlag
from robo43.products.dq import DQ, FATAL_FLAGS

__all__ = ["BeamPhotometry", "FrameShift", "frame_shift", "measure_beams"]

_MIN_SKY_PIXELS = 10


@dataclass
class BeamPhotometry:
    """Fluxes of ``n_pairs`` beam pairs in ``n_radii`` apertures.

    Fluxes, errors and flags have shape ``(n_pairs, n_radii)``; positions have
    shape ``(n_pairs, 2)``; sky levels (per pixel) have shape ``(n_pairs,)``.
    Flags are :class:`~robo43.polarimetry.flags.SourceFlag` bits.
    """

    flux_lower: np.ndarray
    err_lower: np.ndarray
    flux_upper: np.ndarray
    err_upper: np.ndarray
    xy_lower: np.ndarray
    xy_upper: np.ndarray
    flags_lower: np.ndarray
    flags_upper: np.ndarray
    sky_lower: np.ndarray
    sky_upper: np.ndarray


class FrameShift(NamedTuple):
    """``frame position = reference position + (dx, dy)``."""

    dx: float
    dy: float
    n_match: int


def _weights(
    x: float, y: float, radius: float, shape: tuple[int, int]
) -> tuple[tuple[slice, slice], np.ndarray, bool] | None:
    """Exact-overlap weights of a circle, its image slices, and whether it is clipped."""
    mask = CircularAperture((x, y), r=radius).to_mask(method="exact")
    large, small = mask.get_overlap_slices(shape)
    if large is None:
        return None
    weights = mask.data[small]
    clipped = weights.shape != mask.data.shape
    return large, weights, clipped


def _sky(
    image: np.ndarray,
    bad: np.ndarray,
    x: float,
    y: float,
    annulus: tuple[float, float],
    others: np.ndarray,
    mask_radius: float,
) -> tuple[float, float, int]:
    """Sigma-clipped median, standard deviation and pixel count of the annulus."""
    r_in, r_out = annulus
    ny, nx = image.shape
    x0, x1 = max(int(x - r_out) - 1, 0), min(int(x + r_out) + 2, nx)
    y0, y1 = max(int(y - r_out) - 1, 0), min(int(y + r_out) + 2, ny)
    if x0 >= x1 or y0 >= y1:
        return np.nan, np.nan, 0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - x, yy - y)
    use = (r >= r_in) & (r <= r_out) & ~bad[y0:y1, x0:x1]
    for ox, oy in others:
        use &= np.hypot(xx - ox, yy - oy) > mask_radius
    values = image[y0:y1, x0:x1][use]
    if values.size < _MIN_SKY_PIXELS:
        return np.nan, np.nan, int(values.size)
    kept = sigma_clip(values, sigma=3.0, maxiters=5, cenfunc="median", masked=False)
    return float(np.median(kept)), float(np.std(kept)), int(kept.size)


def _recentre(
    image: np.ndarray, bad: np.ndarray, x: float, y: float, sky: float, box: int
) -> tuple[float, float]:
    """Gaussian-windowed centroid; the input position is kept if it does not converge nearby."""
    sigma = box / 4.0
    cx, cy = x, y
    for _ in range(20):
        found = _weights(cx, cy, box / 2.0, image.shape)
        if found is None:
            return x, y
        slices, weights, _clipped = found
        yy, xx = np.mgrid[slices]
        data = np.where(bad[slices], 0.0, np.clip(image[slices] - sky, 0.0, None))
        w = weights * data * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        total = w.sum()
        if not total > 0:
            return x, y
        step_x = 2.0 * float((w * (xx - cx)).sum() / total)
        step_y = 2.0 * float((w * (yy - cy)).sum() / total)
        cx, cy = cx + step_x, cy + step_y
        if np.hypot(cx - x, cy - y) > box / 2.0:
            return x, y
        if np.hypot(step_x, step_y) < 0.005:
            break
    return cx, cy


def _aperture(
    image: np.ndarray,
    err: np.ndarray,
    bad: np.ndarray,
    saturated: np.ndarray,
    x: float,
    y: float,
    radius: float,
    sky: tuple[float, float, int],
) -> tuple[float, float, int]:
    """Sky-subtracted flux, its error and flags of one beam in one aperture.

    A bad pixel is replaced by its point-symmetric partner about the beam centre,
    or by the sky when that one is bad too.
    """
    level, sigma_sky, n_sky = sky
    found = _weights(x, y, radius, image.shape)
    if found is None or not np.isfinite(level):
        return np.nan, np.nan, int(SourceFlag.EDGE if found is None else SourceFlag.MASKED)
    slices, weights, clipped = found
    inside = weights > 0
    flag = 0
    if clipped:
        flag |= SourceFlag.EDGE
    if np.any(saturated[slices] & inside):
        flag |= SourceFlag.SATURATED
    data = image[slices].astype(float)
    variance = err[slices].astype(float) ** 2
    broken = bad[slices] & inside
    if broken.any():
        flag |= SourceFlag.MASKED
        rows, cols = np.nonzero(broken)
        mirror_y = np.rint(2 * y - (rows + slices[0].start)).astype(int)
        mirror_x = np.rint(2 * x - (cols + slices[1].start)).astype(int)
        usable = (
            (mirror_y >= 0) & (mirror_y < image.shape[0])
            & (mirror_x >= 0) & (mirror_x < image.shape[1])
        )
        usable[usable] = ~bad[mirror_y[usable], mirror_x[usable]]
        data[rows, cols] = level
        variance[rows, cols] = sigma_sky**2
        data[rows[usable], cols[usable]] = image[mirror_y[usable], mirror_x[usable]]
        variance[rows[usable], cols[usable]] = err[mirror_y[usable], mirror_x[usable]] ** 2
    area = float(weights[inside].sum())
    flux = float((weights[inside] * (data[inside] - level)).sum())
    total = float((weights[inside] * variance[inside]).sum()) + area**2 * sigma_sky**2 / n_sky
    return flux, float(np.sqrt(total)), int(flag)


def measure_beams(
    image: np.ndarray,
    err: np.ndarray,
    mask: np.ndarray | None,
    xy_lower: np.ndarray,
    xy_upper: np.ndarray,
    radii_px: np.ndarray,
    *,
    annulus: tuple[float, float],
    recentre: bool = True,
    recentre_box: int = 7,
    saturated: np.ndarray | None = None,
    other_xy: np.ndarray | None = None,
) -> BeamPhotometry:
    """Measure every beam of every pair in every aperture radius (pixels).

    ``mask`` is ``None``, a boolean bad-pixel image, or the integer ``DQ`` plane of
    a reduced product (fatal bits are bad pixels, ``DQ.SATURATED`` sets the
    saturation flag); ``saturated`` adds further saturated pixels.

    The sky of a beam is the 3-sigma clipped median of its annulus with every other
    beam (partner included, plus ``other_xy``) masked within ``r_out`` of its
    centre; if that leaves no sky, the mask radius shrinks to the largest
    aperture.  The error is ``sqrt(sum err^2 + area^2 sigma_sky^2 / n_sky)``.
    """
    image = np.asarray(image, float)
    err = np.asarray(err, float)
    radii = np.atleast_1d(np.asarray(radii_px, float))
    xy_lower = np.atleast_2d(np.asarray(xy_lower, float))
    xy_upper = np.atleast_2d(np.asarray(xy_upper, float))
    if image.shape != err.shape or xy_lower.shape != xy_upper.shape:
        msg = "image/err and lower/upper position arrays must have matching shapes"
        raise ValueError(msg)
    if not 0 < annulus[0] < annulus[1]:
        msg = f"bad sky annulus {annulus}"
        raise ValueError(msg)

    sat = np.zeros(image.shape, bool) if saturated is None else np.asarray(saturated, bool)
    bad = ~np.isfinite(image) | ~np.isfinite(err)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype == bool:
            bad |= mask
        else:
            bad |= (mask & int(FATAL_FLAGS)) != 0
            sat = sat | ((mask & int(DQ.SATURATED)) != 0)
    bad |= sat
    clean = np.where(np.isfinite(image), image, 0.0)

    n_pairs = len(xy_lower)
    centres = np.concatenate([xy_lower, xy_upper]) if n_pairs else np.empty((0, 2))
    finite = np.isfinite(centres).all(axis=1)
    if recentre:
        centres = centres.copy()
        start = centres[finite]
        for i in np.flatnonzero(finite):
            x, y = centres[i]
            others = start[np.hypot(*(start - (x, y)).T) > 0.5]
            level = _sky(clean, bad, x, y, annulus, others, annulus[1])[0]
            if np.isfinite(level):
                centres[i] = _recentre(clean, bad & ~sat, x, y, level, recentre_box)

    sources = centres[finite]
    if other_xy is not None and len(other_xy):
        extra = np.atleast_2d(np.asarray(other_xy, float))
        extra = extra[np.isfinite(extra).all(axis=1)]
        if len(sources):
            extra = extra[cKDTree(sources).query(extra)[0] > 2.0]
        sources = np.concatenate([sources, extra])

    shape = (2 * n_pairs, len(radii))
    flux = np.full(shape, np.nan)
    error = np.full(shape, np.nan)
    flags = np.zeros(shape, int)
    sky = np.full(2 * n_pairs, np.nan)
    for i, (x, y) in enumerate(centres):
        if not finite[i]:
            flags[i] = int(SourceFlag.EDGE)
            continue
        distance = np.hypot(*(sources - (x, y)).T)
        near = (distance > 0.5) & (distance <= 2 * max(annulus[1], radii.max()))
        others = sources[near]
        local = _sky(clean, bad, x, y, annulus, others, annulus[1])
        if not np.isfinite(local[0]):
            local = _sky(clean, bad, x, y, annulus, others, radii.max())
        sky[i] = local[0]
        for j, radius in enumerate(radii):
            flux[i, j], error[i, j], flags[i, j] = _aperture(
                clean, err, bad, sat, x, y, radius, local
            )
            if np.any(distance[near] < 2 * radius):
                flags[i, j] |= int(SourceFlag.PARTNER_CONTAMINATED)

    low, up = slice(0, n_pairs), slice(n_pairs, 2 * n_pairs)
    return BeamPhotometry(
        flux_lower=flux[low], err_lower=error[low], flux_upper=flux[up], err_upper=error[up],
        xy_lower=centres[low], xy_upper=centres[up], flags_lower=flags[low],
        flags_upper=flags[up], sky_lower=sky[low], sky_upper=sky[up],
    )


def frame_shift(
    ref_xy: np.ndarray,
    xy: np.ndarray,
    *,
    tol_px: float = 2.0,
    max_shift_px: float | None = None,
    max_sources: int = 50,
) -> FrameShift | None:
    """Shift of a frame relative to the reference from two source lists.

    Both lists must be ordered by decreasing brightness; the first
    ``max_sources`` of each are used.  Every source-to-reference displacement is a
    candidate and the one matching the most reference stars wins (the smallest
    shift on a tie), which also rejects the lower-to-upper beam alias: the true
    shift matches both beams.  ``None`` if either list is empty or no candidate is
    within ``max_shift_px``.
    """
    ref = np.asarray(ref_xy, float).reshape(-1, 2)
    new = np.asarray(xy, float).reshape(-1, 2)
    ref = ref[np.isfinite(ref).all(axis=1)][:max_sources]
    new = new[np.isfinite(new).all(axis=1)][:max_sources]
    if len(ref) == 0 or len(new) == 0:
        return None
    diff = (new[None, :, :] - ref[:, None, :]).reshape(-1, 2)
    owner = np.repeat(np.arange(len(ref)), len(new))
    if max_shift_px is not None:
        keep = np.hypot(*diff.T) <= max_shift_px
        diff, owner = diff[keep], owner[keep]
    if len(diff) == 0:
        return None
    neighbours = cKDTree(diff).query_ball_point(diff, tol_px)
    support = np.array([len(set(owner[found])) for found in neighbours])
    size = np.hypot(*diff.T)
    best = int(np.lexsort((size, -support))[0])
    found = np.array(neighbours[best])
    distance = np.hypot(*(diff[found] - diff[best]).T)
    closest: dict[int, int] = {}
    for index in found[np.argsort(distance, kind="stable")]:
        closest.setdefault(int(owner[index]), int(index))
    shift = diff[list(closest.values())].mean(axis=0)
    return FrameShift(float(shift[0]), float(shift[1]), len(closest))
