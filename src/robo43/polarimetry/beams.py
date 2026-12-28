"""Finding the two images of every star produced by the analyser.

The separation of the ordinary and extraordinary beams is measured on the data
(it changed during 2026 on Cam1) and never hard-coded.  Coordinates are 0-based
pixels ``(x, y)`` = (column, row).  A pair is ``(lower, upper)``: the upper beam
is at ``lower + (dx, dy)`` with ``dy > 0`` (``dx > 0`` when ``dy`` is zero).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree

__all__ = ["BeamOffset", "measure_beam_offset", "pair_beams"]


@dataclass(frozen=True)
class BeamOffset:
    """Displacement from the lower to the upper beam."""

    dx: float
    dy: float
    n_pairs: int
    scatter_px: float


def _greedy(
    distance: np.ndarray, first: np.ndarray, second: np.ndarray
) -> list[int]:
    """Indices of candidate pairs, closest first, using every source once."""
    used: set[int] = set()
    chosen: list[int] = []
    for index in np.argsort(distance, kind="stable"):
        a, b = int(first[index]), int(second[index])
        if a in used or b in used:
            continue
        used.update((a, b))
        chosen.append(int(index))
    return chosen


def _chance_threshold(mean: float, trials: float, max_fap: float, limit: int) -> int:
    """Smallest support that chance alignments reach with probability below ``max_fap``."""
    for n in range(1, limit + 2):
        if stats.poisson.sf(n - 1, mean) * trials < max_fap:
            return n
    return limit + 1


def measure_beam_offset(
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    *,
    min_sep_px: float,
    max_sep_px: float,
    bin_px: float = 1.0,
    flux_ratio: tuple[float, float] = (0.5, 2.0),
    min_pairs: int = 3,
    max_fap: float | None = 0.01,
    max_sources: int = 2000,
) -> BeamOffset | None:
    """Measure the dominant displacement between flux-matched sources.

    The displacement vectors of all pairs with ``flux_ratio`` and a separation in
    ``[min_sep_px, max_sep_px]`` are histogrammed (bin ``bin_px``, 3x3 window) and
    the peak is refined with the pairs within ``2 * bin_px`` of it, each source
    used once.

    ``None`` is returned when fewer than ``min_pairs`` pairs support the peak, or
    when a random field would reach that support with probability above
    ``max_fap`` (Poisson estimate).  For a field with very few stars pass
    ``min_pairs=1, max_fap=None`` and check the result against another sequence.
    """
    if not 0 <= min_sep_px < max_sep_px or bin_px <= 0:
        msg = "need 0 <= min_sep_px < max_sep_px and bin_px > 0"
        raise ValueError(msg)
    pos = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    flux = np.asarray(flux, float)
    good = np.isfinite(pos).all(axis=1) & np.isfinite(flux) & (flux > 0)
    pos, flux = pos[good], flux[good]
    if len(flux) > max_sources:
        keep = np.argsort(flux)[::-1][:max_sources]
        pos, flux = pos[keep], flux[keep]
    if len(flux) < 2:
        return None

    pairs = cKDTree(pos).query_pairs(max_sep_px, output_type="ndarray")
    if len(pairs) == 0:
        return None
    base = np.concatenate([pairs[:, 0], pairs[:, 1]])
    other = np.concatenate([pairs[:, 1], pairs[:, 0]])
    diff = pos[other] - pos[base]
    ratio = flux[other] / flux[base]
    ok = (
        (np.hypot(diff[:, 0], diff[:, 1]) >= min_sep_px)
        & (ratio >= flux_ratio[0])
        & (ratio <= flux_ratio[1])
    )
    base, other, diff = base[ok], other[ok], diff[ok]
    if len(diff) == 0:
        return None

    n_bins = int(np.ceil((max_sep_px + bin_px) / bin_px))
    edges = bin_px * np.arange(-n_bins, n_bins + 1)
    weight = np.minimum(flux[base], flux[other])
    counts = np.histogram2d(diff[:, 0], diff[:, 1], bins=(edges, edges))[0]
    bright = np.histogram2d(diff[:, 0], diff[:, 1], bins=(edges, edges), weights=weight)[0]
    counts = np.rint(ndimage.uniform_filter(counts, 3, mode="constant") * 9)
    bright = ndimage.uniform_filter(bright, 3, mode="constant")
    score = counts + 0.5 * bright / max(float(bright.max()), np.finfo(float).tiny)
    ix, iy = np.unravel_index(int(np.argmax(score)), score.shape)
    seed = np.array([edges[ix] + bin_px / 2, edges[iy] + bin_px / 2])

    def refine(start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centre = start
        members = np.empty((0, 2))
        for _ in range(4):
            distance = np.hypot(*(diff - centre).T)
            near = np.flatnonzero(distance <= 2 * bin_px)
            if near.size == 0:
                return centre, members
            chosen = near[_greedy(distance[near], base[near], other[near])]
            members = diff[chosen]
            centre = members.mean(axis=0)
        return centre, members

    centre, members = refine(seed)
    if centre[1] < -0.5 * bin_px or (abs(centre[1]) <= 0.5 * bin_px and centre[0] < 0):
        centre, members = refine(-centre)

    n_pairs = len(members)
    threshold = min_pairs
    if max_fap is not None:
        window = np.pi * (2 * bin_px) ** 2
        half_annulus = np.pi * (max_sep_px**2 - min_sep_px**2) / 2
        mean = (len(diff) / 2) * window / half_annulus
        trials = max(half_annulus / window, 1.0)
        threshold = max(min_pairs, _chance_threshold(mean, trials, max_fap, len(flux)))
    if n_pairs < max(threshold, 1):
        return None
    scatter = float(np.sqrt(np.mean(np.sum((members - centre) ** 2, axis=1))))
    return BeamOffset(float(centre[0]), float(centre[1]), n_pairs, scatter)


def pair_beams(
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    offset: BeamOffset | tuple[float, float],
    *,
    tol_px: float = 2.0,
    flux_ratio: tuple[float, float] = (0.5, 2.0),
) -> list[tuple[int, int]]:
    """Pair sources separated by ``offset``; return ``[(i_lower, i_upper), ...]``.

    ``flux_ratio`` bounds ``flux[upper] / flux[lower]``.  Closest matches are
    assigned first and every source is used at most once.  Indices refer to the
    input arrays and the list is sorted by ``i_lower``.
    """
    if isinstance(offset, BeamOffset):
        dx, dy = offset.dx, offset.dy
    else:
        dx, dy = offset
    pos = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    flux = np.asarray(flux, float)
    good = np.flatnonzero(np.isfinite(pos).all(axis=1) & np.isfinite(flux) & (flux > 0))
    if good.size < 2:
        return []
    tree = cKDTree(pos[good])
    neighbours = tree.query_ball_point(pos[good] + np.array([dx, dy]), tol_px)
    lower: list[int] = []
    upper: list[int] = []
    distance: list[float] = []
    for i, found in enumerate(neighbours):
        a = int(good[i])
        for j in found:
            b = int(good[j])
            if a == b or not flux_ratio[0] <= flux[b] / flux[a] <= flux_ratio[1]:
                continue
            lower.append(a)
            upper.append(b)
            distance.append(float(np.hypot(*(pos[b] - pos[a] - (dx, dy)))))
    if not lower:
        return []
    chosen = _greedy(np.array(distance), np.array(lower), np.array(upper))
    return sorted((lower[i], upper[i]) for i in chosen)
