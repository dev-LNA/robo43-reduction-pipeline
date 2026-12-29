"""PSF photometry at detected positions: relphot's joint linear stamp fit, one pass per frame.

Each source is fitted in a ``(2h+1)^2`` stamp (``h = ceil(2.2 FWHM)``, at most 17) by weighted
linear least squares: the PSF of the source and of every neighbouring source (fluxes free) plus a
three-parameter background plane. Weights come from the ``ERR`` plane, then one reweight with the
model's Poisson variance. Only the flux of the central source is kept. Port of
``relative-photometry/scripts/psf/psfphot.py``.

Not ported from relphot (they are forced-photometry, multi-frame passes):

* the companion search on the residual image ("peeling") and the static extra-source list;
* the per-star centroid refinement and the per-night fixed position offsets;
* the faint-star zero-point correction.

Simplified: the smooth position registration between the PSF model frame and the input positions
is solved by linearised least squares (relphot: grid search plus Nelder-Mead) with a polynomial
of degree 0-2 chosen by the number of stars (relphot: 1-3 by cross-validation). The poor-fit bit
compares ``CHI2_CORE`` with that of similarly bright stars of the same frame (relphot: the star's
own night median).

All pixel coordinates are **0-based** (``X_IMAGE - 1``). Fluxes are in the units of ``SCI``
(electrons). Everything here is a pure function of its arguments and starts no process.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from robo43.exceptions import PhotometryError
from robo43.photometry.psfex import PsfFailedError, PsfModel
from robo43.products.dq import DQ

__all__ = [
    "FLAGS_PSF_DOC",
    "PSF_BAD_BITS",
    "PsfFailedError",
    "PsfResult",
    "fit_psf",
    "spread_psf",
]

F_NEIGHBOUR, F_BLEND, F_SATURATED, F_EDGE, F_BADPIX, F_FAIL, F_POORFIT, F_NONPOS = (
    1, 2, 4, 8, 16, 32, 64, 128,
)  # fmt: skip

#: Meaning of the ``FLAGS_PSF`` bits (relphot's).
FLAGS_PSF_DOC: dict[int, str] = {
    F_NEIGHBOUR: "another source within 4 arcsec",
    F_BLEND: "another source within 1.4 arcsec (fitted as a blend)",
    F_SATURATED: "saturated or non-linear pixel within 4 arcsec",
    F_EDGE: "source centre within the edge margin",
    F_BADPIX: "defective pixel within 1 FWHM, or more than 20% of the stamp masked",
    F_FAIL: "fit failed",
    F_POORFIT: "poor fit: core chi2 far above that of similarly bright stars",
    F_NONPOS: "flux or error non-finite or <= 0",
}

#: Bits that disqualify a flux (relphot's mask 252), e.g. for the PSF zero point.
PSF_BAD_BITS = F_SATURATED | F_EDGE | F_BADPIX | F_FAIL | F_POORFIT | F_NONPOS

_DQ_SATNL = int(DQ.SATURATED | DQ.NONLINEAR)
_DQ_HARDBAD = int(DQ.HOT | DQ.DEAD | DQ.UNSTABLE | DQ.NO_DATA | DQ.BAD_COLUMN)
#: Pixels excluded from the fit (cosmic-ray pixels are excluded but not flagged).
_DQ_FITMASK = _DQ_SATNL | _DQ_HARDBAD | int(DQ.COSMIC_RAY)

_NEIGHBOUR_ARCSEC = 4.0
_BLEND_ARCSEC = 1.4
_MAX_HALF_SIZE = 17
_DUPLICATE_PX = 0.5

# Registration (position offset between the PSF model frame and the input positions).
_REG_GRID = 10
_REG_NMAX = 400
_REG_SNR = 50.0
_REG_MAXSHIFT = 1.5
_REG_ITERATIONS = 4
_REG_NMIN = (3, 8, 45)  # fewest kept stars for polynomial degree 0, 1, 2

# Poor-fit rule.
_POOR_NMIN = 30
_POOR_BIN = 100
_POOR_FLOOR = 1.5
_POOR_NSIGMA = 6.0


@dataclass(frozen=True, eq=False)
class PsfResult:
    """Per-source results, aligned with the input positions."""

    flux: np.ndarray
    flux_err: np.ndarray
    chi2_core: np.ndarray
    chi2_stamp: np.ndarray
    nsrc_fit: np.ndarray
    sky_fit: np.ndarray
    flags_psf: np.ndarray
    #: Registration offset (px) added to each input position before the fit.
    dx: np.ndarray
    dy: np.ndarray
    half_size: int
    fwhm_px: float
    n_registration_stars: int

    def magnitudes(self, zeropoint: float) -> tuple[np.ndarray, np.ndarray]:
        """``(MAG_PSF, MAGERR_PSF)`` for a zero point; NaN where the flux is not positive."""
        good = np.isfinite(self.flux) & (self.flux > 0)
        mag = np.full(self.flux.shape, np.nan)
        magerr = np.full(self.flux.shape, np.nan)
        mag[good] = zeropoint - 2.5 * np.log10(self.flux[good])
        magerr[good] = 2.5 / math.log(10.0) * self.flux_err[good] / self.flux[good]
        return mag, magerr


class _Stamp:
    """One fit window: the unmasked pixels, the PSF columns and the background plane."""

    def __init__(
        self,
        sci: np.ndarray,
        err: np.ndarray,
        dq: np.ndarray,
        x: float,
        y: float,
        half_size: int,
    ) -> None:
        ny, nx = sci.shape
        xi, yi = round(x), round(y)
        x0, x1 = max(xi - half_size, 0), min(xi + half_size + 1, nx)
        y0, y1 = max(yi - half_size, 0), min(yi + half_size + 1, ny)
        self.data = sci[y0:y1, x0:x1].astype(np.float64)
        self.err = err[y0:y1, x0:x1].astype(np.float64)
        self.dq = dq[y0:y1, x0:x1].astype(np.int64)
        self.xp = np.arange(x0, x1, dtype=np.float64)
        self.yp = np.arange(y0, y1, dtype=np.float64)
        gx, gy = np.meshgrid(self.xp, self.yp)
        self.r2 = (gx - x) ** 2 + (gy - y) ** 2
        self.good = (
            ((self.dq & _DQ_FITMASK) == 0)
            & np.isfinite(self.data)
            & np.isfinite(self.err)
            & (self.err > 0)
        )
        mask = self.good.ravel()
        self.index = mask
        self.values = self.data.ravel()[mask]
        self.sigma = self.err.ravel()[mask]
        self.gx = gx.ravel()[mask]
        self.gy = gy.ravel()[mask]
        self.background = np.stack(
            [np.ones(self.gx.size), (self.gx - x) / half_size, (self.gy - y) / half_size]
        )

    def columns(
        self, model: PsfModel, coefficients: np.ndarray, px: np.ndarray, py: np.ndarray
    ) -> np.ndarray:
        """PSF values at the unmasked pixels, shape ``(nsources, npix)``."""
        images = model.render(coefficients, self.xp, self.yp, px, py)
        return images.reshape(images.shape[0], -1)[:, self.index]


def _solve(
    design: np.ndarray, values: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted least squares of ``values`` on the rows of ``design``: solution, cov, residuals."""
    a = design.T * weight[:, None]
    b = values * weight
    ata = a.T @ a
    ata[np.diag_indices_from(ata)] *= 1.0 + 1e-9
    cov = np.linalg.inv(ata)
    solution = cov @ (a.T @ b)
    return solution, cov, b - a @ solution


def _free_shift(
    stamp: _Stamp, model: PsfModel, coefficients: np.ndarray, x: float, y: float
) -> tuple[float, float, float, float] | None:
    """Gauss-Newton offset of one isolated star: ``(dx, dy, flux S/N, chi2)`` or ``None``."""
    step = 0.05
    weight = 1.0 / stamp.sigma
    dx = dy = 0.0
    for _ in range(_REG_ITERATIONS):
        cx, cy = x + dx, y + dy
        shifted = stamp.columns(
            model,
            coefficients,
            np.array([cx, cx + step, cx - step, cx, cx]),
            np.array([cy, cy, cy, cy + step, cy - step]),
        )
        linear = np.vstack([shifted[:1], stamp.background])
        flux = _solve(linear, stamp.values, weight)[0][0]
        if not flux > 0:
            return None
        design = np.vstack(
            [
                linear,
                flux * (shifted[1] - shifted[2]) / (2 * step),
                flux * (shifted[3] - shifted[4]) / (2 * step),
            ]
        )
        move = _solve(design, stamp.values, weight)[0][-2:]
        if not np.isfinite(move).all():
            return None
        norm = float(np.hypot(*move))
        if norm > 0.5:
            move *= 0.5 / norm
        dx, dy = dx + float(move[0]), dy + float(move[1])
        if math.hypot(dx, dy) > _REG_MAXSHIFT:
            return None
        if norm < 0.01:
            break
    design = np.vstack([stamp.columns(model, coefficients, x + dx, y + dy), stamp.background])
    solution, cov, residual = _solve(design, stamp.values, weight)
    if not (cov[0, 0] > 0):
        return None
    return dx, dy, float(solution[0] / math.sqrt(cov[0, 0])), float(residual @ residual)


def _basis_2d(u: np.ndarray, v: np.ndarray, degree: int) -> np.ndarray:
    return np.stack([u ** (t - j) * v**j for t in range(degree + 1) for j in range(t + 1)], axis=1)


def _clipped_fit(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    keep = np.ones(values.size, dtype=bool)
    coefficient = np.zeros(design.shape[1])
    for _ in range(5):
        coefficient = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        residual = values - design @ coefficient
        scatter = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep]))) + 0.02
        clipped = np.abs(residual) < 3.0 * scatter
        if clipped.sum() < design.shape[1] + 2:
            break
        keep = clipped
    return coefficient


def _registration(
    sci: np.ndarray,
    err: np.ndarray,
    dq: np.ndarray,
    positions: np.ndarray,
    flux_guess: np.ndarray,
    isolated: np.ndarray,
    model: PsfModel,
    half_size: int,
) -> tuple[np.ndarray, int]:
    """Smooth offset field fitted to bright isolated stars: offsets ``(n, 2)`` and stars used."""
    offsets = np.zeros_like(positions)
    ny, nx = sci.shape
    x, y = positions[:, 0], positions[:, 1]
    with np.errstate(invalid="ignore"):
        inside = (x > half_size) & (y > half_size) & (x < nx - 1 - half_size)
        inside &= y < ny - 1 - half_size
    candidates = np.nonzero(isolated & inside & (flux_guess > 0))[0]
    if candidates.size == 0:
        return offsets, 0
    candidates = candidates[np.argsort(-flux_guess[candidates], kind="stable")]
    # Stratify over the detector: every cell's brightest first, then every cell's second, ...
    cell = (
        np.clip((x[candidates] / nx * _REG_GRID).astype(int), 0, _REG_GRID - 1) * _REG_GRID
        + np.clip((y[candidates] / ny * _REG_GRID).astype(int), 0, _REG_GRID - 1)
    )  # fmt: skip
    rank = np.zeros(candidates.size, dtype=int)
    for value in np.unique(cell):
        members = np.nonzero(cell == value)[0]
        rank[members] = np.arange(members.size)
    candidates = candidates[np.argsort(rank, kind="stable")]

    fits_ = []
    tried = 0
    for i in candidates:
        if tried >= _REG_NMAX:
            break
        stamp = _Stamp(sci, err, dq, x[i], y[i], half_size)
        if ((stamp.dq & _DQ_FITMASK) != 0).any() or not stamp.good.all():
            continue
        tried += 1
        try:
            shift = _free_shift(stamp, model, model.spline_coefficients(x[i], y[i]), x[i], y[i])
        except np.linalg.LinAlgError:
            continue
        if shift is not None and shift[2] > _REG_SNR:
            fits_.append((x[i], y[i], shift[0], shift[1], shift[3]))
    if len(fits_) < _REG_NMIN[0]:
        return offsets, 0
    table = np.array(fits_)
    # The better-fitting half: blends and extended objects bias the centroid.
    best = table[table[:, 4] <= np.quantile(table[:, 4], 0.5)]
    if best.shape[0] < _REG_NMIN[1]:
        best = table
    n = best.shape[0]
    median = np.median(best[:, 2:4], axis=0)
    degree = max(d for d, nmin in enumerate(_REG_NMIN) if n >= nmin)
    offsets[:] = median
    if degree:
        hx, hy = nx / 2.0, ny / 2.0
        design = _basis_2d((best[:, 0] - hx) / hx, (best[:, 1] - hy) / hy, degree)
        # Positions are clamped to the box of the calibration stars: no extrapolation.
        cx = np.clip(np.nan_to_num(x), best[:, 0].min(), best[:, 0].max())
        cy = np.clip(np.nan_to_num(y), best[:, 1].min(), best[:, 1].max())
        target = _basis_2d((cx - hx) / hx, (cy - hy) / hy, degree)
        field = np.column_stack(
            [target @ _clipped_fit(design, best[:, 2 + axis]) for axis in (0, 1)]
        )
        if np.abs(field).max() <= _REG_MAXSHIFT:
            offsets = field
    return offsets, n


def _rough_flux(sci: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Brightness proxy (5x5 box sum above the frame median) when no aperture flux is given."""
    ny, nx = sci.shape
    level = float(np.nanmedian(sci[::8, ::8]))
    flux = np.zeros(positions.shape[0])
    for i, (x, y) in enumerate(positions):
        if not (-0.5 <= x < nx - 0.5 and -0.5 <= y < ny - 0.5):
            continue
        xi, yi = round(x), round(y)
        box = sci[max(yi - 2, 0) : yi + 3, max(xi - 2, 0) : xi + 3]
        flux[i] = max(float(np.nansum(box - level)), 0.0)
    return flux


def _poor_fit(flux: np.ndarray, chi2_core: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """relphot's bit-64 rule for a single frame.

    ``rel = chi2_core / median chi2_core at that brightness``; poor when
    ``rel > max(1.5, 1 + 6 * robust sigma of rel)``. Needs at least 30 fitted stars.
    """
    poor = np.zeros(flux.size, dtype=bool)
    valid = ((flags & (F_FAIL | F_NONPOS)) == 0) & np.isfinite(chi2_core) & (chi2_core > 0)
    index = np.nonzero(valid)[0]
    if index.size < _POOR_NMIN:
        return poor
    index = index[np.argsort(flux[index], kind="stable")]
    logflux = np.log10(flux[index])
    bins = np.array_split(np.arange(index.size), max(1, index.size // _POOR_BIN))
    knots = np.array([np.median(logflux[b]) for b in bins])
    levels = np.array([np.median(chi2_core[index[b]]) for b in bins])
    rel = chi2_core[index] / np.interp(logflux, knots, levels)
    sigma = 1.4826 * np.median(np.abs(rel - np.median(rel)))
    poor[index[rel > max(_POOR_FLOOR, 1.0 + _POOR_NSIGMA * sigma)]] = True
    return poor


def fit_psf(
    sci: np.ndarray,
    err: np.ndarray,
    dq: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    model: PsfModel,
    *,
    pixel_scale_arcsec: float,
    fwhm_px: float | None = None,
    flux_guess: np.ndarray | None = None,
    max_neighbors: int = 30,
    stamp_halfsize: int | None = None,
    register: bool = True,
    edge_margin_px: float = 20.0,
) -> PsfResult:
    """PSF photometry of the sources at ``(x, y)`` (0-based pixels), one frame.

    ``x``/``y`` must hold **every** detected source: they are also each other's neighbours.
    ``fwhm_px`` sets the stamp size and core radius (default: the model's, as relphot);
    ``flux_guess`` (e.g. an aperture flux) ranks sources for the far-bright-neighbour rule and the
    registration. ``register=False`` fits at the input positions unchanged. A source that cannot
    be fitted gets NaN and bits 32 and 128; nothing is raised for individual sources.
    """
    sci = np.asarray(sci)
    err = np.asarray(err)
    dq = np.asarray(dq)
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if sci.ndim != 2 or sci.shape != err.shape or sci.shape != dq.shape:
        msg = f"sci/err/dq shape mismatch: sci={sci.shape}, err={err.shape}, dq={dq.shape}"
        raise PhotometryError(msg)
    if x.shape != y.shape:
        msg = f"x/y length mismatch: {x.size} != {y.size}"
        raise PhotometryError(msg)
    if not pixel_scale_arcsec > 0:
        msg = f"pixel_scale_arcsec must be positive, got {pixel_scale_arcsec}"
        raise PhotometryError(msg)

    ny, nx = sci.shape
    n = x.size
    fwhm = float(fwhm_px) if fwhm_px is not None else float(model.fwhm_px)
    if not (math.isfinite(fwhm) and fwhm > 0):
        msg = f"unusable PSF FWHM: {fwhm}"
        raise PsfFailedError(msg)
    if stamp_halfsize is None:
        half_size = min(_MAX_HALF_SIZE, max(4, math.ceil(2.2 * fwhm)))
    else:
        half_size = int(stamp_halfsize)
    r_flag = _NEIGHBOUR_ARCSEC / pixel_scale_arcsec
    r_core = fwhm
    r_chi = max(3.0, 1.2 * fwhm)

    flux = np.full(n, np.nan)
    flux_err = np.full(n, np.nan)
    chi2_core = np.full(n, np.nan)
    chi2_stamp = np.full(n, np.nan)
    sky_fit = np.full(n, np.nan)
    nsrc = np.zeros(n, dtype=np.int16)
    flags = np.zeros(n, dtype=np.int32)

    positions = np.column_stack([x, y])
    finite = np.isfinite(positions).all(axis=1)
    index = np.nonzero(finite)[0]
    flags[~finite] |= F_FAIL
    if flux_guess is None:
        guess = _rough_flux(sci, np.where(finite[:, None], positions, -1e9))
    else:
        guess = np.nan_to_num(np.asarray(flux_guess, dtype=np.float64).ravel(), nan=0.0)
        if guess.size != n:
            msg = f"flux_guess length mismatch: {guess.size} != {n}"
            raise PhotometryError(msg)
    offsets = np.zeros((n, 2))
    n_registration = 0
    tree = cKDTree(positions[index]) if index.size else None

    if tree is not None:
        for radius, bit in ((r_flag, F_NEIGHBOUR), (_BLEND_ARCSEC / pixel_scale_arcsec, F_BLEND)):
            count = tree.query_ball_point(positions[index], radius, return_length=True)
            flags[index[count > 1]] |= bit
        if register:
            isolated = np.zeros(n, dtype=bool)
            count = tree.query_ball_point(positions[index], half_size + 8.0, return_length=True)
            isolated[index[count == 1]] = True
            offsets, n_registration = _registration(
                sci, err, dq, positions, guess, isolated, model, half_size
            )

    fitted = positions + offsets
    sample = err[::50, ::50]
    sample = sample[np.isfinite(sample) & (sample > 0)]
    sigma_floor = float(np.median(sample)) if sample.size else 0.0
    reach = (half_size + _MAX_HALF_SIZE) * math.sqrt(2.0)

    for i in index:
        xs, ys = fitted[i]
        if not (-0.5 <= xs < nx - 0.5 and -0.5 <= ys < ny - 0.5):
            flags[i] |= F_FAIL | F_EDGE
            continue
        margin = edge_margin_px
        if xs < margin or ys < margin or xs > nx - 1 - margin or ys > ny - 1 - margin:
            flags[i] |= F_EDGE
        stamp = _Stamp(sci, err, dq, xs, ys, half_size)
        if ((stamp.dq & _DQ_SATNL) != 0)[stamp.r2 <= r_flag**2].any():
            flags[i] |= F_SATURATED
        defect = ((stamp.dq & _DQ_HARDBAD) != 0) | ~np.isfinite(stamp.data)
        if defect[stamp.r2 <= r_core**2].any() or (~stamp.good).mean() > 0.2:
            flags[i] |= F_BADPIX
        if (
            stamp.good.sum() < 0.25 * (2 * half_size + 1) ** 2
            or stamp.good[stamp.r2 <= 4.0].sum() < 5
        ):
            flags[i] |= F_FAIL
            continue

        near = index[np.asarray(tree.query_ball_point(positions[i], reach), dtype=np.int64)]
        delta = np.abs(fitted[near] - fitted[i])
        cheb = delta.max(axis=1)
        distance = np.hypot(delta[:, 0], delta[:, 1])
        bright = guess[near] > 30.0 * max(guess[i], 20.0 * sigma_floor)
        use = (cheb <= half_size + 6) | ((cheb <= half_size + _MAX_HALF_SIZE) & bright)
        use &= (distance > _DUPLICATE_PX) & (near != i)
        others = near[use][np.argsort(distance[use], kind="stable")][: max(max_neighbors - 1, 0)]
        members = np.concatenate([[i], others]).astype(np.int64)

        columns = stamp.columns(
            model, model.spline_coefficients(xs, ys), fitted[members, 0], fitted[members, 1]
        )
        # A neighbour with no light on any unmasked pixel would make the system singular.
        overlap = np.abs(columns).max(axis=1) > 1e-10
        if not overlap[0]:
            flags[i] |= F_FAIL
            continue
        columns = columns[overlap]
        k = columns.shape[0]
        design = np.vstack([columns, stamp.background])
        try:
            solution, _, _ = _solve(design, stamp.values, 1.0 / stamp.sigma)
            source = solution[:k] @ columns
            sky = solution[k:] @ stamp.background
            variance = np.maximum(stamp.sigma**2 - np.maximum(stamp.values - sky, 0.0), 1e-6)
            weight = 1.0 / np.sqrt(variance + np.maximum(source, 0.0))
            solution, cov, residual = _solve(design, stamp.values, weight)
        except np.linalg.LinAlgError:
            flags[i] |= F_FAIL
            continue
        value = solution[0]
        error = math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else math.nan
        if not (math.isfinite(value) and math.isfinite(error)):
            flags[i] |= F_FAIL
            continue
        flux[i] = value
        flux_err[i] = error
        chi2_stamp[i] = float(residual @ residual) / max(residual.size - (k + 3), 1)
        core = (stamp.gx - xs) ** 2 + (stamp.gy - ys) ** 2 <= r_chi**2
        if core.sum() > 3:
            chi2_core[i] = float(residual[core] @ residual[core]) / max(core.sum() - 1, 1)
        sky_fit[i] = solution[k]
        nsrc[i] = k

    with np.errstate(invalid="ignore"):
        nonpos = ~(np.isfinite(flux) & (flux > 0) & np.isfinite(flux_err) & (flux_err > 0))
    flags[nonpos] |= F_NONPOS
    flags[_poor_fit(flux, chi2_core, flags)] |= F_POORFIT

    return PsfResult(
        flux=flux,
        flux_err=flux_err,
        chi2_core=chi2_core,
        chi2_stamp=chi2_stamp,
        nsrc_fit=nsrc,
        sky_fit=sky_fit,
        flags_psf=flags,
        dx=offsets[:, 0].copy(),
        dy=offsets[:, 1].copy(),
        half_size=half_size,
        fwhm_px=fwhm,
        n_registration_stars=n_registration,
    )


def spread_psf(
    mag_psf: np.ndarray,
    mag_aper: np.ndarray,
    aper_radius_px: float,
    model: PsfModel,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> np.ndarray:
    """``SPREAD_PSF``: star/galaxy indicator in mag, ~0 for point sources, **< 0 for extended**.

    ``SPREAD_PSF = mag_total - MAG_PSF``, where ``mag_total = mag_aper + 2.5 log10(EE)`` is the
    aperture magnitude corrected to total with the encircled energy ``EE`` of the PSF model at the
    aperture radius (at each source's 0-based ``(x, y)``, or at the field centre). An extended
    source puts more light in the aperture than the PSF predicts from its PSF flux, so its total
    aperture magnitude is brighter (smaller) than ``MAG_PSF``. Both magnitudes must use the same
    zero point, and the aperture flux must be sky subtracted.
    """
    energy = model.encircled_energy(aper_radius_px, x, y)
    total = np.asarray(mag_aper, dtype=np.float64) + 2.5 * np.log10(energy)
    return total - np.asarray(mag_psf, dtype=np.float64)
