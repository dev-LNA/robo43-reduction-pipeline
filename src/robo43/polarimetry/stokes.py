"""Least-squares Stokes parameters from the two beams of a dual-beam polarimeter.

For waveplate angle psi_i the normalised flux difference is

    z_i = (Fe_i - k Fo_i) / (Fe_i + k Fo_i)

with ``k`` the ratio of the two beam throughputs.  The modulation is

* half-wave:    z = Q cos(4 psi) + U sin(4 psi)
* quarter-wave: z = Q cos^2(2 psi) + U sin(2 psi) cos(2 psi) - V sin(2 psi)

(Magalhaes et al. 1984, 1996; Rodrigues, Cieslinski & Steiner 1998; the pccdpack
reduction package).  Summing the model over the positions gives

    k = (sum Fe / sum Fo) (1 - <m>) / (1 + <m>)

where ``<m>`` is the flux-weighted mean modulation.  It is zero for complete
half-wave cycles and Q/2 for complete quarter-wave cycles, so ``k`` is solved
together with the Stokes parameters.  ``k`` uses the positions that form complete
cycles; with no complete cycle it uses all positions (``n_cycles == 0``, to be
flagged ``INCOMPLETE_CYCLE``).

"e" is whichever beam the caller designates as extraordinary.  Swapping the beams
only flips the sign of Q, U and V.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from robo43.polarimetry.flags import SourceFlag

__all__ = [
    "Polarization",
    "StokesFit",
    "best_aperture",
    "fit_half_wave",
    "fit_quarter_wave",
    "linear_sigma_p",
    "polarization",
]

#: Condition number of the (column-normalised) design matrix including the constant
#: term that ``k`` is degenerate with, above which a position set is flagged.
MAX_CONDITION = 5.0

_K_TOL = 1e-6
_MAX_ITER = 50


@dataclass
class StokesFit:
    """Result of one fit (one star, one aperture).

    ``sigma_fit`` is the residual scatter of a single ``z``; ``sigma_z_photon`` the
    scatter expected from the flux errors, directly comparable with it.
    ``sigma_q/u/v`` follow from ``sigma_fit`` and the design matrix.  With no degree
    of freedom left (three half-wave positions, ``k`` included) ``sigma_fit`` is NaN
    and they follow from the flux errors.  ``sigma_photon`` is the
    photon-noise uncertainty of Q and U.  ``z`` and ``psi`` have one entry per
    input position, ``z`` being NaN where the fluxes are unusable; ``in_k`` marks
    the positions whose fluxes determine ``k`` (all False for a failed fit).
    """

    q: float
    u: float
    v: float | None
    sigma_q: float
    sigma_u: float
    sigma_v: float | None
    sigma_fit: float
    sigma_photon: float
    k: float
    n_pos: int
    chi2_red: float
    z: np.ndarray
    psi: np.ndarray
    sigma_z_photon: float = np.nan
    n_cycles: int = 0
    converged: bool = False
    ill_conditioned: bool = False
    n_iter: int = 0
    in_k: np.ndarray | None = None

    @property
    def p(self) -> float:
        """Degree of linear polarisation, sqrt(Q^2 + U^2)."""
        return float(np.hypot(self.q, self.u))

    @property
    def sigma_p(self) -> float:
        """Uncertainty of P propagated from sigma_q and sigma_u."""
        return linear_sigma_p(self.q, self.u, self.sigma_q, self.sigma_u)

    @property
    def flags(self) -> SourceFlag:
        """``INCOMPLETE_CYCLE`` and ``POOR_FIT`` (scatter above 3x photon noise)."""
        flag = SourceFlag.GOOD
        if self.n_cycles == 0:
            flag |= SourceFlag.INCOMPLETE_CYCLE
        if self.sigma_fit > 3 * self.sigma_z_photon:
            flag |= SourceFlag.POOR_FIT
        return flag


def linear_sigma_p(q: float, u: float, sigma_q: float, sigma_u: float) -> float:
    """Uncertainty of ``hypot(q, u)``; the mean of the two errors when it vanishes."""
    p = float(np.hypot(q, u))
    if p > 0:
        return float(np.hypot(q * sigma_q, u * sigma_u) / p)
    return float((sigma_q + sigma_u) / 2)


def _half_design(psi_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([np.cos(4 * psi_rad), np.sin(4 * psi_rad)])


def _quarter_design(psi_rad: np.ndarray) -> np.ndarray:
    c, s = np.cos(2 * psi_rad), np.sin(2 * psi_rad)
    return np.column_stack([c**2, s * c, -s])


def _cycle_members(psi_deg: np.ndarray, period: int) -> tuple[np.ndarray, int]:
    """Boolean selection of the positions forming complete cycles, and their number."""
    residue = np.rint(psi_deg / 22.5).astype(int) % period
    cycles = int(min(np.count_nonzero(residue == r) for r in range(period)))
    if cycles == 0:
        return np.ones(len(psi_deg), bool), 0
    selected = np.zeros(len(psi_deg), bool)
    for r in range(period):
        selected[np.flatnonzero(residue == r)[:cycles]] = True
    return selected, cycles


def _condition(design: np.ndarray) -> float:
    full = np.column_stack([np.ones(len(design)), design])
    norm = np.linalg.norm(full, axis=0)
    if np.any(norm < 1e-9):
        return np.inf
    return float(np.linalg.cond(full / norm))


def _failed(n_par: int, z: np.ndarray, psi: np.ndarray, n_pos: int, cycles: int) -> StokesFit:
    nan = float("nan")
    third = nan if n_par == 3 else None
    return StokesFit(
        q=nan, u=nan, v=third, sigma_q=nan, sigma_u=nan, sigma_v=third, sigma_fit=nan,
        sigma_photon=nan, k=nan, n_pos=n_pos, chi2_red=nan, z=z, psi=psi, n_cycles=cycles,
        ill_conditioned=True, in_k=np.zeros(len(psi), bool),
    )


def _fit(
    psi_deg: np.ndarray,
    f_e: np.ndarray,
    f_o: np.ndarray,
    err_e: np.ndarray,
    err_o: np.ndarray,
    design_function: Callable[[np.ndarray], np.ndarray],
    period: int,
) -> StokesFit:
    psi, f_e, f_o, err_e, err_o = (
        np.array(a, float).ravel() for a in (psi_deg, f_e, f_o, err_e, err_o)
    )
    if not psi.size == f_e.size == f_o.size == err_e.size == err_o.size:
        msg = "psi, fluxes and errors must have the same length"
        raise ValueError(msg)
    good = (
        np.isfinite(psi) & np.isfinite(f_e) & np.isfinite(f_o)
        & np.isfinite(err_e) & np.isfinite(err_o) & (f_e > 0) & (f_o > 0)
    )
    z_full = np.full(psi.size, np.nan)
    n = int(good.sum())
    n_par = 3 if period == 8 else 2
    fe, fo, se, so = f_e[good], f_o[good], err_e[good], err_o[good]
    if n < n_par + 1:
        return _failed(n_par, z_full, psi, n, 0)
    design = design_function(np.radians(psi[good]))
    members, cycles = _cycle_members(psi[good], period)
    condition = _condition(design)
    if np.linalg.matrix_rank(design) < n_par or not np.isfinite(condition) or condition > 1e8:
        return _failed(n_par, z_full, psi, n, cycles)
    pinv = np.linalg.pinv(design)
    raw = np.log(fe[members].sum() / fo[members].sum())

    def evaluate(log_k: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Residual of the k equation, with z and the parameters at this k."""
        k = np.exp(log_k)
        z = (fe - k * fo) / (fe + k * fo)
        params = pinv @ z
        intensity = (fe / k + fo)[members]
        mean = float(intensity @ (design[members] @ params) / intensity.sum())
        mean = float(np.clip(mean, -0.999, 0.999))
        return raw - np.log((1 + mean) / (1 - mean)) - log_k, z, params

    # Secant iteration on ln k; the first step is the plain fixed-point update.
    x0 = float(raw)
    f0, z, params = evaluate(x0)
    converged = abs(f0) < _K_TOL
    log_k = x0
    n_iter = 0
    x1 = x0 + f0
    while not converged and n_iter < _MAX_ITER:
        n_iter += 1
        f1, z, params = evaluate(x1)
        log_k = x1
        if abs(f1) < _K_TOL:
            converged = True
            break
        step = -f1 * (x1 - x0) / (f1 - f0) if f1 != f0 else f1
        x0, f0, x1 = x1, f1, x1 + float(np.clip(step, -1.0, 1.0))
    k = float(np.exp(log_k))

    residual = z - design @ params
    total = fe + k * fo
    var_z = (2 * k / total**2) ** 2 * ((fo * se) ** 2 + (fe * so) ** 2)
    cov_photon = (pinv * var_z) @ pinv.T
    dof = n - n_par - (cycles == 0)  # without a complete cycle k is fitted as well
    sigma_fit = float(np.sqrt(residual @ residual / dof)) if dof > 0 else np.nan
    cov = sigma_fit**2 * (pinv @ pinv.T) if dof > 0 else cov_photon
    sigma = np.sqrt(np.diag(cov))
    chi2 = float(np.sum(residual**2 / var_z) / dof) if dof > 0 and np.all(var_z > 0) else np.nan
    z_full[good] = z
    in_k = np.zeros(psi.size, bool)
    in_k[np.flatnonzero(good)[members]] = True
    third = n_par == 3
    return StokesFit(
        q=float(params[0]),
        u=float(params[1]),
        v=float(params[2]) if third else None,
        sigma_q=float(sigma[0]),
        sigma_u=float(sigma[1]),
        sigma_v=float(sigma[2]) if third else None,
        sigma_fit=sigma_fit,
        sigma_photon=float(np.sqrt((cov_photon[0, 0] + cov_photon[1, 1]) / 2)),
        k=k,
        n_pos=n,
        chi2_red=chi2,
        z=z_full,
        psi=psi,
        sigma_z_photon=float(np.sqrt(np.mean(var_z))),
        n_cycles=cycles,
        converged=bool(converged),
        ill_conditioned=bool(condition > MAX_CONDITION),
        n_iter=n_iter,
        in_k=in_k,
    )


def fit_half_wave(
    psi_deg: np.ndarray,
    f_e: np.ndarray,
    f_o: np.ndarray,
    err_e: np.ndarray,
    err_o: np.ndarray,
) -> StokesFit:
    """Fit Q and U of a half-wave sequence (see the module docstring).

    At least three usable positions are needed, otherwise the result is NaN.
    """
    return _fit(psi_deg, f_e, f_o, err_e, err_o, _half_design, 4)


def fit_quarter_wave(
    psi_deg: np.ndarray,
    f_e: np.ndarray,
    f_o: np.ndarray,
    err_e: np.ndarray,
    err_o: np.ndarray,
) -> StokesFit:
    """Fit Q, U and V of a quarter-wave sequence.

    ``<z>`` is not zero here, so ``k = (sum Fe / sum Fo)(1 - Q/2)/(1 + Q/2)`` (in
    its general form, see the module docstring) is iterated to a relative change
    below 1e-6, at most 50 times (Rodrigues, Cieslinski & Steiner 1998, A&A 335,
    979; pccdpack).  Position sets that separate V, Q and ``k`` badly, such as
    ``0-3, 8-11``, are flagged ``ill_conditioned``.
    """
    return _fit(psi_deg, f_e, f_o, err_e, err_o, _quarter_design, 8)


@dataclass
class Polarization:
    """Degree and angle of linear polarisation (scalars or arrays)."""

    p: np.ndarray | float
    sigma_p: np.ndarray | float
    p_debiased: np.ndarray | float
    theta_deg: np.ndarray | float
    sigma_theta: np.ndarray | float


def polarization(
    q: np.ndarray | float,
    u: np.ndarray | float,
    sigma: np.ndarray | float,
    *,
    theta0_deg: float = 0.0,
    sign: int = 1,
    q_inst: float = 0.0,
    u_inst: float = 0.0,
) -> Polarization:
    """P, debiased P and position angle from Q, U and the uncertainty of P.

    ``theta = theta0 + sign * atan2(U, Q) / 2`` in [0, 180) deg.  The debiased P
    is ``sqrt(P^2 - sigma^2)`` when ``P > sigma`` and 0 otherwise; ``sigma_theta``
    is ``28.65 deg * sigma / P``, 51.96 deg when ``P <= sigma`` (uniform angle).
    ``q_inst``/``u_inst`` (instrumental, in the instrument frame) are subtracted
    first.
    """
    if sign not in (-1, 1):
        msg = f"sign must be +1 or -1, not {sign!r}"
        raise ValueError(msg)
    q = np.asarray(q, float) - q_inst
    u = np.asarray(u, float) - u_inst
    sigma = np.asarray(sigma, float)
    p = np.hypot(q, u)
    with np.errstate(invalid="ignore", divide="ignore"):
        debiased = np.where(p > sigma, np.sqrt(np.clip(p**2 - sigma**2, 0, None)), 0.0)
        sigma_theta = np.where(p > sigma, 28.65 * sigma / p, 51.96)
        theta = np.mod(theta0_deg + sign * 0.5 * np.degrees(np.arctan2(u, q)), 180.0)
    theta = np.where(theta >= 180.0, 0.0, theta)
    undefined = ~(np.isfinite(p) & np.isfinite(sigma))
    debiased = np.where(undefined, np.nan, debiased)
    sigma_theta = np.where(undefined, np.nan, sigma_theta)
    return Polarization(
        p=p[()], sigma_p=sigma[()], p_debiased=debiased[()], theta_deg=theta[()],
        sigma_theta=sigma_theta[()],
    )


def best_aperture(sigma_p: np.ndarray) -> np.ndarray | int:
    """Index of the smallest finite ``sigma_p`` along the last (aperture) axis.

    ``-1`` where no aperture is finite.  A 1-D input gives an ``int``.
    """
    values = np.asarray(sigma_p, float)
    filled = np.where(np.isfinite(values), values, np.inf)
    index = np.where(np.isfinite(filled).any(axis=-1), np.argmin(filled, axis=-1), -1)
    return int(index) if index.ndim == 0 else index
