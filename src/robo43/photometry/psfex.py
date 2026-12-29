"""PSF modelling: SExtractor -> FITS-LDAC -> PSFEx, and the ``.psf`` model reader and renderer.

Port of relphot's T80S method (``relative-photometry/scripts/psf``: ``run_night.make_psf`` and
``psfphot.PSF``). The SExtractor/PSFEx configuration files under ``robo43/data/psf`` are verbatim
copies of relphot's ``psf.sex``, ``psf.param``, ``psfex.conf`` and ``default.conv``.

Differences from relphot: the input is the in-memory ``SCI``/``DQ`` planes of a robo43 reduced
frame (electrons), and stars touching a ``DQ.SATURATED``/``DQ.NONLINEAR`` pixel are removed from
the PSF sample through their LDAC ``FLAGS`` instead of relying on a per-telescope ``SATUR_LEVEL``.

Pixel coordinates in this module's public interface are **0-based** (numpy convention).
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from photutils.aperture import CircularAperture
from scipy import ndimage

from robo43.exceptions import ExternalToolError, PhotometryError
from robo43.external import find_sextractor, require
from robo43.products.dq import DQ
from robo43.provenance import package_data_path

logger = logging.getLogger(__name__)

__all__ = [
    "MINSN_LADDER",
    "PsfFailedError",
    "PsfModel",
    "bspline_weights",
    "build_psf_model",
    "find_psfex",
    "psfex_version",
]

#: PSFEx ``SAMPLE_MINSN`` values tried in turn until a usable model comes out.
MINSN_LADDER: tuple[int, ...] = (250, 400, 800)

_SATURATION_BITS = int(DQ.SATURATED | DQ.NONLINEAR)
#: Half-size (px) of the box around a detection searched for saturated pixels.
_SATURATION_BOX = 4
#: SExtractor ``FLAGS`` bit "saturated"; part of ``SAMPLE_FLAGMASK`` in psfex.conf.
_SEX_FLAG_SATURATED = 4
#: ``SATUR_LEVEL`` when the caller gives none: saturation then comes from DQ alone.
_NO_SATUR_LEVEL = 1e20


class PsfFailedError(PhotometryError):
    """No usable PSF model. The caller records ``FailFlag.PSF_FAILED`` and keeps the apertures."""


def find_psfex(explicit: str | None = None) -> str:
    """Locate the PSFEx executable (:class:`~robo43.exceptions.ExternalToolError` if absent)."""
    return require("psfex", (explicit,) if explicit else ("psfex",))


def psfex_version(exe: str | None = None) -> str | None:
    """Best-effort PSFEx version string, e.g. ``"3.24.2"``, or ``None``."""
    try:
        result = subprocess.run(
            [find_psfex(exe), "-v"], capture_output=True, text=True, timeout=10, check=False
        )
    except (ExternalToolError, OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"version\s+(\S+)", result.stdout or "")
    return match.group(1) if match else None


def bspline_weights(u: np.ndarray, n: int) -> np.ndarray:
    """Cubic B-spline weights of the sample coordinates ``u`` on an ``n``-coefficient grid.

    ``u`` has any shape; the result has shape ``u.shape + (n,)``. Taps falling outside the grid
    are dropped, so a coordinate more than two cells outside it gets all-zero weights.
    """
    u = np.asarray(u, dtype=np.float64)
    i0 = np.floor(u)
    t = u - i0
    taps = (
        np.stack(
            [
                (1.0 - t) ** 3,
                3.0 * t**3 - 6.0 * t**2 + 4.0,
                -3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0,
                t**3,
            ],
            axis=-1,
        )
        / 6.0
    )
    offset = np.arange(n) - (i0[..., None].astype(np.int64) - 1)
    inside = (offset >= 0) & (offset <= 3)
    weights = np.take_along_axis(taps, np.clip(offset, 0, 3), axis=-1)
    return np.where(inside, weights, 0.0)


@dataclass(frozen=True, eq=False)
class PsfModel:
    """A PSFEx model with ``PSF_SAMP = 1``: a polynomial-in-position image basis.

    ``basis`` has shape ``(nbasis, ny, nx)`` in PSFEx's monomial order (1, x, x^2, y, xy, y^2
    for degree 2); the variables are ``(position_1based - polzero) / polscale``. The object holds
    plain arrays only, so it pickles cheaply into worker processes.
    """

    basis: np.ndarray
    fwhm_px: float
    chi2: float
    n_accepted: int
    n_loaded: int
    poldeg: int = 0
    polzero: tuple[float, float] = (0.0, 0.0)
    polscale: tuple[float, float] = (1.0, 1.0)
    version: str | None = None
    _coefficients: np.ndarray = field(init=False, repr=False)
    _totals: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        basis = np.asarray(self.basis, dtype=np.float64)
        expected = (self.poldeg + 1) * (self.poldeg + 2) // 2
        if basis.ndim != 3 or basis.shape[0] != expected:
            msg = f"PSF basis of shape {basis.shape} does not match polynomial degree {self.poldeg}"
            raise PsfFailedError(msg)
        # The B-spline prefilter is linear, so it is applied once per basis plane.
        coefficients = np.stack(
            [ndimage.spline_filter(plane, order=3, mode="mirror") for plane in basis]
        )
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "_coefficients", coefficients)
        object.__setattr__(self, "_totals", basis.sum(axis=(1, 2)))

    @classmethod
    def read(cls, path: str | Path, *, version: str | None = None) -> PsfModel:
        """Read a PSFEx ``.psf`` file; :class:`PsfFailedError` if it is not a usable model."""
        try:
            with fits.open(path) as hdul:
                header = hdul[1].header
                n_accepted = int(header.get("ACCEPTED", 0))
                sampling = float(header.get("PSF_SAMP", 0.0))
                if n_accepted <= 0 or abs(sampling - 1.0) > 1e-6:
                    msg = f"unusable PSF model: ACCEPTED={n_accepted}, PSF_SAMP={sampling}"
                    raise PsfFailedError(msg)
                basis = np.array(hdul[1].data["PSF_MASK"][0], dtype=np.float64)
                if basis.ndim == 2:  # a position-independent model
                    basis = basis[None]
                return cls(
                    basis=basis,
                    fwhm_px=float(header["PSF_FWHM"]),
                    chi2=float(header["CHI2"]),
                    n_accepted=n_accepted,
                    n_loaded=int(header.get("LOADED", n_accepted)),
                    poldeg=int(header.get("POLDEG1", 0)),
                    polzero=(
                        float(header.get("POLZERO1", 0.0)),
                        float(header.get("POLZERO2", 0.0)),
                    ),
                    polscale=(
                        float(header.get("POLSCAL1", 1.0)),
                        float(header.get("POLSCAL2", 1.0)),
                    ),
                    version=version,
                )
        except (OSError, KeyError, IndexError, ValueError) as exc:
            msg = f"cannot read PSF model {path}: {exc}"
            raise PsfFailedError(msg) from exc

    @property
    def half_size(self) -> int:
        """Half-width (px) of the model support."""
        return (self.basis.shape[2] - 1) // 2

    def _terms(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Monomials at 0-based positions, shape ``(nbasis,) + x.shape``."""
        xn = (np.asarray(x, dtype=np.float64) + 1.0 - self.polzero[0]) / self.polscale[0]
        yn = (np.asarray(y, dtype=np.float64) + 1.0 - self.polzero[1]) / self.polscale[1]
        deg = self.poldeg
        return np.stack([xn**i * yn**j for j in range(deg + 1) for i in range(deg + 1 - j)])

    def image(self, x: float, y: float) -> np.ndarray:
        """Unit-sum PSF image of the model at position ``(x, y)``, centred on its central pixel."""
        terms = self._terms(x, y)
        return np.tensordot(terms, self.basis, axes=(0, 0)) / (terms @ self._totals)

    def spline_coefficients(self, x: float, y: float) -> np.ndarray:
        """Cubic B-spline coefficients of :meth:`image` at ``(x, y)``, for :meth:`render`."""
        terms = self._terms(x, y)
        return np.tensordot(terms, self._coefficients, axes=(0, 0)) / (terms @ self._totals)

    def render(
        self,
        coefficients: np.ndarray,
        xp: np.ndarray,
        yp: np.ndarray,
        px: np.ndarray,
        py: np.ndarray,
    ) -> np.ndarray:
        """PSFs centred at ``(px[k], py[k])`` sampled on pixels ``xp`` x ``yp``: ``(k, ny, nx)``."""
        ny, nx = coefficients.shape
        px = np.atleast_1d(np.asarray(px, dtype=np.float64))
        py = np.atleast_1d(np.asarray(py, dtype=np.float64))
        wx = bspline_weights(xp[None, :] - px[:, None] + (nx - 1) / 2.0, nx)
        wy = bspline_weights(yp[None, :] - py[:, None] + (ny - 1) / 2.0, ny)
        return np.matmul(np.matmul(wy, coefficients), wx.transpose(0, 2, 1))

    def stamp(self, x: float, y: float, half_size: int | None = None) -> np.ndarray:
        """Unit-sum ``(2h+1, 2h+1)`` stamp with the PSF centred at ``(x, y)``.

        The stamp's central pixel is ``(round(x), round(y))``; ``h`` defaults to the model support.
        """
        h = self.half_size if half_size is None else int(half_size)
        xi, yi = round(float(x)), round(float(y))
        xp = np.arange(xi - h, xi + h + 1, dtype=np.float64)
        yp = np.arange(yi - h, yi + h + 1, dtype=np.float64)
        out = self.render(self.spline_coefficients(x, y), xp, yp, x, y)[0]
        return out / out.sum()

    def encircled_energy(
        self,
        radius_px: float,
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fraction of the model flux within ``radius_px``, at ``(x, y)`` or the field centre."""
        ny, nx = self.basis.shape[1:]
        aperture = CircularAperture(((nx - 1) / 2.0, (ny - 1) / 2.0), float(radius_px))
        weight = aperture.to_mask(method="exact").to_image((ny, nx))
        inside = (self.basis * weight).sum(axis=(1, 2))
        x = self.polzero[0] - 1.0 if x is None else x
        y = self.polzero[1] - 1.0 if y is None else y
        terms = self._terms(x, y)
        return np.tensordot(inside, terms, axes=(0, 0)) / np.tensordot(
            self._totals, terms, axes=(0, 0)
        )

    def header_cards(self, half_size: int) -> list[tuple[str, object, str]]:
        """The contract's PSF cards (section 4.3); ``half_size`` is the fit's stamp half-size."""
        chi2 = self.chi2 if math.isfinite(self.chi2) else -1.0
        return [
            ("PSFSOFT", "psfex", "PSFEx model + robo43 stamp fit"),
            ("PSFSOFTV", self.version or "unknown", "PSFEx version"),
            ("PSFNSTAR", int(self.n_accepted), "stars accepted in the PSF model"),
            ("PSFFWHM", float(self.fwhm_px), "[px] PSF model FWHM"),
            ("PSFCHI2", float(chi2), "PSFEx reduced chi2"),
            ("PSFHS", int(half_size), "[px] PSF fit stamp half-size"),
        ]


def _flag_saturated(ldac: Path, dq: np.ndarray) -> None:
    """Set the SExtractor "saturated" flag on LDAC objects near a saturated/non-linear pixel."""
    bad = (dq.astype(np.int64) & _SATURATION_BITS) != 0
    if not bad.any():
        return
    near = ndimage.maximum_filter(bad.view(np.uint8), size=2 * _SATURATION_BOX + 1) > 0
    ny, nx = near.shape
    with fits.open(ldac, mode="update", memmap=False) as hdul:
        data = hdul["LDAC_OBJECTS"].data
        ix = np.clip(np.rint(data["X_IMAGE"] - 1.0).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.rint(data["Y_IMAGE"] - 1.0).astype(np.int64), 0, ny - 1)
        data["FLAGS"][near[iy, ix]] |= _SEX_FLAG_SATURATED


def _run(command: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
    )


def build_psf_model(
    sci: np.ndarray,
    dq: np.ndarray,
    *,
    pixel_scale_arcsec: float,
    saturation_e: float | None = None,
    sextractor_exe: str | None = None,
    psfex_exe: str | None = None,
    minsn_ladder: tuple[int, ...] = MINSN_LADDER,
    sextractor_timeout_s: float = 600.0,
    psfex_timeout_s: float = 120.0,
) -> PsfModel:
    """Build the PSFEx model of one reduced frame (``sci`` in electrons, background included).

    All intermediate files live in a temporary directory under ``$TMPDIR``, removed on return.
    Both tools run single-threaded, so frames may be processed in parallel. Any failure raises
    :class:`PsfFailedError`.
    """
    sci = np.asarray(sci)
    dq = np.asarray(dq)
    if sci.ndim != 2 or sci.shape != dq.shape:
        msg = f"sci/dq shape mismatch: sci={sci.shape}, dq={dq.shape}"
        raise PsfFailedError(msg)
    image = np.array(sci, dtype=np.float32)
    finite = np.isfinite(image)
    if not finite.any():
        msg = "frame has no finite pixel"
        raise PsfFailedError(msg)
    if not finite.all():
        image[~finite] = np.median(image[finite])

    try:
        sextractor = find_sextractor(sextractor_exe)
        psfex = find_psfex(psfex_exe)
        config = {
            name: str(package_data_path(f"psf/{name}"))
            for name in ("psf.sex", "psf.param", "default.conv", "psfex.conf")
        }
        with tempfile.TemporaryDirectory(prefix="robo43_psf_") as tmp:
            work = Path(tmp)
            fits.PrimaryHDU(data=image).writeto(work / "frame.fits")
            ldac = work / "frame.ldac"
            satur = _NO_SATUR_LEVEL if saturation_e is None else saturation_e
            result = _run(
                [
                    sextractor, "frame.fits",
                    "-c", config["psf.sex"],
                    "-PARAMETERS_NAME", config["psf.param"],
                    "-FILTER_NAME", config["default.conv"],
                    "-CATALOG_NAME", ldac.name,
                    "-PIXEL_SCALE", f"{pixel_scale_arcsec:.6f}",
                    "-SATUR_LEVEL", f"{satur:g}",
                ],
                work,
                sextractor_timeout_s,
            )  # fmt: skip
            if result.returncode != 0 or not ldac.is_file():
                msg = f"source-extractor failed (rc={result.returncode}): {result.stderr[-500:]}"
                raise PsfFailedError(msg)
            _flag_saturated(ldac, dq)

            model_path = work / "frame.psf"
            reason = "empty SAMPLE_MINSN ladder"
            for minsn in minsn_ladder:
                model_path.unlink(missing_ok=True)
                try:
                    _run(
                        [
                            psfex, ldac.name,
                            "-c", config["psfex.conf"],
                            "-PSF_DIR", ".",
                            "-SAMPLE_MINSN", str(minsn),
                        ],
                        work,
                        psfex_timeout_s,
                    )  # fmt: skip
                    return PsfModel.read(model_path, version=psfex_version(psfex))
                except subprocess.TimeoutExpired:
                    reason = f"psfex timed out after {psfex_timeout_s:.0f} s"
                except PsfFailedError as exc:
                    reason = str(exc)
                logger.info("PSFEx with SAMPLE_MINSN=%s gave no model: %s", minsn, reason)
            msg = f"no usable PSF model (SAMPLE_MINSN {minsn_ladder}): {reason}"
            raise PsfFailedError(msg)
    except (ExternalToolError, OSError, subprocess.SubprocessError, KeyError) as exc:
        msg = f"PSF model could not be built: {exc}"
        raise PsfFailedError(msg) from exc
