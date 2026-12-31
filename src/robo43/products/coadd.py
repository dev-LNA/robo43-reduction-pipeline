"""Coadd (stack) reduced products into one deeper image -- ``robo43 coadd``.

Replaces the legacy ``src/coadd_frames.py`` (interface contract section 4.5, Appendix A
bugs 9, 32-36).  The sequence is:

1. **Select** (:func:`read_frame_info`, :func:`plan_groups`): frames are grouped by
   normalised ``(OBJECT, FILTER)``; unsolved frames and frames whose astrometric RMS exceeds
   the limit are skipped and the reason is logged.  A missing ``OBJECT`` is tolerated.
2. **Reference**: one reference WCS, chosen explicitly (:func:`choose_reference`: best RMS, or a
   named file).  *Every* frame, the reference included, is reprojected exactly once onto its grid.
3. **Reproject** SCI, ERR and a bad-pixel plane in one bilinear pass and the DQ plane by nearest
   neighbour (:func:`reproject_arrays`); the reprojected planes go to disk-backed arrays, so
   resident memory does not grow with the number of frames.
4. **Scale** each frame to the reference flux level (``exptime``, ``starflux`` or ``none``).
5. **Noise**: per-frame noise from a source-masked, sigma-clipped, high-passed background
   (:func:`_frame_noise`); it rescales the per-pixel ``ERR`` of the reprojected frame, which
   also absorbs the noise reduction that interpolation causes.
6. **Combine** (:func:`combine_blocks`) in row blocks: per-pixel rejection of outliers along the
   stack axis (cosmic rays, satellite trails; rejects get ``DQ.CLIPPED``), then the
   inverse-variance-weighted mean.  The clip statistic uses each pixel's own noise model
   (``ERR``, plus a small relative floor) rather than the cross-frame standard deviation of
   :func:`robo43.calib.combine.sigma_clip_stack`: the latter can never reject a single outlier
   among fewer than ~10 frames and ignores that the frames have different depths.  Block sizing
   is :func:`robo43.calib.combine.row_block_size`.
7. **Sky subtraction** is opt-in (``coadd.sky_subtract``): a source-masked ``Background2D``
   (:func:`robo43.photometry.catalog.estimate_sky_background`), never a whole-frame median.

Flux units of the product: ``SCI`` is the weighted *mean* image, in the units of one input frame
as if it had been exposed for ``EXPREF`` seconds (the reference frame's ``EXPTIME``; absent for
``scale_by = "none"``), so saturation levels and the photometric zero point keep their meaning;
the count rate is ``SCI / EXPREF``.  ``TEXPTIME`` is the sum of the ``EXPTIME`` of *every* frame
in the stack (legacy bug 34 left the seed frame out); ``NCOMBINE`` is their number.  ``EXPTIME``
itself is not written (contract: replaced by ``TEXPTIME``).  An ``EXPMAP`` extension holds the
exposure time (s) that actually entered each pixel.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import re
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.nddata.utils import NoOverlapError
from astropy.stats import SigmaClip, sigma_clipped_stats
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from reproject import reproject_interp
from scipy import ndimage

from robo43.calib.combine import row_block_size
from robo43.exceptions import ProductError
from robo43.instruments.keywords import DEFAULT_KEYWORD_ALIASES
from robo43.instruments.profile import resolve_profile
from robo43.io.fits_io import read_header, write_fits
from robo43.products.dq import DQ, DQ_DTYPE, FATAL_FLAGS
from robo43.products.mef import ReducedProduct, coadd_cards
from robo43.provenance import apply_cards, provenance_cards

if TYPE_CHECKING:
    from robo43.config import Settings

__all__ = [
    "CLIP_FLOOR_FRAC",
    "CoaddMember",
    "CoaddResult",
    "FrameInfo",
    "GroupPlan",
    "choose_reference",
    "coadd_frames",
    "combine_blocks",
    "cutout_grid",
    "detect_stars",
    "frame_grid",
    "normalise_filter",
    "normalise_object",
    "output_name",
    "plan_groups",
    "read_frame_info",
    "read_wcs",
    "reproject_arrays",
    "rms_limit",
    "select_frames",
]

logger = logging.getLogger(__name__)

UNKNOWN = "UNKNOWN"

#: Default relative systematic floor of the outlier test: a pixel is only rejected when it is
#: ``reject_sigma`` times ``sqrt(ERR**2 + (floor * |median|)**2)`` from the stack median.  Bright
#: stars differ between frames by more than their Poisson noise (seeing, flux scaling), and
#: without the floor those cores would be clipped.
CLIP_FLOOR_FRAC = 0.03

#: A reprojected pixel is bad when more than this weight of bad input pixels fed it.  Above
#: floating-point noise (an identity reprojection leaks ~1e-12 of the neighbours) yet small
#: enough that a saturated core cannot contaminate a good neighbour.
_BAD_WEIGHT_MAX = 1e-3

#: Row-block working-set factor: the block stack, its noise plane, the keep mask and the
#: temporaries are ~4x the "2 copies" that :func:`row_block_size` assumes.
_BLOCK_MEMORY_FACTOR = 4.0

_STARFLUX_MIN_STARS = 3
_STARFLUX_MAX_STARS = 300
_STAR_NSIGMA = 10.0
_HP_SIGMA_PX = 8.0  # high-pass scale for the noise estimate
_DET_SIGMA_PX = 2.0  # smoothing for source detection
_SRC_NSIGMA = 3.0
_SRC_GROW_PX = 3
_SAMPLE_MAX = 2_000_000

_FILTER_NOISE_TOKENS = frozenset(
    {"bessel", "bessell", "johnson", "cousins", "sdss", "filter", "band"}
)
_FILTER_NOISE_SUFFIX = re.compile(r"(?i)(bessell?|johnson|cousins|sdss)$")
_WCS_KEY = re.compile(
    r"^(WCSAXES|CTYPE\d|CRVAL\d|CRPIX\d|CDELT\d|CROTA\d|CUNIT\d|CD\d_\d|PC\d_\d|PV\d+_\d+"
    r"|LONPOLE|LATPOLE|RADESYS|EQUINOX|(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+))$"
)
_DROP_KEYS = frozenset({"CHECKSUM", "DATASUM", "BSCALE", "BZERO", "BLANK", "EXTNAME"})
#: Identity cards of one input product; a coadd must not claim them.
_DROP_KEYS |= {"RAWFILE", "RAWPATH", "PRODUUID", "PRODSUPR", "PROCSTAT", "FAILFLAG", "PIPETAG"}
_DROP_KEYS |= {f"{p}{s}" for p in ("BIAS", "DARK", "FLAT", "MASK") for s in ("UUID", "SHA")}


# ---------------------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------------------


def normalise_filter(raw: object) -> str:
    """Canonical grouping key of a ``FILTER`` value: ``B-Bessel``, ``B-Bessell`` and ``B`` all map
    to ``"B"``.  Case, separators and a trailing system name (Bessel(l), Johnson, Cousins, SDSS)
    are ignored; a missing or blank value maps to ``"UNKNOWN"``."""
    if raw is None:
        return UNKNOWN
    text = str(raw).strip()
    if not text or text.upper() in {"NONE", "UNKNOWN", "N/A"}:
        return UNKNOWN
    tokens = [t for t in re.split(r"[\s_\-]+", text) if t]
    kept = [t for t in tokens if t.casefold() not in _FILTER_NOISE_TOKENS] or tokens
    joined = "".join(kept)
    stripped = _FILTER_NOISE_SUFFIX.sub("", joined)
    key = re.sub(r"[^0-9A-Za-z.+]", "", stripped or joined)
    return key.upper() or UNKNOWN


def normalise_object(raw: object, settings: Settings) -> str:
    """Canonical grouping key of an ``OBJECT`` value (``settings.targets`` aliases applied);
    a missing or blank value maps to ``"unknown"`` instead of raising (legacy bug 33)."""
    if raw is None:
        return UNKNOWN.lower()
    text = re.sub(r"[\s_]+", " ", str(raw)).strip()
    if not text:
        return UNKNOWN.lower()
    return settings.targets.canonical_target(text) or UNKNOWN.lower()


def output_name(object_key: str, filter_key: str) -> str:
    """File name of a group's coadd product: ``<OBJECT>_<FILTER>_coadd.fits``."""
    obj = re.sub(r"[^0-9A-Za-z]+", "", object_key).upper() or UNKNOWN
    filt = re.sub(r"[^0-9A-Za-z.+]+", "", filter_key) or UNKNOWN
    return f"{obj}_{filt}_coadd.fits"


# ---------------------------------------------------------------------------------------------
# frame selection
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrameInfo:
    """What the selection step needs from one ``_proc.fits`` primary header (no pixels)."""

    path: Path
    object_key: str
    object_raw: str | None
    filter_key: str
    filter_raw: str | None
    exptime: float | None
    solved: bool
    rms_arcsec: float
    shape: tuple[int, int]  # (ny, nx)

    @property
    def group(self) -> tuple[str, str]:
        return (self.object_key, self.filter_key)


def _first_card(header: fits.Header, field: str) -> Any:
    for key in DEFAULT_KEYWORD_ALIASES.get(field, ()):
        if key in header:
            return header[key]
    return None


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def read_frame_info(path: str | Path, settings: Settings) -> FrameInfo:
    """Read the selection metadata of one product from its primary header."""
    path = Path(path)
    header = read_header(path, profile=None)
    object_raw = _first_card(header, "object")
    filter_raw = _first_card(header, "filter")
    rms = _as_float(header.get("ASTRRMS"))
    return FrameInfo(
        path=path,
        object_key=normalise_object(object_raw, settings),
        object_raw=None if object_raw is None else str(object_raw),
        filter_key=normalise_filter(filter_raw),
        filter_raw=None if filter_raw is None else str(filter_raw),
        exptime=_as_float(_first_card(header, "exptime")),
        solved=header.get("ASTRSOLV") is True,
        rms_arcsec=float("nan") if rms is None else rms,
        shape=(int(header.get("NAXIS2", 0) or 0), int(header.get("NAXIS1", 0) or 0)),
    )


def profile_rms_max(path: str | Path, instrument: str | None = None) -> float | None:
    """``rms_max_arcsec`` of the instrument profile named ``instrument``, else of the one matching
    the header of ``path`` (as ``robo43 astrometry`` resolves it); ``None`` when neither works."""
    try:
        if instrument:
            return resolve_profile(name=instrument).rms_max_arcsec
        return resolve_profile(header=read_header(path, profile=None)).rms_max_arcsec
    except Exception as exc:
        logger.warning("no instrument profile for %s: %s", path, exc)
        return None


def rms_limit(settings: Settings, profile_rms_max_arcsec: float | None = None) -> float:
    """The astrometric RMS limit (arcsec): ``coadd.astrom_rms_max_arcsec``, else the astrometry
    stage's own ``astrometry.rms_max_arcsec`` (see :meth:`Settings.astrometry_for`)."""
    explicit = settings.coadd.astrom_rms_max_arcsec
    if explicit is not None:
        return float(explicit)
    return float(settings.astrometry_for(profile_rms_max_arcsec).rms_max_arcsec)


def select_frames(
    infos: Sequence[FrameInfo], *, rms_max: float, exptime_min: float | None = None
) -> tuple[list[FrameInfo], list[tuple[FrameInfo, str]]]:
    """Split ``infos`` into usable frames and ``(frame, reason)`` skips.

    Unsolved frames, frames whose ``ASTRRMS`` is missing or above ``rms_max`` (the same test as
    ``forced.skip_unsolved``), and frames without a positive ``EXPTIME`` (it enters ``TEXPTIME``
    and the flux scale) are skipped.  With ``exptime_min`` (seconds), frames exposed for less
    than that are skipped too: very short frames scaled up to a long reference add read noise
    and saturation artefacts and make the outlier rejection flag most pixels.
    """
    accepted: list[FrameInfo] = []
    skipped: list[tuple[FrameInfo, str]] = []
    for info in infos:
        if not info.solved:
            reason = "astrometry not solved (ASTRSOLV false or missing)"
        elif not math.isfinite(info.rms_arcsec):
            reason = "astrometric RMS (ASTRRMS) missing"
        elif info.rms_arcsec > rms_max:
            reason = f"astrometric RMS {info.rms_arcsec:.3f} arcsec above the limit {rms_max:.3f}"
        elif info.exptime is None or info.exptime <= 0:
            reason = "no positive EXPTIME"
        elif exptime_min is not None and info.exptime < exptime_min:
            reason = f"EXPTIME {info.exptime:g} s below the minimum {exptime_min:g} s"
        else:
            accepted.append(info)
            continue
        logger.warning("%s: skipped: %s", info.path, reason)
        skipped.append((info, reason))
    return accepted, skipped


@dataclass(slots=True)
class GroupPlan:
    """The frames of one ``(object, filter)`` group, after selection."""

    object_key: str
    filter_key: str
    accepted: list[FrameInfo]
    skipped: list[tuple[FrameInfo, str]]


def plan_groups(
    infos: Sequence[FrameInfo],
    settings: Settings,
    *,
    object_name: str | None = None,
    filter_name: str | None = None,
    rms_max: float,
    max_frames: int | None = None,
    exptime_min: float | None = None,
) -> list[GroupPlan]:
    """Group frames by normalised ``(object, filter)`` and apply :func:`select_frames`.

    ``object_name`` / ``filter_name`` keep only the matching group(s) (compared after the same
    normalisation as the grouping).  ``max_frames`` truncates each group to its first frames
    (the legacy ``--runtest``); ``exptime_min`` is passed to :func:`select_frames`.
    """
    want_obj = normalise_object(object_name, settings) if object_name else None
    want_filt = normalise_filter(filter_name) if filter_name else None
    groups: dict[tuple[str, str], list[FrameInfo]] = {}
    for info in sorted(infos, key=lambda i: str(i.path)):
        if want_obj is not None and info.object_key != want_obj:
            continue
        if want_filt is not None and info.filter_key != want_filt:
            continue
        groups.setdefault(info.group, []).append(info)
    plans = []
    for (obj, filt), members in sorted(groups.items()):
        if obj == UNKNOWN.lower():
            logger.warning("%d frame(s) without an OBJECT card grouped as %r", len(members), obj)
        accepted, skipped = select_frames(members, rms_max=rms_max, exptime_min=exptime_min)
        if max_frames is not None:
            accepted = accepted[:max_frames]
        plans.append(GroupPlan(obj, filt, accepted, skipped))
    return plans


def choose_reference(frames: Sequence[FrameInfo], reference: str | Path | None = None) -> FrameInfo:
    """The reference frame whose WCS defines the output grid.

    ``reference`` names a file that must be among ``frames``; by default the best (smallest)
    astrometric RMS wins, ties broken by path.
    """
    if not frames:
        msg = "cannot choose a reference frame from an empty list"
        raise ProductError(msg)
    if reference is not None:
        wanted = Path(reference).resolve()
        for info in frames:
            if info.path.resolve() == wanted:
                return info
        msg = f"reference frame {reference} is not among the selected frames"
        raise ProductError(msg)
    return min(
        frames,
        key=lambda i: (i.rms_arcsec if math.isfinite(i.rms_arcsec) else math.inf, str(i.path)),
    )


# ---------------------------------------------------------------------------------------------
# grids
# ---------------------------------------------------------------------------------------------


def read_wcs(header: fits.Header, hdul: fits.HDUList | None = None) -> WCS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header, hdul) if hdul is not None else WCS(header)


def frame_grid(path: str | Path) -> tuple[WCS, tuple[int, int]]:
    """``(wcs, (ny, nx))`` of a product's ``SCI`` plane."""
    with fits.open(path) as hdul:
        header = hdul["SCI"].header
        return read_wcs(header, hdul), (int(header["NAXIS2"]), int(header["NAXIS1"]))


def cutout_grid(
    wcs: WCS, shape: tuple[int, int], cutout: Sequence[float]
) -> tuple[WCS, tuple[int, int]]:
    """The grid of a ``Cutout2D`` around ``(ra, dec)`` deg of ``(width, height)`` pixels
    (trimmed at the image edge); fixes legacy bug 35 (``--cutout`` parsed but never used)."""
    ra, dec, width, height = (float(v) for v in cutout)
    size = (max(1, round(height)), max(1, round(width)))
    try:
        cut = Cutout2D(
            np.broadcast_to(np.uint8(0), shape),
            SkyCoord(ra * u.deg, dec * u.deg),
            size,
            wcs=wcs,
            mode="trim",
        )
    except NoOverlapError as exc:
        msg = f"cutout centre ({ra}, {dec}) deg lies outside the image"
        raise ProductError(msg) from exc
    return cut.wcs, (int(cut.shape[0]), int(cut.shape[1]))


# ---------------------------------------------------------------------------------------------
# reprojection
# ---------------------------------------------------------------------------------------------


def reproject_arrays(
    sci: np.ndarray,
    err: np.ndarray,
    bad: np.ndarray,
    wcs_in: WCS,
    wcs_out: WCS,
    shape_out: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear reprojection of ``sci``, ``err`` and the boolean ``bad`` plane onto a grid.

    Bad input pixels are replaced by neutral fill values *before* interpolating (a NaN would
    spread to every neighbour, even at an identity transform) and the bad plane is
    interpolated alongside, so an output pixel is bad exactly when bad input fed it.  Returns
    ``(sci_r, err_r, valid, covered)``: float32 planes with NaN where invalid, the boolean
    validity mask, and the boolean footprint (any input coverage).
    """
    good = ~bad
    if good.any():
        sci_fill = float(np.median(sci[good]))
        err_fill = float(np.median(err[good]))
    else:
        sci_fill, err_fill = 0.0, 1.0
    stack = np.stack(
        [np.where(bad, sci_fill, sci), np.where(bad, err_fill, err), bad.astype(np.float32)]
    ).astype(np.float32)
    out, footprint = reproject_interp(
        (stack, wcs_in), wcs_out, shape_out=shape_out, order="bilinear", return_footprint=True
    )
    covered = footprint[0] > 0
    sci_r = out[0].astype(np.float32)
    err_r = out[1].astype(np.float32)
    bad_w = np.nan_to_num(out[2], nan=1.0)
    del stack, out, footprint
    valid = (
        covered & np.isfinite(sci_r) & np.isfinite(err_r) & (err_r > 0) & (bad_w <= _BAD_WEIGHT_MAX)
    )
    sci_r[~valid] = np.nan
    err_r[~valid] = np.nan
    return sci_r, err_r, valid, covered


def _reproject_dq(
    dq: np.ndarray, wcs_in: WCS, wcs_out: WCS, shape_out: tuple[int, int]
) -> np.ndarray:
    """Nearest-neighbour reprojection of the fatal DQ bits (exact: bit patterns are integers)."""
    plane = (dq.astype(np.int64) & int(FATAL_FLAGS)).astype(np.float32)
    out = reproject_interp(
        (plane, wcs_in),
        wcs_out,
        shape_out=shape_out,
        order="nearest-neighbor",
        return_footprint=False,
    )
    return np.nan_to_num(out, nan=0.0).astype(DQ_DTYPE)


# ---------------------------------------------------------------------------------------------
# per-frame statistics
# ---------------------------------------------------------------------------------------------


def _stride_sample(arrays: Sequence[np.ndarray], mask: np.ndarray) -> list[np.ndarray]:
    """Values of ``arrays`` at the ``mask`` pixels of a regular sub-grid of ~2e6 pixels."""
    step = max(1, math.ceil(math.sqrt(mask.size / _SAMPLE_MAX)))
    sub = mask[::step, ::step]
    return [np.asarray(a[::step, ::step][sub], dtype=np.float64) for a in arrays]


def _source_mask(detection: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels belonging to sources: the smoothed detection image above ``_SRC_NSIGMA``, grown."""
    (values,) = _stride_sample([detection], valid)
    if values.size < 10:
        return np.zeros(valid.shape, dtype=bool)
    _, med, sd = sigma_clipped_stats(values, sigma=3.0, maxiters=5)
    if not sd > 0:
        return np.zeros(valid.shape, dtype=bool)
    mask = detection > med + _SRC_NSIGMA * sd
    return ndimage.binary_dilation(mask, iterations=_SRC_GROW_PX)


@dataclass(frozen=True, slots=True)
class _FrameStats:
    sky: float
    sigma: float
    noise_scale: float
    detection: np.ndarray | None  # smoothed high-passed image (only when stars are wanted)


def _frame_noise(
    sci: np.ndarray, err: np.ndarray, valid: np.ndarray, *, keep_detection: bool
) -> _FrameStats:
    """Per-frame noise from a source-masked, sigma-clipped background.

    ``sigma`` is the sigma-clipped standard deviation of the high-passed image (so smooth
    gradients and nebulosity do not inflate it) over the pixels outside the grown source mask;
    ``noise_scale = sigma / median(ERR)`` over the same pixels.  It is 1 when either cannot be
    measured.
    """
    if int(valid.sum()) < 100:
        return _FrameStats(float("nan"), float("nan"), 1.0, None)
    fill = float(np.median(sci[valid]))
    img = np.where(valid, sci, fill).astype(np.float32)
    detection = ndimage.gaussian_filter(
        img - ndimage.gaussian_filter(img, _HP_SIGMA_PX), _DET_SIGMA_PX
    )
    background = valid & ~_source_mask(detection, valid)
    if int(background.sum()) < 100:
        background = valid
    # second high-pass, smoothed from background pixels only: the bright stars' negative
    # halos in the first one would otherwise inflate the scatter
    weights = background.astype(np.float32)
    norm = ndimage.gaussian_filter(weights, _HP_SIGMA_PX)
    smooth = ndimage.gaussian_filter(img * weights, _HP_SIGMA_PX) / np.maximum(norm, 1e-6)
    highpass = img - np.where(norm > 0.05, smooth, fill)
    hp_values, sci_values, err_values = _stride_sample([highpass, img, err], background)
    _, _, sigma = sigma_clipped_stats(hp_values, sigma=3.0, maxiters=5)
    sky = float(np.median(sci_values))
    err_med = float(np.median(err_values)) if err_values.size else float("nan")
    noise_scale = sigma / err_med if (sigma > 0 and err_med > 0) else float("nan")
    if not math.isfinite(noise_scale) or noise_scale <= 0:
        noise_scale = 1.0
    return _FrameStats(sky, float(sigma), float(noise_scale), detection if keep_detection else None)


def _find_stars(detection: np.ndarray, valid: np.ndarray, *, margin: int) -> np.ndarray:
    """``(n, 2)`` array of ``(x, y)`` of the brightest isolated peaks of the detection image."""
    (values,) = _stride_sample([detection], valid)
    if values.size < 10:
        return np.zeros((0, 2))
    _, med, sd = sigma_clipped_stats(values, sigma=3.0, maxiters=5)
    if not sd > 0:
        return np.zeros((0, 2))
    peaks = detection == ndimage.maximum_filter(detection, size=9)
    peaks &= detection > med + _STAR_NSIGMA * sd
    peaks &= valid
    ny, nx = detection.shape
    peaks[:margin, :] = False
    peaks[ny - margin :, :] = False
    peaks[:, :margin] = False
    peaks[:, nx - margin :] = False
    ys, xs = np.nonzero(peaks)
    order = np.argsort(detection[ys, xs])[::-1][:_STARFLUX_MAX_STARS]
    return np.column_stack([xs[order], ys[order]]).astype(float)


def detect_stars(sci: np.ndarray, valid: np.ndarray, *, margin: int) -> np.ndarray:
    """``(n, 2)`` array of ``(x, y)`` of the isolated stellar peaks of ``sci``, brightest first
    (at most ``_STARFLUX_MAX_STARS``); shared with :mod:`robo43.products.colour`."""
    if int(valid.sum()) < 100:
        return np.zeros((0, 2))
    img = np.where(valid, sci, np.median(sci[valid])).astype(np.float32)
    detection = ndimage.gaussian_filter(
        img - ndimage.gaussian_filter(img, _HP_SIGMA_PX), _DET_SIGMA_PX
    )
    return _find_stars(detection, valid, margin=margin)


def _star_fluxes(
    sci: np.ndarray, valid: np.ndarray, xy: np.ndarray, *, radius: float
) -> np.ndarray:
    """Background-subtracted aperture flux at each ``xy``; NaN where invalid pixels intrude."""
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture

    if len(xy) == 0:
        return np.zeros(0)
    ap = CircularAperture(xy, r=radius)
    ann = CircularAnnulus(xy, r_in=1.7 * radius, r_out=2.4 * radius)
    invalid = ~valid
    data = np.where(valid, sci, 0.0).astype(np.float64)
    st_ap = ApertureStats(data, ap)
    st_bk = ApertureStats(data, ann, mask=invalid, sigma_clip=SigmaClip(sigma=3.0, maxiters=5))
    n_bad = ApertureStats(invalid.astype(np.float64), ap).sum
    flux = np.asarray(st_ap.sum, dtype=float) - np.asarray(st_bk.median, dtype=float) * np.asarray(
        st_ap.sum_aper_area.value, dtype=float
    )
    flux[np.asarray(n_bad) > 0] = np.nan
    return flux


def _starflux_scale(ref_flux: np.ndarray, flux: np.ndarray) -> float | None:
    """Median ``F_ref / F`` of the stars measured in both frames, or ``None`` if too few."""
    ok = np.isfinite(ref_flux) & np.isfinite(flux) & (ref_flux > 0) & (flux > 0)
    if int(ok.sum()) < _STARFLUX_MIN_STARS:
        return None
    return float(np.median(ref_flux[ok] / flux[ok]))


def _subtract_sky(sci: np.ndarray, bad: np.ndarray, settings: Settings) -> tuple[np.ndarray, float]:
    """Opt-in sky subtraction with a source-masked ``Background2D`` (legacy bug 36 used a
    whole-frame median, which removes real signal from a nebula that fills the field)."""
    from robo43.photometry.catalog import estimate_sky_background

    good = ~bad
    fill = float(np.median(sci[good])) if good.any() else 0.0
    img = np.where(bad, fill, sci).astype(np.float32)
    highpass = img - ndimage.gaussian_filter(img, _HP_SIGMA_PX)
    mask = bad | _source_mask(ndimage.gaussian_filter(highpass, _DET_SIGMA_PX), good)
    box = int(min(settings.photometry.back_size, max(8, min(sci.shape) // 3)))
    ps = dataclasses.replace(settings.photometry, back_size=box)
    try:
        bkg = estimate_sky_background(img, mask, ps)
        model = np.asarray(bkg.background, dtype=np.float32)
    except Exception as exc:  # fall back to a constant, still source-masked
        logger.warning("Background2D failed (%s); using the source-masked median", exc)
        (values,) = _stride_sample([img], ~mask)
        level = float(np.median(values)) if values.size else fill
        model = np.full(sci.shape, level, dtype=np.float32)
    return (sci - model).astype(np.float32), float(np.median(model))


# ---------------------------------------------------------------------------------------------
# combination
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Combined:
    data: np.ndarray
    err: np.ndarray
    weight: np.ndarray
    expmap: np.ndarray
    n_used: np.ndarray
    clipped: np.ndarray
    rejected_fraction: float


def _combine_block(
    x: np.ndarray,
    sig: np.ndarray,
    times: np.ndarray,
    *,
    reject_sigma: float,
    maxiters: int,
    floor_frac: float,
    method: str,
) -> tuple[np.ndarray, ...]:
    """Combine one ``(n, rows, cols)`` block; ``x``/``sig`` are NaN where a frame has no data."""
    n = x.shape[0]
    valid = np.isfinite(x) & np.isfinite(sig) & (sig > 0)
    keep = valid.copy()
    if n >= 3 and math.isfinite(reject_sigma) and reject_sigma > 0:
        for _ in range(max(1, maxiters)):
            n_keep = keep.sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                centre = np.nanmedian(np.where(keep, x, np.nan), axis=0)
            floor = floor_frac * np.abs(centre)
            threshold = reject_sigma * np.sqrt(sig**2 + floor**2)
            with np.errstate(invalid="ignore"):
                outlier = keep & (np.abs(x - centre) > threshold) & (n_keep >= 3)
            new_keep = keep & ~outlier
            new_keep = np.where(
                new_keep.sum(axis=0) < 2, keep, new_keep
            )  # never strip a pixel bare
            if np.array_equal(new_keep, keep):
                break
            keep = new_keep
    clipped = valid & ~keep
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(keep, 1.0 / sig**2, 0.0)
    wsum = w.sum(axis=0)
    n_used = keep.sum(axis=0)
    ok = (wsum > 0) & (n_used > 0)
    safe = np.where(ok, wsum, 1.0)
    if method == "median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmedian(np.where(keep, x, np.nan), axis=0)
        variance = (math.pi / 2.0) / safe
    else:
        mean = (w * np.where(keep, x, 0.0)).sum(axis=0) / safe
        variance = 1.0 / safe
    mean = np.where(ok, mean, np.nan)
    variance = np.where(ok, variance, np.nan)
    expmap = (keep * times[:, None, None]).sum(axis=0)
    return mean, variance, expmap, n_used, clipped.any(axis=0), int(clipped.sum())


def combine_blocks(
    sci: np.ndarray,
    err: np.ndarray,
    *,
    scales: Sequence[float],
    noise_scales: Sequence[float],
    exptimes: Sequence[float],
    reject_sigma: float = 3.0,
    maxiters: int = 5,
    floor_frac: float = CLIP_FLOOR_FRAC,
    method: str = "weighted_mean",
    max_memory_mb: float = 2048.0,
) -> _Combined:
    """Inverse-variance-weighted mean of a ``(n, ny, nx)`` stack, in row blocks.

    ``sci`` and ``err`` may be disk-backed (``np.memmap``): only one block of rows of every
    frame is resident at a time, so memory is flat in the number of frames.  Per frame
    ``scales`` multiply the flux, and ``scale * noise_scale`` multiplies ``err``; non-finite
    ``sci``/``err`` mark pixels a frame cannot supply.  Pixels beyond ``reject_sigma`` of the
    per-pixel stack median (noise model above) are rejected along the stack axis -- at least two
    and, for a rejection to happen at all, three frames must be valid.  ``weighted_mean`` gives
    ``sum(x/s^2) / sum(1/s^2)`` with variance ``1/sum(1/s^2)``; ``median`` the median with
    ``pi/2`` times that variance.
    """
    if method not in {"weighted_mean", "median"}:
        msg = f"unknown combine method {method!r} (expected 'weighted_mean' or 'median')"
        raise ProductError(msg)
    n, ny, nx = sci.shape
    scale_arr = np.asarray(scales, dtype=np.float64)
    sig_scale = scale_arr * np.asarray(noise_scales, dtype=np.float64)
    times = np.asarray(exptimes, dtype=np.float64)
    block = row_block_size((ny, nx), n, max_memory_mb / _BLOCK_MEMORY_FACTOR)

    data = np.empty((ny, nx), dtype=np.float32)
    variance = np.empty((ny, nx), dtype=np.float32)
    expmap = np.empty((ny, nx), dtype=np.float32)
    n_used = np.empty((ny, nx), dtype=np.int16)
    clipped_any = np.empty((ny, nx), dtype=bool)
    n_clipped = 0
    for r0 in range(0, ny, block):
        rows = slice(r0, min(r0 + block, ny))
        x = np.asarray(sci[:, rows, :], dtype=np.float64) * scale_arr[:, None, None]
        sig = np.asarray(err[:, rows, :], dtype=np.float64) * sig_scale[:, None, None]
        mean, var, expo, used, clip_any, n_clip = _combine_block(
            x,
            sig,
            times,
            reject_sigma=reject_sigma,
            maxiters=maxiters,
            floor_frac=floor_frac,
            method=method,
        )
        data[rows] = mean
        variance[rows] = var
        expmap[rows] = expo
        n_used[rows] = used
        clipped_any[rows] = clip_any
        n_clipped += n_clip
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(np.isfinite(variance) & (variance > 0), 1.0 / variance, 0.0)
    return _Combined(
        data=data,
        err=np.sqrt(variance).astype(np.float32),
        weight=weight.astype(np.float32),
        expmap=expmap,
        n_used=n_used,
        clipped=clipped_any,
        rejected_fraction=n_clipped / float(max(1, n * ny * nx)),
    )


# ---------------------------------------------------------------------------------------------
# the coadd
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CoaddMember:
    """One frame of the stack, as recorded in the product header and the params JSON."""

    path: str
    exptime: float
    scale: float
    scale_source: str
    noise_scale: float
    sky: float | None
    rms_arcsec: float
    is_reference: bool
    n_valid: int


@dataclass(slots=True)
class CoaddResult:
    """A finished coadd, not yet on disk."""

    product: ReducedProduct
    expmap: np.ndarray
    members: list[CoaddMember]
    reference: str
    n_combine: int
    total_exptime: float
    exposure_ref: float | None
    scale_by: str
    wcs: WCS
    rejected_fraction: float
    skipped_no_overlap: list[str]

    def to_hdulist(self) -> fits.HDUList:
        """The product MEF plus the ``EXPMAP`` extension, the WCS mirrored into each plane."""
        hdul = self.product.to_hdulist()
        expmap_header = fits.Header()
        expmap_header["BUNIT"] = ("s", "exposure time that entered each pixel")
        hdul.append(
            fits.ImageHDU(
                data=np.asarray(self.expmap, dtype=np.float32), header=expmap_header, name="EXPMAP"
            )
        )
        wcs_cards = self.wcs.to_header(relax=True)
        for hdu in hdul[1:]:
            if isinstance(hdu, fits.ImageHDU):
                hdu.header.update(wcs_cards)
        return hdul

    def write(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write the MEF atomically; refuses to replace an existing file unless ``overwrite``."""
        return write_fits(path, self.to_hdulist(), overwrite=overwrite)


def _clean_header(header: fits.Header) -> fits.Header:
    out = header.copy()
    exposure_keys = set(DEFAULT_KEYWORD_ALIASES["exptime"])
    for key in list(out.keys()):
        if key in _DROP_KEYS or key in exposure_keys or _WCS_KEY.match(key):
            del out[key]
    return out


def coadd_frames(
    frames: Sequence[FrameInfo],
    settings: Settings,
    *,
    reference: FrameInfo,
    scale_by: str | None = None,
    sky_subtract: bool | None = None,
    reject_sigma: float | None = None,
    combine: str | None = None,
    cutout: Sequence[float] | None = None,
    grid: tuple[WCS, tuple[int, int]] | None = None,
    scratch_dir: str | Path | None = None,
    clip_floor: float = CLIP_FLOOR_FRAC,
    starflux_radius_px: float = 6.0,
) -> CoaddResult:
    """Coadd ``frames`` (one ``(object, filter)`` group, already selected) onto one grid.

    The grid is ``grid`` if given, else the WCS and shape of ``reference`` (cut by ``cutout``).
    ``reference`` must be one of ``frames``; it is processed first and reprojected once like the
    rest.  Options default to ``settings.coadd``.  Reprojected planes live in ``scratch_dir``
    (default: the system temporary directory, i.e. ``$TMPDIR``) for the duration of the call.
    """
    cs = settings.coadd
    scale_by = scale_by or cs.scale_by
    combine = combine or cs.combine
    reject_sigma = cs.reject_sigma if reject_sigma is None else reject_sigma
    sky_subtract = cs.sky_subtract if sky_subtract is None else sky_subtract
    if scale_by not in {"exptime", "starflux", "none"}:
        msg = f"unknown scale_by {scale_by!r}"
        raise ProductError(msg)

    ref_path = reference.path.resolve()
    others = sorted((f for f in frames if f.path.resolve() != ref_path), key=lambda f: str(f.path))
    ordered = [reference, *others]
    if len(ordered) != len(frames):
        msg = "the reference frame must be one of the frames to coadd"
        raise ProductError(msg)
    n = len(ordered)
    if n < cs.min_frames:
        msg = f"{n} frame(s) to coadd, fewer than coadd.min_frames = {cs.min_frames}"
        raise ProductError(msg)
    for info in ordered:
        if info.exptime is None or info.exptime <= 0:
            msg = f"{info.path}: no positive EXPTIME, cannot be coadded"
            raise ProductError(msg)

    ref_wcs, ref_shape = frame_grid(reference.path)
    if grid is not None:
        wcs_out, shape_out = grid
    elif cutout is not None:
        wcs_out, shape_out = cutout_grid(ref_wcs, ref_shape, cutout)
    else:
        wcs_out, shape_out = ref_wcs, ref_shape

    ref_exptime = float(reference.exptime or 0.0)
    exposure_ref = ref_exptime if scale_by != "none" else None
    covered_any = np.zeros(shape_out, dtype=bool)
    dq_or = np.zeros(shape_out, dtype=DQ_DTYPE)
    members: list[CoaddMember] = []
    no_overlap: list[str] = []
    scales = np.ones(n)
    noise_scales = np.ones(n)
    times = np.zeros(n)
    ref_flux: np.ndarray | None = None
    star_xy = np.zeros((0, 2))
    ref_header: fits.Header | None = None

    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="robo43_coadd_", dir=scratch_dir) as tmp:
        stack_shape = (n, *shape_out)
        sci_mm = np.lib.format.open_memmap(
            Path(tmp) / "sci.npy", mode="w+", dtype=np.float32, shape=stack_shape
        )
        err_mm = np.lib.format.open_memmap(
            Path(tmp) / "err.npy", mode="w+", dtype=np.float32, shape=stack_shape
        )

        for i, info in enumerate(ordered):
            logger.info("coadd: reprojecting %d/%d %s", i + 1, n, info.path.name)
            with fits.open(info.path) as hdul:
                sci = np.array(hdul["SCI"].data, dtype=np.float32)
                err = np.array(hdul["ERR"].data, dtype=np.float32)
                dq = np.array(hdul["DQ"].data, dtype=DQ_DTYPE)
                header = hdul["SCI"].header.copy()
                wcs_in = read_wcs(header, hdul)
            if i == 0:
                ref_header = header
            bad = (
                ((dq.astype(np.int64) & int(FATAL_FLAGS)) != 0)
                | ~np.isfinite(sci)
                | ~np.isfinite(err)
                | (err <= 0)
            )
            sky_level: float | None = None
            if sky_subtract:
                sci, sky_level = _subtract_sky(sci, bad, settings)
            sci_r, err_r, valid, covered = reproject_arrays(
                sci, err, bad, wcs_in, wcs_out, shape_out
            )
            dq_r = _reproject_dq(dq, wcs_in, wcs_out, shape_out)
            del sci, err, dq, bad

            n_valid = int(valid.sum())
            if n_valid == 0:
                logger.warning("%s: no valid pixels on the output grid; left out", info.path)
                no_overlap.append(str(info.path))
                sci_mm[i] = np.nan  # a frame with no data supplies none (the file starts zeroed)
                err_mm[i] = np.nan
                continue

            want_stars = i == 0 and scale_by == "starflux"
            stats = _frame_noise(sci_r, err_r, valid, keep_detection=want_stars)
            noise_scales[i] = stats.noise_scale
            covered_any |= covered
            dq_or |= np.where(covered, dq_r & int(FATAL_FLAGS), 0).astype(DQ_DTYPE)

            scale = 1.0
            source = "none"
            if scale_by == "exptime":
                scale, source = ref_exptime / float(info.exptime), "exptime"
            elif scale_by == "starflux":
                radius = starflux_radius_px
                if i == 0:
                    if stats.detection is not None:
                        star_xy = _find_stars(stats.detection, valid, margin=int(2.4 * radius) + 2)
                    ref_flux = _star_fluxes(sci_r, valid, star_xy, radius=radius)
                    scale, source = 1.0, "starflux"
                    logger.info("coadd: %d stars for the starflux scale", len(star_xy))
                else:
                    flux = _star_fluxes(sci_r, valid, star_xy, radius=radius)
                    ratio = _starflux_scale(ref_flux if ref_flux is not None else flux[:0], flux)
                    if ratio is None:
                        scale = ref_exptime / float(info.exptime)
                        source = "exptime-fallback"
                        logger.warning(
                            "%s: fewer than %d common stars; scaled by EXPTIME instead",
                            info.path.name,
                            _STARFLUX_MIN_STARS,
                        )
                    else:
                        scale, source = ratio, "starflux"
            scales[i] = scale
            times[i] = float(info.exptime)
            sci_mm[i] = sci_r
            err_mm[i] = err_r
            del sci_r, err_r, valid, covered, dq_r
            members.append(
                CoaddMember(
                    path=str(info.path),
                    exptime=float(info.exptime),
                    scale=float(scale),
                    scale_source=source,
                    noise_scale=float(stats.noise_scale),
                    sky=sky_level,
                    rms_arcsec=info.rms_arcsec,
                    is_reference=(i == 0),
                    n_valid=n_valid,
                )
            )

        if not members:
            msg = "no frame has any valid pixel on the output grid"
            raise ProductError(msg)

        combined = combine_blocks(
            sci_mm,
            err_mm,
            scales=scales,
            noise_scales=noise_scales,
            exptimes=times,
            reject_sigma=float(reject_sigma),
            maxiters=settings.calib.sigma_clip_maxiters,
            floor_frac=clip_floor,
            method=combine,
            max_memory_mb=settings.calib.max_memory_mb,
        )
        del sci_mm, err_mm

    assert ref_header is not None
    n_combine = len(members)
    total_exptime = float(sum(m.exptime for m in members))

    usable = combined.n_used > 0
    dq_out = np.zeros(shape_out, dtype=DQ_DTYPE)
    dq_out[~covered_any] |= int(DQ.NO_DATA)
    empty = covered_any & ~usable
    if empty.any():
        causes = dq_or[empty]
        dq_out[empty] |= np.where(causes == 0, int(DQ.NO_DATA), causes).astype(DQ_DTYPE)
    dq_out[usable & combined.clipped] |= int(DQ.CLIPPED)

    data = combined.data
    err_plane = combined.err
    if usable.any():
        data = np.where(usable, data, np.float32(np.median(data[usable])))
        err_plane = np.where(usable, err_plane, np.float32(np.median(err_plane[usable])))
    else:
        data = np.zeros(shape_out, dtype=np.float32)
        err_plane = np.ones(shape_out, dtype=np.float32)

    header = _clean_header(ref_header)
    header.update(wcs_out.to_header(relax=True))
    header["NAXIS1"] = shape_out[1]
    header["NAXIS2"] = shape_out[0]
    scale_arcsec = float(np.mean(proj_plane_pixel_scales(wcs_out))) * 3600.0
    ref_name = ordered[0].path.name
    cards: list[tuple[str, Any, str]] = [
        *provenance_cards(settings, "photometry"),
        *coadd_cards(n_combine=n_combine, total_exptime=total_exptime),
        ("ASTRSCL", scale_arcsec, "plate scale of the coadd grid (arcsec/pixel)"),
        ("EXPREF", exposure_ref, "counts per EXPREF s; rate = SCI/EXPREF"),
        ("COADDREF", ref_name, "reference frame (defines the WCS)"),
        ("COADDSCL", scale_by, "flux scaling: exptime | starflux | none"),
        ("COADDCMB", combine, "combination method"),
        ("COADDSIG", float(reject_sigma), "outlier rejection threshold (sigma)"),
        ("COADDRJF", float(combined.rejected_fraction), "fraction of frame*pixel entries rejected"),
        ("SKYSUB", bool(sky_subtract), "source-masked sky model subtracted"),
    ]
    apply_cards(header, cards)
    for m in members:
        header["HISTORY"] = (
            f"coadd member {Path(m.path).name} EXPTIME={m.exptime:g} "
            f"scale={m.scale:.6g} ({m.scale_source}) noise={m.noise_scale:.4g}"
        )

    product = ReducedProduct(
        sci=data,
        err=err_plane,
        dq=dq_out,
        header=header,
        bunit=str(ref_header.get("BUNIT", "electron")),
        weight=combined.weight,
    )
    return CoaddResult(
        product=product,
        expmap=combined.expmap,
        members=members,
        reference=str(ordered[0].path),
        n_combine=n_combine,
        total_exptime=total_exptime,
        exposure_ref=exposure_ref,
        scale_by=scale_by,
        wcs=wcs_out,
        rejected_fraction=combined.rejected_fraction,
        skipped_no_overlap=no_overlap,
    )
