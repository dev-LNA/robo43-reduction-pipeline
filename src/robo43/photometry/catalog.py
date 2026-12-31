"""Source-catalog photometry: detection and measurement on a reduced ``_proc.fits`` frame.

Given a ``SCI``/``ERR``/``DQ`` triple from :class:`robo43.products.mef.ReducedProduct`
(``SCI`` already background-included, in electrons -- ``BUNIT='electron'`` -- with
``ERR`` the 1-sigma uncertainty in the same units), this module runs photutils
detection and measurement and returns a source table plus a
:class:`~robo43.products.catalog.CatalogMetrics` header block, in the exact
column vocabulary :data:`robo43.products.catalog.CATALOG_COLUMNS` already
defines. ``ERR`` is passed straight to photutils as its ``error=`` array;
Poisson noise is never re-derived from gain here -- the ERR plane already
carries it, which is why ``gain_e_per_adu`` is accepted only to be recorded
on the metrics header (``GAIN``), never used in the noise model.

Detection uses **photutils** exclusively (2.0+; ``sep`` and SExtractor/sewpy
are not used here): :class:`~photutils.background.Background2D` for the sky,
:func:`estimate_seeing_fwhm` for the seeing, SExtractor's 3x3 ``default.conv`` as
the detection-convolution filter (``settings.photometry.detect_kernel_scale`` > 0
selects a Gaussian of that fraction of the seeing instead;
``settings.photometry.detect_filter``, a SExtractor filter-file *name*, is not
consumed anywhere in this module), then
:func:`~photutils.segmentation.detect_sources`,
:func:`~photutils.segmentation.deblend_sources`, and
:class:`~photutils.segmentation.SourceCatalog` for Kron and circular-aperture
photometry.

Bad-pixel masking (background estimation and detection alike) uses only
``DQ.SATURATED | DQ.NO_DATA | DQ.DEAD | DQ.HOT | DQ.BAD_COLUMN``.
``DQ.COSMIC_RAY`` is deliberately excluded: :mod:`robo43.astrometry.centroids`
documents that bit as flagging roughly a third of all pixels spuriously, so
masking on it here would discard good sources, not bad pixels.

Position errors. photutils' ``SourceCatalog`` has no centroid-uncertainty
property (``covar_sigx2``/``covar_sigy2`` are the source's own second moments,
its spatial extent), so ``ERRX_IMAGE``/``ERRY_IMAGE`` are propagated here from
the ``ERR`` plane through the isophotal first moment, as SExtractor's ``ERRX2``
is: ``sigma_x**2 = sum(err_i**2 (x_i - xc)**2) / (sum I_i)**2`` over the
segment's good pixels (NaN when that flux is not positive).
``RA_ERR_arcsec``/``DEC_ERR_arcsec`` are those pixel errors through the linear
part of the WCS (``RA_ERR`` on the sky, i.e. including cos(dec)); they do not
include the astrometric solution's own residual (``ASTRRMS``).

``NUMBER``, ``X_IMAGE``, ``Y_IMAGE`` are 1-based FITS pixel coordinates
(photutils' own ``xcentroid``/``ycentroid`` are 0-based; this module adds 1).

``RA``, ``DEC``, ``FWHM``, ``FLUX``, ``FLUX_ERR``, ``MAG``, ``MAG_ERR`` are
plain aliases -- exact copies of ``ALPHA_J2000``, ``DELTA_J2000``,
``FWHM_IMAGE`` (converted to arcsec), ``FLUX_AUTO``, ``FLUXERR_AUTO``,
``MAG_AUTO``, ``MAGERR_AUTO`` respectively. They are not independent
measurements; they exist only because a plainer name was requested
downstream.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import photutils
from astropy.convolution import convolve
from astropy.stats import SigmaClip
from astropy.table import Table
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.background import Background2D, MedianBackground
from photutils.detection import find_peaks
from photutils.psf import fit_fwhm
from photutils.segmentation import (
    SegmentationImage,
    SourceCatalog,
    deblend_sources,
    detect_sources,
    make_2dgaussian_kernel,
)
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.ndimage import binary_dilation

import robo43
from robo43.astrometry.centroids import estimate_background
from robo43.exceptions import PhotometryError
from robo43.products.catalog import CatalogMetrics
from robo43.products.dq import DQ, FATAL_FLAGS

if TYPE_CHECKING:
    from astropy.io import fits
    from astropy.wcs import WCS

    from robo43.config import PhotometrySettings, Settings
    from robo43.instruments.profile import InstrumentProfile

logger = logging.getLogger(__name__)

__all__ = [
    "FLAG_APERTURE_INCOMPLETE",
    "FLAG_BAD_PHOTOMETRY",
    "FLAG_DEBLENDED",
    "FLAG_NEIGHBOR",
    "FLAG_NONLINEAR",
    "FLAG_PSF_FAILED",
    "FLAG_SATURATED",
    "FLAG_TRUNCATED",
    "PhotometryResult",
    "estimate_seeing_fwhm",
    "estimate_sky_background",
    "measure_sources",
    "pixel_scale_arcsec",
]

#: DQ bits masked out of background estimation and detection. DQ.COSMIC_RAY
#: is deliberately excluded -- see the module docstring.
_BAD_PIXEL_FLAGS = int(DQ.SATURATED | DQ.NO_DATA | DQ.DEAD | DQ.HOT | DQ.BAD_COLUMN)

#: A bad-column pixel is filled from good pixels at most this many columns away.
_COLUMN_FILL_REACH = 8

#: Stamps holding one of these are not used for the seeing estimate: a saturated
#: or non-linear core is flat and reads far wider than the PSF, and a bad
#: column holds arbitrary values.
_FWHM_BAD_FLAGS = int(DQ.SATURATED | DQ.NONLINEAR | DQ.BAD_COLUMN)
_FWHM_STAMP_HALF = 12
_FWHM_FIT_SIZE = 11
#: Peak thresholds (sigma above the sky) tried in turn, and the star counts.
_FWHM_PEAK_SIGMAS = (30.0, 10.0)
_FWHM_MAX_STARS = 120
_FWHM_MIN_STARS = 5
_FWHM_BOUNDS_PX = (1.0, 23.5)

#: SExtractor's ``default.conv`` (3x3, FWHM = 2 px), normalised.
_DEFAULT_CONV = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0

#: photutils measures the first-moment Kron radius inside an elliptical
#: aperture of 6 x (semimajor_sigma, semiminor_sigma), so for non-negative
#: data it never exceeds 6. Mixed-sign data (noise blobs next to DEAD columns,
#: whose unmasked pixels reach +-1e5 e) can drive sum(w*I) towards zero and the
#: radius to thousands; the Kron aperture mask then needs tens of GB (T80S
#: TOO-20250630-001421: 7210.8 -> a 42 GiB array, OOM).
_KRON_MEASURED_RADIUS_MAX = 6.0

#: SExtractor-compatible FLAGS bits. Bits 1 and 2 are always set together by
#: this module (a deblended child is, by definition, one of >1 siblings that
#: shared a single pre-deblend parent segment) since nothing here computes a
#: separate "has a neighbour" test independent of deblending.
FLAG_NEIGHBOR = 1
FLAG_DEBLENDED = 2
FLAG_SATURATED = 4
FLAG_TRUNCATED = 8
FLAG_APERTURE_INCOMPLETE = 16
FLAG_BAD_PHOTOMETRY = 32
#: DQ.NONLINEAR within the (dilated) source footprint -- same construction
#: as FLAG_SATURATED just above, from the same `combined` per-source DQ
#: union; see the loop below.
FLAG_NONLINEAR = 64
#: The source's PSF fit failed; set by robo43.photometry.psf_stage, never here.
FLAG_PSF_FAILED = 128

#: Scalar output columns and their FITS-table-friendly numpy dtypes. Kept
#: separate from robo43.products.catalog.CATALOG_COLUMNS (which records FITS
#: format codes for the whole allow-list, most of which this module never
#: emits) so an empty/zero-row table can be built with exactly the right
#: dtype per column without depending on that module's format-code strings.
_SCALAR_DTYPES: dict[str, str] = {
    "NUMBER": "i4",
    "X_IMAGE": "f8",
    "Y_IMAGE": "f8",
    "ERRX_IMAGE": "f4",
    "ERRY_IMAGE": "f4",
    "ALPHA_J2000": "f8",
    "DELTA_J2000": "f8",
    "RA_ERR_arcsec": "f4",
    "DEC_ERR_arcsec": "f4",
    "FLUX_AUTO": "f4",
    "FLUXERR_AUTO": "f4",
    "MAG_AUTO": "f4",
    "MAGERR_AUTO": "f4",
    "BACKGROUND": "f4",
    "FLUX_MAX": "f4",
    "FLUX_RADIUS": "f4",
    "KRON_RADIUS": "f4",
    "ISOAREA_IMAGE": "f4",
    "FWHM_IMAGE": "f4",
    "FWHM_WORLD": "f4",
    "A_IMAGE": "f4",
    "B_IMAGE": "f4",
    "THETA_IMAGE": "f4",
    "ELONGATION": "f4",
    "ELLIPTICITY": "f4",
    "FLAGS": "i4",
    "IMAFLAGS_ISO": "i4",
    "NIMAFLAGS_ISO": "i4",
    "SNR": "f4",
    "RA": "f8",
    "DEC": "f8",
    "FWHM": "f4",
    "FLUX": "f4",
    "FLUX_ERR": "f4",
    "MAG": "f4",
    "MAG_ERR": "f4",
    "GAIA_SOURCE_ID": "i8",
}

#: The four vector (N, n_aper) columns; always float32.
_VECTOR_COLUMNS: tuple[str, ...] = ("FLUX_APER", "FLUXERR_APER", "MAG_APER", "MAGERR_APER")

#: Every column this module emits, in write order. Every name here must be a
#: key of robo43.products.catalog.CATALOG_COLUMNS.
COLUMN_NAMES: tuple[str, ...] = (
    "NUMBER", "X_IMAGE", "Y_IMAGE", "ERRX_IMAGE", "ERRY_IMAGE",
    "ALPHA_J2000", "DELTA_J2000", "RA_ERR_arcsec", "DEC_ERR_arcsec",
    "FLUX_AUTO", "FLUXERR_AUTO", "MAG_AUTO", "MAGERR_AUTO",
    "FLUX_APER", "FLUXERR_APER", "MAG_APER", "MAGERR_APER",
    "BACKGROUND", "FLUX_MAX", "FLUX_RADIUS", "KRON_RADIUS", "ISOAREA_IMAGE",
    "FWHM_IMAGE", "FWHM_WORLD",
    "A_IMAGE", "B_IMAGE", "THETA_IMAGE", "ELONGATION", "ELLIPTICITY",
    "FLAGS", "IMAFLAGS_ISO", "NIMAFLAGS_ISO", "SNR",
    "RA", "DEC", "FWHM", "FLUX", "FLUX_ERR", "MAG", "MAG_ERR", "GAIA_SOURCE_ID",
)


@dataclass(frozen=True, slots=True)
class PhotometryResult:
    """The outcome of one :func:`measure_sources` call."""

    table: Table
    metrics: CatalogMetrics
    fwhm_px: float
    fwhm_arcsec: float
    sky_level: float
    sky_rms: float
    n_sources: int
    #: False when deblend_sources could not run because scikit-image is not
    #: installed (a runtime dependency of its watershed algorithm that
    #: photutils does not declare itself) -- blended sources were then left
    #: merged into single entries instead of being split.
    deblended: bool = True


def pixel_scale_arcsec(header: fits.Header, wcs: WCS | None, profile: InstrumentProfile) -> float:
    """Plate scale in arcsec/pixel, preferring the astrometry stage's own measurement.

    Order: the ``ASTRSCL`` header card (written by
    :func:`robo43.astrometry.wcs_header.astrometry_cards` after a successful
    solve), then ``wcs`` via :func:`~astropy.wcs.utils.proj_plane_pixel_scales`,
    then ``profile.pixel_scale_arcsec``. Never returns 0 or NaN -- raises
    :class:`~robo43.exceptions.PhotometryError` if no source yields a finite,
    positive value.
    """
    raw = header.get("ASTRSCL")
    if raw is not None:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        if np.isfinite(value) and value > 0:
            return value

    if wcs is not None:
        try:
            scales = proj_plane_pixel_scales(wcs) * 3600.0
            value = float(np.mean(scales))
        except Exception:  # any WCS malformation just falls through
            value = float("nan")
        if np.isfinite(value) and value > 0:
            return value

    value = profile.pixel_scale_arcsec
    if value is not None and np.isfinite(value) and value > 0:
        return float(value)

    msg = (
        "cannot determine a pixel scale: no usable ASTRSCL header card, no "
        "usable WCS, and no profile.pixel_scale_arcsec"
    )
    raise PhotometryError(msg)


def estimate_seeing_fwhm(
    sci: np.ndarray, dq: np.ndarray, med: float, sd: float, *, fallback_px: float
) -> float:
    """Seeing FWHM (px): median circular-Gaussian fit to the brightest unsaturated stars.

    ``med``/``sd`` are the frame's sky level and noise
    (:func:`~robo43.astrometry.centroids.estimate_background`).  Stamps with a saturated,
    non-linear or non-finite pixel are skipped and each stamp's border median is its sky.
    Returns ``fallback_px`` when fewer than 5 stars give a fit.

    Not :func:`~robo43.astrometry.centroids.measure_fwhm`, which stays the astrometry
    solver's validated estimate: its second moments of the brightest (saturated) stars
    read about twice the PSF FWHM on crowded T80S frames.
    """
    sci = np.asarray(sci)
    bad = (np.asarray(dq).astype(np.int64) & _FWHM_BAD_FLAGS) != 0
    half = _FWHM_STAMP_HALF
    low, high = _FWHM_BOUNDS_PX
    for nsigma in _FWHM_PEAK_SIGMAS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoDetectionsWarning)
            peaks = find_peaks(
                sci,
                threshold=med + nsigma * sd,
                box_size=15,
                mask=bad,
                border_width=half + 1,
                npeaks=4000,
            )
        if peaks is None:
            continue
        peaks.sort("peak_value", reverse=True)
        values: list[float] = []
        for x, y in zip(peaks["x_peak"], peaks["y_peak"], strict=True):
            window = (slice(y - half, y + half + 1), slice(x - half, x + half + 1))
            stamp = sci[window].astype(np.float64)
            if stamp.shape != (2 * half + 1,) * 2 or bad[window].any():
                continue
            if not np.isfinite(stamp).all():
                continue
            border = np.concatenate([stamp[0], stamp[-1], stamp[1:-1, 0], stamp[1:-1, -1]])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a poor fit is rejected by the median
                fitted = fit_fwhm(
                    stamp - np.median(border), xypos=(half, half), fit_shape=_FWHM_FIT_SIZE
                )
            if low < float(fitted[0]) < high:
                values.append(float(fitted[0]))
            if len(values) == _FWHM_MAX_STARS:
                break
        if len(values) >= _FWHM_MIN_STARS:
            return float(np.median(values))
    return float(fallback_px)


def _detection_kernel(fwhm_px: float, scale: float) -> tuple[object, str]:
    """``(kernel, DETFILT description)``: ``default.conv``, or a Gaussian when ``scale > 0``."""
    if scale <= 0:
        return _DEFAULT_CONV, "default.conv_3x3"
    fwhm = scale * fwhm_px
    size = max(5, round(2.5 * fwhm))
    if size % 2 == 0:
        size += 1
    return make_2dgaussian_kernel(fwhm=fwhm, size=size), f"gauss_{fwhm:.2f}px"


def estimate_sky_background(
    sci: np.ndarray, bad_mask: np.ndarray, ps: PhotometrySettings
) -> Background2D:
    """The 2-D sky model both :func:`measure_sources` and the forced-photometry stage subtract.

    ``bad_mask`` is True for pixels excluded from the estimate (see
    :data:`_BAD_PIXEL_FLAGS`). Kept in one place so a fixed-position measurement
    sees exactly the same sky as the per-frame detection run.
    """
    return Background2D(
        sci.astype(np.float64),
        box_size=ps.back_size,
        filter_size=ps.back_filtersize,
        sigma_clip=SigmaClip(sigma=3.0),
        bkg_estimator=MedianBackground(),
        mask=bad_mask,
        exclude_percentile=50.0,
    )


def _bound_kron_radius(cat: SourceCatalog) -> int:
    """Reset measured Kron radii above the physical bound to the minimum.

    Uses the fallback photutils itself applies when the moment sums are
    negative (``kron_params[1]``). Must run before any Kron-derived property
    (kron_radius, kron_aperture, kron_flux, fluxfrac_radius) is accessed, since
    those are cached. Returns the number of sources reset.
    """
    try:
        measured = cat._measured_kron_radius  # cached lazyproperty array (photutils 2.3)
    except AttributeError as exc:
        msg = "photutils SourceCatalog has no _measured_kron_radius; update _bound_kron_radius"
        raise PhotometryError(msg) from exc
    with np.errstate(invalid="ignore"):
        bad = measured > _KRON_MEASURED_RADIUS_MAX
    n_bad = int(np.count_nonzero(bad))
    if n_bad:
        logger.info(
            "Kron radius above %.1f for %d source(s) (max %.1f); reset to the minimum %.2f",
            _KRON_MEASURED_RADIUS_MAX,
            n_bad,
            float(np.max(measured[bad])),
            float(cat.kron_params[1]),
        )
        measured[bad] = cat.kron_params[1]
    return n_bad


def _empty_table(n_aper: int) -> Table:
    columns: dict[str, np.ndarray] = {
        name: np.zeros(0, dtype=dtype) for name, dtype in _SCALAR_DTYPES.items()
    }
    for name in _VECTOR_COLUMNS:
        columns[name] = np.zeros((0, n_aper), dtype=np.float32)
    return Table(columns, names=COLUMN_NAMES)


def _magnitudes(flux: np.ndarray, fluxerr: np.ndarray, zp: float) -> tuple[np.ndarray, np.ndarray]:
    """MAG = zp - 2.5*log10(flux), MAGERR = 1.0857*fluxerr/flux, NaN where flux <= 0.

    Works elementwise on 1-D (AUTO) or 2-D (APER) arrays alike.
    """
    positive = np.isfinite(flux) & (flux > 0)
    safe_flux = np.where(positive, flux, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(positive, zp - 2.5 * np.log10(safe_flux), np.nan)
        magerr = np.where(positive, 1.0857 * fluxerr / safe_flux, np.nan)
    return mag.astype(np.float32), magerr.astype(np.float32)


def _build_metrics(
    *,
    settings: Settings,
    profile: InstrumentProfile,
    header: fits.Header,
    kernel_desc: str,
    sky_level: float,
    sky_rms: float,
    fwhm_px: float,
    fwhm_arcsec: float,
    scale: float,
    n_sources: int,
    n_satur: int,
    n_badpix: int,
    gain_e_per_adu: float | None,
    deblended: bool,
) -> CatalogMetrics:
    ps = settings.photometry
    airmass_raw = header.get("AIRMASS")
    try:
        airmass = float(airmass_raw) if airmass_raw is not None else None
    except (TypeError, ValueError):
        airmass = None
    # A coadd product (robo43.products.coadd) carries TEXPTIME/NCOMBINE instead of EXPTIME;
    # the CATALOG header records them on the same convention (contract, Appendix B.2).
    try:
        texptime_raw = header.get("TEXPTIME")
        texptime = float(texptime_raw) if texptime_raw is not None else None
    except (TypeError, ValueError):
        texptime = None
    try:
        ncombine_raw = header.get("NCOMBINE")
        ncombine = int(ncombine_raw) if ncombine_raw is not None else None
    except (TypeError, ValueError):
        ncombine = None

    # debl_nth=0 is a sentinel meaning "deblending was skipped" (scikit-image
    # unavailable; see PhotometryResult.deblended) rather than "0 levels were
    # configured" -- ps.deblend_nthresh is always >= 1 when deblending did
    # run. debl_minc is omitted (None) in that case since contrast was never
    # applied.
    debl_nth = ps.deblend_nthresh if deblended else 0
    debl_minc = ps.deblend_mincont if deblended else None

    return CatalogMetrics(
        cat_soft="photutils",
        cat_softv=photutils.__version__,
        cat_date=datetime.now(UTC).isoformat(timespec="seconds"),
        pipe_ver=robo43.pipeline_version(),
        det_thrsh=ps.detect_thresh,
        det_minar=ps.detect_minarea,
        det_filt=kernel_desc,
        debl_nth=debl_nth,
        debl_minc=debl_minc,
        back_size=ps.back_size,
        back_filt=ps.back_filtersize,
        n_sources=n_sources,
        n_satur=n_satur,
        n_badpix=n_badpix,
        fwhm_pix=fwhm_px,
        fwhm_arc=fwhm_arcsec,
        sky_lev=sky_level,
        sky_rms=sky_rms,
        pix_scale=scale,
        airmass=airmass,
        aper_rad=tuple(ps.aperture_radii_arcsec),
        aper_unit="arcsec",
        magsys="INSTRUMENTAL",
        photomet=False,
        zp_inst=ps.instrumental_zp,
        gain=gain_e_per_adu,
        rdnoise=profile.read_noise_e,
        sat_level=profile.saturation_adu,
        texptime=texptime,
        ncombine=ncombine,
    )


def _fill_across_columns(image: np.ndarray, fill: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Copy of ``image`` with the ``fill`` pixels interpolated along their rows.

    Each takes the mean of the nearest good (not ``bad``, finite) pixel on
    either side within ``_COLUMN_FILL_REACH`` columns (of one side if only one
    has any), or 0, the sky level of a subtracted image.
    """
    rows, cols = np.nonzero(fill)
    total = np.zeros(rows.size)
    count = np.zeros(rows.size)
    for side in (-1, 1):
        pending = np.ones(rows.size, dtype=bool)
        for step in range(1, _COLUMN_FILL_REACH + 1):
            x = cols + side * step
            idx = np.flatnonzero(pending & (x >= 0) & (x < image.shape[1]))
            values = image[rows[idx], x[idx]]
            usable = ~bad[rows[idx], x[idx]] & np.isfinite(values)
            total[idx[usable]] += values[usable]
            count[idx[usable]] += 1
            pending[idx[usable]] = False
    out = image.copy()
    out[rows, cols] = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return out


def measure_sources(
    sci: np.ndarray,
    err: np.ndarray,
    dq: np.ndarray,
    *,
    header: fits.Header,
    settings: Settings,
    profile: InstrumentProfile,
    wcs: WCS | None = None,
    gain_e_per_adu: float | None = None,
) -> PhotometryResult:
    """Detect and measure sources on one reduced (background-included) frame.

    Never raises on a degenerate frame -- a frame with no detections returns
    a zero-row table (every column present, correctly typed) and
    ``n_sources=0``. Raises :class:`~robo43.exceptions.PhotometryError` only
    for genuinely invalid input: ``sci``/``err``/``dq`` shape mismatch, or a
    pixel scale that cannot be determined at all (see
    :func:`pixel_scale_arcsec`).
    """
    # A header without CTYPE cards (an unsolved frame) still yields a WCS object, but a
    # non-celestial one: its sky_centroid is a plain list and its "pixel scale" is 3600"/px.
    # Treat it as no WCS at all.
    if wcs is not None and not wcs.has_celestial:
        wcs = None
    sci = np.asarray(sci)
    err = np.asarray(err)
    dq = np.asarray(dq)
    if sci.shape != err.shape or sci.shape != dq.shape:
        msg = f"sci/err/dq shape mismatch: sci={sci.shape}, err={err.shape}, dq={dq.shape}"
        raise PhotometryError(msg)

    ps = settings.photometry
    scale = pixel_scale_arcsec(header, wcs, profile)
    height, width = sci.shape

    bad_mask = (dq.astype(np.int64) & _BAD_PIXEL_FLAGS) != 0

    bkg = estimate_sky_background(sci, bad_mask, ps)
    sky_level = float(np.median(bkg.background))
    sky_rms = float(np.median(bkg.background_rms))

    med, sd = estimate_background(sci)
    fallback_px = ps.seeing_fwhm_arcsec / scale
    fwhm_px = estimate_seeing_fwhm(sci, dq, med, sd, fallback_px=fallback_px)
    fwhm_arcsec = fwhm_px * scale

    # A filter as wide as the seeing merges pairs closer than about 2 FWHM before
    # deblending can see a saddle, so the default is the narrow fixed one.
    kernel, kernel_desc = _detection_kernel(fwhm_px, ps.detect_kernel_scale)

    subtracted = sci.astype(np.float64) - bkg.background
    # Masking a bad column is not enough: the convolution spreads its values
    # into the neighbouring columns (spurious detections), and the masked line
    # cuts a star on it in two. Interpolate across it for detection and
    # photometry instead, and take its pixels out of the segments afterwards.
    column = ((dq.astype(np.int64) & int(DQ.BAD_COLUMN)) != 0) & (
        (dq.astype(np.int64) & int(DQ.SATURATED | DQ.NO_DATA)) == 0
    )
    has_column = bool(column.any())
    if has_column:
        subtracted = _fill_across_columns(subtracted, column, bad_mask)
    convolved = convolve(subtracted, kernel)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        segm = detect_sources(
            convolved,
            threshold=ps.detect_thresh * bkg.background_rms,
            npixels=ps.detect_minarea,
            mask=bad_mask & ~column,
        )

    n_aper = len(ps.aperture_radii_arcsec)

    def no_detections() -> PhotometryResult:
        metrics = _build_metrics(
            settings=settings, profile=profile, header=header, kernel_desc=kernel_desc,
            sky_level=sky_level, sky_rms=sky_rms, fwhm_px=fwhm_px, fwhm_arcsec=fwhm_arcsec,
            scale=scale, n_sources=0, n_satur=0, n_badpix=0, gain_e_per_adu=gain_e_per_adu,
            deblended=True,
        )
        return PhotometryResult(
            table=_empty_table(n_aper), metrics=metrics, fwhm_px=fwhm_px,
            fwhm_arcsec=fwhm_arcsec, sky_level=sky_level, sky_rms=sky_rms, n_sources=0,
            deblended=True,
        )

    if segm is None:
        return no_detections()

    # deblend_sources' watershed path imports scikit-image lazily, and only
    # when a source actually needs watershed splitting -- so this can fail well into
    # a batch run, on the first genuinely blended source, rather than at
    # import time. scikit-image is a runtime dependency of that watershed
    # step that photutils does not declare itself (see pyproject.toml).
    # Catching narrowly: only a missing dependency is degraded gracefully; a
    # genuine deblending failure on real data must still propagate.
    try:
        segm_deblend = deblend_sources(
            convolved,
            segm,
            npixels=ps.deblend_minarea,
            nlevels=ps.deblend_nthresh,
            contrast=ps.deblend_mincont,
            progress_bar=False,
        )
        deblended = True
    except (ImportError, ModuleNotFoundError) as exc:
        logger.warning(
            "deblending skipped because scikit-image is not installed (%s); "
            "blended sources will be merged into single entries.",
            exc,
        )
        segm_deblend = segm
        deblended = False

    if has_column:
        # A label may now be in two pieces, one on each side of the column.
        labels = segm_deblend.data.copy()
        labels[column] = 0
        segm_deblend = SegmentationImage(labels)

    if deblended or has_column:
        # deblend_minarea only bounds what rises above the saddle: a child whose whole
        # segment stays below detect_minarea is noise, not a detection.
        small = segm_deblend.labels[segm_deblend.areas < ps.detect_minarea]
        if small.size:
            segm_deblend.remove_labels(small, relabel=True)
        if segm_deblend.nlabels == 0:
            return no_detections()

    localbkg_width = int(min(50, max(5, round(2.5 * fwhm_px))))

    # Deliberately NOT passing convolved_data=convolved here (a deviation
    # from a literal photutils "pass the matched-filter image" recipe):
    # photutils computes every second-moment-derived shape property
    # (semimajor_sigma/semiminor_sigma/fwhm, and therefore FWHM_IMAGE,
    # A_IMAGE, B_IMAGE, ELONGATION, ELLIPTICITY) from convolved_data
    # unconditionally when it is given, which quadrature-broadens the
    # measured FWHM by the detection kernel's own width (roughly sqrt(2) when
    # that matches the source's). Omitting it (falls back to `subtracted`
    # internally) reproduces SExtractor's own convention, where the
    # detection filter drives thresholding/segmentation only and isophotal
    # shape parameters are measured on the unfiltered image. Kron and
    # circular-aperture flux are unaffected either way -- both are always
    # integrated over `subtracted`, never over convolved_data.
    cat = SourceCatalog(
        subtracted,
        segm_deblend,
        error=err.astype(np.float64),
        wcs=wcs,
        localbkg_width=localbkg_width,
    )
    # A segment with no positive flux has no centroid; one such row would make the
    # Gaia cross-match reject the whole frame.
    located = np.isfinite(cat.xcentroid) & np.isfinite(cat.ycentroid)
    if not located.all():
        cat = cat[np.flatnonzero(located)]
    _bound_kron_radius(cat)

    n = len(cat.labels)

    x_image = np.asarray(cat.xcentroid, dtype=np.float64) + 1.0
    y_image = np.asarray(cat.ycentroid, dtype=np.float64) + 1.0
    flux_auto = np.asarray(cat.kron_flux, dtype=np.float64)
    fluxerr_auto = np.asarray(cat.kron_fluxerr, dtype=np.float64)
    background = np.asarray(cat.local_background, dtype=np.float64)
    flux_max = np.asarray(cat.max_value, dtype=np.float64)
    flux_radius = np.asarray(cat.fluxfrac_radius(0.5).value, dtype=np.float64)
    fwhm_image = np.asarray(cat.fwhm.value, dtype=np.float64)
    a_image = np.asarray(cat.semimajor_sigma.value, dtype=np.float64)
    b_image = np.asarray(cat.semiminor_sigma.value, dtype=np.float64)
    theta_image = np.asarray(cat.orientation.value, dtype=np.float64)
    elongation = np.asarray(cat.elongation.value, dtype=np.float64)
    ellipticity = np.asarray(cat.ellipticity.value, dtype=np.float64)

    if wcs is not None:
        sky = cat.sky_centroid
        alpha = np.asarray(sky.ra.deg, dtype=np.float64)
        delta = np.asarray(sky.dec.deg, dtype=np.float64)
    else:
        alpha = np.full(n, np.nan)
        delta = np.full(n, np.nan)

    radii_px = [r / scale for r in ps.aperture_radii_arcsec]
    flux_aper = np.zeros((n, n_aper), dtype=np.float64)
    fluxerr_aper = np.zeros((n, n_aper), dtype=np.float64)
    for j, radius_px in enumerate(radii_px):
        f, ferr = cat.circular_photometry(radius_px)
        flux_aper[:, j] = f
        fluxerr_aper[:, j] = ferr

    kron_radius = np.asarray(
        getattr(cat.kron_radius, "value", cat.kron_radius), dtype=np.float64
    )
    isoarea = np.asarray(getattr(cat.area, "value", cat.area), dtype=np.float64)
    errx = np.full(n, np.nan)
    erry = np.full(n, np.nan)

    fwhm_world = fwhm_image * scale / 3600.0
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(fluxerr_auto > 0, flux_auto / fluxerr_auto, 0.0)

    mag_auto, magerr_auto = _magnitudes(flux_auto, fluxerr_auto, ps.instrumental_zp)
    mag_aper, magerr_aper = _magnitudes(flux_aper, fluxerr_aper, ps.instrumental_zp)

    flags = np.zeros(n, dtype=np.int32)
    imaflags_iso = np.zeros(n, dtype=np.int32)
    nimaflags_iso = np.zeros(n, dtype=np.int32)

    margin = ps.edge_margin_px
    max_radius_px = max(radii_px, default=0.0)
    bbox_xmin = np.asarray(cat.bbox_xmin)
    bbox_xmax = np.asarray(cat.bbox_xmax)
    bbox_ymin = np.asarray(cat.bbox_ymin)
    bbox_ymax = np.asarray(cat.bbox_ymax)

    parents: dict[int, list[int]] = {}
    for i, label in enumerate(cat.labels):
        sl = cat.slices[i]
        seg_sub = segm_deblend.data[sl]
        seg_here = seg_sub == label

        data_sub = subtracted[sl]
        err_sub = err[sl].astype(np.float64)
        yy, xx = np.nonzero(
            seg_here & ~bad_mask[sl] & np.isfinite(data_sub) & np.isfinite(err_sub)
        )
        flux_iso = float(data_sub[yy, xx].sum())
        if flux_iso > 0:
            var = err_sub[yy, xx] ** 2
            dx = xx + sl[1].start - (x_image[i] - 1.0)
            dy = yy + sl[0].start - (y_image[i] - 1.0)
            errx[i] = np.sqrt(np.sum(var * dx**2)) / flux_iso
            erry[i] = np.sqrt(np.sum(var * dy**2)) / flux_iso

        # A saturated (or otherwise bad-pixel-masked) pixel was excluded from
        # `bad_mask` at detection time, so it was never assigned this
        # source's label -- it shows up as a label-0 hole inside the
        # segment, not as part of it. One iteration of binary dilation
        # closes any such single/few-pixel hole so IMAFLAGS_ISO/
        # NIMAFLAGS_ISO/FLAG_SATURATED can actually see it; it also grows
        # the footprint by one pixel at the true (non-hole) segment
        # boundary, a deliberate, documented over-inclusion in exchange for
        # not silently missing saturation at a source's core.
        # Next to a bad column the dilation must reach one pixel past the
        # bounding box, or a source ending at the column is not flagged.
        box, footprint = sl, seg_here
        if has_column:
            grown = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
            if column[grown].any():
                box, footprint = grown, segm_deblend.data[grown] == label
        seg_here_dilated = binary_dilation(footprint, iterations=1)
        dq_sub = dq[box][seg_here_dilated]

        combined = int(np.bitwise_or.reduce(dq_sub)) if dq_sub.size else 0
        imaflags_iso[i] = combined
        nimaflags_iso[i] = int(np.count_nonzero(dq_sub.astype(np.int64) & int(FATAL_FLAGS)))
        if combined & int(DQ.SATURATED):
            flags[i] |= FLAG_SATURATED
        if combined & int(DQ.NONLINEAR):
            flags[i] |= FLAG_NONLINEAR

        pre_sub = segm.data[sl][seg_here]  # parent lookup uses the true segment only
        parent = int(pre_sub[0]) if pre_sub.size else 0
        parents.setdefault(parent, []).append(i)

        if (
            bbox_xmin[i] < margin
            or bbox_xmax[i] > width - 1 - margin
            or bbox_ymin[i] < margin
            or bbox_ymax[i] > height - 1 - margin
        ):
            flags[i] |= FLAG_TRUNCATED

        if max_radius_px > 0:
            xi, yi = x_image[i] - 1.0, y_image[i] - 1.0
            if (
                xi - max_radius_px < 0
                or xi + max_radius_px >= width
                or yi - max_radius_px < 0
                or yi + max_radius_px >= height
            ):
                flags[i] |= FLAG_APERTURE_INCOMPLETE

    for members in parents.values():
        if len(members) > 1:
            for i in members:
                flags[i] |= FLAG_NEIGHBOR | FLAG_DEBLENDED

    bad_phot = ~np.isfinite(flux_auto) | (flux_auto <= 0)
    flags[bad_phot] |= FLAG_BAD_PHOTOMETRY

    n_satur = int(np.count_nonzero(flags & FLAG_SATURATED))
    # A source counts as touching a bad pixel when any pixel in its segment
    # carries a FATAL_FLAGS bit -- the same NIMAFLAGS_ISO this table also
    # reports per-source (mirrors quality.py's BADPIX cut, IMAFLAGS_ISO != 0).
    n_badpix = int(np.count_nonzero(nimaflags_iso > 0))

    if wcs is not None:
        matrix = wcs.pixel_scale_matrix * 3600.0  # arcsec per pixel
        lng, lat = wcs.wcs.lng, wcs.wcs.lat
        ra_err = np.hypot(matrix[lng, 0] * errx, matrix[lng, 1] * erry)
        dec_err = np.hypot(matrix[lat, 0] * errx, matrix[lat, 1] * erry)
    else:
        ra_err = np.full(n, np.nan)
        dec_err = np.full(n, np.nan)

    table = Table(
        {
            "NUMBER": np.arange(1, n + 1, dtype=np.int32),
            "X_IMAGE": x_image,
            "Y_IMAGE": y_image,
            "ERRX_IMAGE": errx.astype(np.float32),
            "ERRY_IMAGE": erry.astype(np.float32),
            "ALPHA_J2000": alpha,
            "DELTA_J2000": delta,
            "RA_ERR_arcsec": ra_err.astype(np.float32),
            "DEC_ERR_arcsec": dec_err.astype(np.float32),
            "FLUX_AUTO": flux_auto.astype(np.float32),
            "FLUXERR_AUTO": fluxerr_auto.astype(np.float32),
            "MAG_AUTO": mag_auto,
            "MAGERR_AUTO": magerr_auto,
            "FLUX_APER": flux_aper.astype(np.float32),
            "FLUXERR_APER": fluxerr_aper.astype(np.float32),
            "MAG_APER": mag_aper,
            "MAGERR_APER": magerr_aper,
            "BACKGROUND": background.astype(np.float32),
            "FLUX_MAX": flux_max.astype(np.float32),
            "FLUX_RADIUS": flux_radius.astype(np.float32),
            "KRON_RADIUS": kron_radius.astype(np.float32),
            "ISOAREA_IMAGE": isoarea.astype(np.float32),
            "FWHM_IMAGE": fwhm_image.astype(np.float32),
            "FWHM_WORLD": fwhm_world.astype(np.float32),
            "A_IMAGE": a_image.astype(np.float32),
            "B_IMAGE": b_image.astype(np.float32),
            "THETA_IMAGE": theta_image.astype(np.float32),
            "ELONGATION": elongation.astype(np.float32),
            "ELLIPTICITY": ellipticity.astype(np.float32),
            "FLAGS": flags,
            "IMAFLAGS_ISO": imaflags_iso,
            "NIMAFLAGS_ISO": nimaflags_iso,
            "SNR": snr.astype(np.float32),
            "RA": alpha.copy(),
            "DEC": delta.copy(),
            "FWHM": (fwhm_image * scale).astype(np.float32),
            "FLUX": flux_auto.astype(np.float32),
            "FLUX_ERR": fluxerr_auto.astype(np.float32),
            "MAG": mag_auto.copy(),
            "MAG_ERR": magerr_auto.copy(),
            "GAIA_SOURCE_ID": np.full(n, -1, dtype=np.int64),
        },
        names=COLUMN_NAMES,
    )

    metrics = _build_metrics(
        settings=settings, profile=profile, header=header, kernel_desc=kernel_desc,
        sky_level=sky_level, sky_rms=sky_rms, fwhm_px=fwhm_px, fwhm_arcsec=fwhm_arcsec,
        scale=scale, n_sources=n, n_satur=n_satur, n_badpix=n_badpix,
        gain_e_per_adu=gain_e_per_adu, deblended=deblended,
    )

    return PhotometryResult(
        table=table, metrics=metrics, fwhm_px=fwhm_px, fwhm_arcsec=fwhm_arcsec,
        sky_level=sky_level, sky_rms=sky_rms, n_sources=n, deblended=deblended,
    )
