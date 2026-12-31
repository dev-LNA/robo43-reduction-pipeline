"""Colour composites from three channels -- ``robo43 colour``.

Replaces the legacy ``src/make_coloured_images.py`` (interface contract section 4.6, Appendix A
bugs 13, 14, 37, 38).  Each channel (R, G, B) is either one ready product (a coadd from
``robo43 coadd``, or a single ``_proc.fits``) or a list of ``_proc.fits`` frames, which are
coadded through :func:`robo43.products.coadd.coadd_frames` -- there is no private stacking here.

1. **Common grid**: the WCS of one channel (``wcs_from``), optionally cut by ``cutout``.  Frame
   channels are coadded *directly onto it* (one interpolation), product channels are reprojected.
2. **Exposure scaling**: every channel is converted to a count *rate* (``SCI / EXPREF`` for a coadd,
   ``TEXPTIME / NCOMBINE`` when it carries no ``EXPREF``, else ``EXPTIME``) before anything is
   combined; the legacy ``np.nansum`` made the channel with more frames simply brighter.
3. **PSF matching** (optional, ``match_psf``): the FWHM of each channel is taken from its
   ``CATALOG`` when it has one, else fitted on small cutouts of detected stars
   (:func:`measure_fwhm`, ``fit_shape`` of ``fwhm_fit_size`` pixels -- never the whole image); the
   sharper channels are convolved with a Gaussian of FWHM ``sqrt(fwhm_max**2 - fwhm_i**2)``.
4. **Stretch** (:func:`lupton_composite`): optional smoothing, black point from a common sky
   subtraction, one common normalisation (so the exposure-scaled colour balance survives), the
   per-channel weights, then ``astropy``'s Lupton asinh stretch with percentile limits.
5. **Outputs** (:func:`write_colour`): an annotated PNG, optionally a bare print-resolution PNG, a
   3-plane FITS cube of the (matched, smoothed) rate images with WCS and the parameters in the
   header, and a JSON sidecar of the parameters.

Colour balance caveat: the planes are count rates in each band's own instrumental units; unless
the bands share a photometric zero point (they generally do not), ``rgb_weights`` is how the
balance is set.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits
from astropy.visualization import make_lupton_rgb
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy import ndimage

import robo43
from robo43.exceptions import ProductError
from robo43.io.fits_io import write_fits
from robo43.products.coadd import (
    FrameInfo,
    choose_reference,
    coadd_frames,
    cutout_grid,
    detect_stars,
    frame_grid,
    read_frame_info,
    read_wcs,
    reproject_arrays,
    select_frames,
)
from robo43.products.dq import DQ_DTYPE, FATAL_FLAGS
from robo43.provenance import identity_cards

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from robo43.config import Settings

__all__ = [
    "CHANNELS",
    "Channel",
    "ChannelSpec",
    "ColourResult",
    "exposure_seconds",
    "gaussian_degrade",
    "kernel_fwhm",
    "lupton_composite",
    "make_colour",
    "measure_fwhm",
    "output_paths",
    "prepare_channel",
    "write_colour",
]

logger = logging.getLogger(__name__)

CHANNELS: tuple[str, ...] = ("R", "G", "B")
_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_FWHM_GUESS_PX = 3.0
_MIN_FWHM_STARS = 3
_PERCENTILE_SAMPLE = 2_000_000


# ---------------------------------------------------------------------------------------------
# channels
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class ChannelSpec:
    """One channel's input: a ready ``product`` or the selected ``frames`` to coadd."""

    name: str
    paths: list[Path]
    kind: str  # "product" | "frames"
    frames: list[FrameInfo] = field(default_factory=list)
    skipped: list[tuple[FrameInfo, str]] = field(default_factory=list)
    reference: FrameInfo | None = None

    def grid(self) -> tuple[WCS, tuple[int, int]]:
        """The channel's native ``(wcs, (ny, nx))``."""
        path = self.reference.path if self.reference is not None else self.paths[0]
        return frame_grid(path)


@dataclass(slots=True)
class Channel:
    """A channel rendered onto the common grid, as a count rate."""

    name: str
    rate: np.ndarray  # float32, NaN where the channel has no data
    spec: ChannelSpec
    exposure_s: float
    exposure_source: str
    texptime: float | None
    ncombine: int | None
    bunit: str
    object_name: str | None
    filter_name: str | None
    fwhm_px: float | None = None
    fwhm_source: str | None = None
    sky: float | None = None
    matched_with_fwhm_px: float | None = None


def prepare_channel(
    name: str, paths: Sequence[str | Path], settings: Settings, *, rms_max: float
) -> ChannelSpec:
    """Classify ``paths`` as one product or a frame list (frames are selected as in ``coadd``)."""
    files = [Path(p) for p in paths]
    if not files:
        msg = f"channel {name}: no input files"
        raise ProductError(msg)
    if len(files) == 1:
        return ChannelSpec(name=name, paths=files, kind="product")
    infos = [read_frame_info(p, settings) for p in files]
    accepted, skipped = select_frames(infos, rms_max=rms_max)
    if len(accepted) < settings.coadd.min_frames:
        msg = (
            f"channel {name}: {len(accepted)} usable frame(s), fewer than "
            f"coadd.min_frames = {settings.coadd.min_frames}"
        )
        raise ProductError(msg)
    if len({i.group for i in accepted}) > 1:
        logger.warning("channel %s mixes several (object, filter) groups", name)
    return ChannelSpec(
        name=name,
        paths=files,
        kind="frames",
        frames=accepted,
        skipped=skipped,
        reference=choose_reference(accepted),
    )


def exposure_seconds(header: fits.Header) -> tuple[float, str]:
    """Seconds of exposure that the ``SCI`` counts of a product correspond to.

    ``EXPREF`` (a coadd: counts per ``EXPREF`` s), else ``TEXPTIME / NCOMBINE`` (a coadd
    without flux scaling: the mean exposure), else ``EXPTIME`` (a single frame); ``(1.0,
    "none")`` when the header says nothing, so such a channel is left unscaled.
    """

    def positive(key: str) -> float | None:
        try:
            value = float(header[key])
        except (KeyError, TypeError, ValueError):
            return None
        return value if value > 0 and math.isfinite(value) else None

    expref = positive("EXPREF")
    if expref is not None:
        return expref, "EXPREF"
    texptime, ncombine = positive("TEXPTIME"), positive("NCOMBINE")
    if texptime is not None and ncombine is not None:
        return texptime / ncombine, "TEXPTIME/NCOMBINE"
    exptime = positive("EXPTIME")
    if exptime is not None:
        return exptime, "EXPTIME"
    return 1.0, "none"


def _catalog_fwhm_arcsec(path: Path) -> float | None:
    with fits.open(path) as hdul:
        if "CATALOG" not in hdul:
            return None
        value = hdul["CATALOG"].header.get("FWHMARC")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 and math.isfinite(out) else None


def _render_product(
    path: Path, grid: tuple[WCS, tuple[int, int]]
) -> tuple[np.ndarray, fits.Header]:
    """A ready product's ``SCI`` reprojected onto ``grid`` (NaN where it has no good data)."""
    wcs_out, shape_out = grid
    with fits.open(path) as hdul:
        sci = np.array(hdul["SCI"].data, dtype=np.float32)
        err = np.array(hdul["ERR"].data, dtype=np.float32)
        dq = np.array(hdul["DQ"].data, dtype=DQ_DTYPE)
        header = hdul["SCI"].header.copy()
        wcs_in = read_wcs(header, hdul)
    bad = ((dq.astype(np.int64) & int(FATAL_FLAGS)) != 0) | ~np.isfinite(sci) | ~np.isfinite(err)
    bad |= err <= 0
    sci_r, _err_r, _valid, _covered = reproject_arrays(sci, err, bad, wcs_in, wcs_out, shape_out)
    return sci_r, header


def render_channel(
    spec: ChannelSpec,
    settings: Settings,
    grid: tuple[WCS, tuple[int, int]],
    *,
    scratch_dir: str | Path | None = None,
) -> Channel:
    """Bring one channel onto ``grid`` as a count rate (coadding it first if it is a frame list)."""
    if spec.kind == "product":
        sci, header = _render_product(spec.paths[0], grid)
        exposure, source = exposure_seconds(header)
        texptime = header.get("TEXPTIME")
        ncombine = header.get("NCOMBINE")
        bunit = str(header.get("BUNIT", "electron"))
    else:
        assert spec.reference is not None
        result = coadd_frames(
            spec.frames, settings, reference=spec.reference, grid=grid, scratch_dir=scratch_dir
        )
        sci = np.where(result.product.weight > 0, result.product.sci, np.nan).astype(np.float32)
        header = result.product.header
        exposure, source = exposure_seconds(header)
        texptime, ncombine = result.total_exptime, result.n_combine
        bunit = result.product.bunit
        if result.skipped_no_overlap:
            logger.warning(
                "channel %s: %d frame(s) off the grid", spec.name, len(result.skipped_no_overlap)
            )
    if source == "none":
        logger.warning(
            "channel %s: no EXPREF/TEXPTIME/EXPTIME; its counts are left unscaled", spec.name
        )
    rate = (sci / np.float32(exposure)).astype(np.float32)
    return Channel(
        name=spec.name,
        rate=rate,
        spec=spec,
        exposure_s=float(exposure),
        exposure_source=source,
        texptime=None if texptime is None else float(texptime),
        ncombine=None if ncombine is None else int(ncombine),
        bunit=bunit,
        object_name=header.get("OBJECT"),
        filter_name=header.get("FILTER"),
    )


# ---------------------------------------------------------------------------------------------
# PSF matching
# ---------------------------------------------------------------------------------------------


def measure_fwhm(image: np.ndarray, *, fit_size: int = 11, max_stars: int = 40) -> float | None:
    """Median FWHM (pixels) of the stars of ``image``, fitted on ``fit_size``-pixel cutouts.

    Legacy bug 38 passed the whole image as ``fit_shape``; here it is ``(fit_size, fit_size)``.
    The brightest tenth of the detections is skipped (saturated cores fit badly).  ``None`` when
    fewer than three stars fit.
    """
    from photutils.psf import fit_fwhm

    valid = np.isfinite(image)
    margin = fit_size // 2 + 1
    xy = detect_stars(image, valid, margin=margin)
    if len(xy) < _MIN_FWHM_STARS:
        return None
    start = len(xy) // 10 if len(xy) >= 20 else 0
    xy = xy[start : start + max_stars]
    sky = float(np.nanmedian(image))
    data = np.nan_to_num(image - sky, nan=0.0).astype(np.float64)
    try:
        fits_ = np.asarray(
            fit_fwhm(data, xypos=xy, fwhm=_FWHM_GUESS_PX, fit_shape=(fit_size, fit_size))
        )
    except Exception as exc:
        logger.warning("FWHM fit failed: %s", exc)
        return None
    good = fits_[np.isfinite(fits_) & (fits_ > 0.5) & (fits_ < fit_size)]
    if good.size < _MIN_FWHM_STARS:
        return None
    return float(np.median(good))


def kernel_fwhm(fwhm_target: float, fwhm_i: float) -> float:
    """FWHM of the Gaussian that degrades a PSF of ``fwhm_i`` to ``fwhm_target`` (pixels)."""
    return math.sqrt(max(fwhm_target**2 - fwhm_i**2, 0.0))


def gaussian_degrade(image: np.ndarray, fwhm_kernel_px: float) -> np.ndarray:
    """Convolve with a Gaussian of the given FWHM, NaN-aware (``NaN`` stays ``NaN``)."""
    if fwhm_kernel_px <= 0:
        return image
    sigma = fwhm_kernel_px * _FWHM_TO_SIGMA
    valid = np.isfinite(image)
    weights = ndimage.gaussian_filter(valid.astype(np.float32), sigma)
    smoothed = ndimage.gaussian_filter(np.where(valid, image, 0.0).astype(np.float32), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = smoothed / weights
    out[~valid] = np.nan
    return out.astype(np.float32)


def _measure_channel_fwhm(
    channel: Channel, pixel_scale_arcsec: float, *, fit_size: int, max_stars: int
) -> None:
    if channel.spec.kind == "product":
        arcsec = _catalog_fwhm_arcsec(channel.spec.paths[0])
        if arcsec is not None:
            channel.fwhm_px = arcsec / pixel_scale_arcsec
            channel.fwhm_source = "catalog"
            return
    fwhm = measure_fwhm(channel.rate, fit_size=fit_size, max_stars=max_stars)
    channel.fwhm_px = fwhm
    channel.fwhm_source = "fit" if fwhm is not None else None


def _match_psf(
    channels: Mapping[str, Channel], pixel_scale_arcsec: float, settings: Settings
) -> float | None:
    cs = settings.colour
    for ch in channels.values():
        _measure_channel_fwhm(
            ch, pixel_scale_arcsec, fit_size=cs.fwhm_fit_size, max_stars=cs.fwhm_max_stars
        )
        logger.info(
            "channel %s FWHM: %s px (%s)",
            ch.name,
            "unknown" if ch.fwhm_px is None else f"{ch.fwhm_px:.2f}",
            ch.fwhm_source,
        )
    known = [c.fwhm_px for c in channels.values() if c.fwhm_px is not None]
    if len(known) < 2:
        logger.warning("PSF matching skipped: the FWHM of fewer than two channels is known")
        return None
    target = max(known)
    for ch in channels.values():
        if ch.fwhm_px is None:
            logger.warning("channel %s: FWHM unknown, left unmatched", ch.name)
            continue
        kernel = kernel_fwhm(target, ch.fwhm_px)
        if kernel > 0:
            ch.rate = gaussian_degrade(ch.rate, kernel)
        ch.matched_with_fwhm_px = kernel
    return target


# ---------------------------------------------------------------------------------------------
# stretch
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Stretch:
    rgb: np.ndarray  # (ny, nx, 3) uint8
    sky: tuple[float, ...]
    norm: float
    low: float
    high: float
    stretch_value: float


def lupton_composite(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    *,
    low_percentile: float = 5.0,
    high_percentile: float = 99.0,
    stretch: float = 1.0,
    q: float = 20.0,
    weights: Sequence[float] = (1.0, 1.0, 1.0),
    smooth_sigma: float = 0.0,
    subtract_sky: bool = True,
) -> _Stretch:
    """Lupton asinh RGB of three rate images (NaN = no data, painted black).

    The sky (median of each channel) is subtracted, the three are divided by their *common*
    maximum -- a per-channel maximum would undo the exposure scaling -- and multiplied by
    ``weights``.  The black point is the ``low_percentile`` of the three together and the linear
    stretch range ``(high_percentile - low_percentile)`` times ``stretch``.
    """
    planes = [np.asarray(c, dtype=np.float32) for c in (r, g, b)]
    if smooth_sigma > 0:
        planes = [
            np.where(
                np.isfinite(c),
                ndimage.gaussian_filter(np.nan_to_num(c, nan=0.0), smooth_sigma)
                / np.maximum(
                    ndimage.gaussian_filter(np.isfinite(c).astype(np.float32), smooth_sigma), 1e-6
                ),
                np.nan,
            ).astype(np.float32)
            for c in planes
        ]
    sky = tuple(float(np.nanmedian(c)) if subtract_sky else 0.0 for c in planes)
    planes = [c - np.float32(s) for c, s in zip(planes, sky, strict=True)]
    peak = max(float(np.nanmax(c)) for c in planes)
    if not peak > 0:
        msg = "the channels have no signal above their sky"
        raise ProductError(msg)
    planes = [c / np.float32(peak) * np.float32(w) for c, w in zip(planes, weights, strict=True)]
    values = np.concatenate([_subsample(c) for c in planes])
    low, high = (float(v) for v in np.nanpercentile(values, [low_percentile, high_percentile]))
    stretch_value = (high - low) * stretch
    if not stretch_value > 0:
        msg = f"degenerate stretch range (low {low:g}, high {high:g}); adjust the percentiles"
        raise ProductError(msg)
    filled = [np.nan_to_num(c, nan=low) for c in planes]
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = make_lupton_rgb(
            filled[0], filled[1], filled[2], minimum=low, stretch=stretch_value, Q=q
        )
    return _Stretch(rgb=rgb, sky=sky, norm=peak, low=low, high=high, stretch_value=stretch_value)


def _subsample(plane: np.ndarray) -> np.ndarray:
    step = max(1, math.ceil(math.sqrt(plane.size / _PERCENTILE_SAMPLE)))
    values = plane[::step, ::step].ravel()
    return values[np.isfinite(values)]


# ---------------------------------------------------------------------------------------------
# the composite
# ---------------------------------------------------------------------------------------------


@dataclass(slots=True)
class ColourResult:
    """A finished composite, not yet on disk."""

    rgb: np.ndarray  # (ny, nx, 3) uint8
    planes: np.ndarray  # (3, ny, nx) float32 rate images, R/G/B
    wcs: WCS
    channels: dict[str, Channel]
    params: dict[str, Any]
    object_name: str | None


def make_colour(
    specs: Mapping[str, ChannelSpec],
    settings: Settings,
    *,
    wcs_from: str = "G",
    cutout: Sequence[float] | None = None,
    subtract_sky: bool = True,
    scratch_dir: str | Path | None = None,
) -> ColourResult:
    """Align, exposure-scale, optionally PSF-match and stretch the R, G and B channels."""
    wcs_from = wcs_from.upper()
    if set(specs) != set(CHANNELS):
        msg = f"need exactly the channels {CHANNELS}, got {tuple(specs)}"
        raise ProductError(msg)
    if wcs_from not in specs:
        msg = f"wcs_from must be one of {CHANNELS}"
        raise ProductError(msg)
    wcs, shape = specs[wcs_from].grid()
    if cutout is not None:
        wcs, shape = cutout_grid(wcs, shape, cutout)
    grid = (wcs, shape)
    pixel_scale = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0

    channels = {
        name: render_channel(specs[name], settings, grid, scratch_dir=scratch_dir)
        for name in CHANNELS
    }
    cs = settings.colour
    target_fwhm = _match_psf(channels, pixel_scale, settings) if cs.match_psf else None

    stretch = lupton_composite(
        channels["R"].rate,
        channels["G"].rate,
        channels["B"].rate,
        low_percentile=cs.low_percentile,
        high_percentile=cs.high_percentile,
        stretch=cs.stretch,
        q=cs.q,
        weights=cs.rgb_weights,
        smooth_sigma=cs.smooth_sigma,
        subtract_sky=subtract_sky,
    )
    for ch, sky in zip(channels.values(), stretch.sky, strict=True):
        ch.sky = sky
    planes = np.stack([channels[n].rate for n in CHANNELS]).astype(np.float32)
    object_name = next((c.object_name for c in channels.values() if c.object_name), None)

    params: dict[str, Any] = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "robo43_version": robo43.pipeline_version(),
        "config_hash": settings.config_hash(),
        "colour_settings": dataclasses.asdict(cs),
        "wcs_from": wcs_from,
        "cutout": None if cutout is None else [float(v) for v in cutout],
        "subtract_sky": subtract_sky,
        "shape": [int(shape[0]), int(shape[1])],
        "pixel_scale_arcsec": pixel_scale,
        "psf_matching": bool(cs.match_psf),
        "fwhm_target_px": target_fwhm,
        "stretch": {
            "sky": list(stretch.sky),
            "norm": stretch.norm,
            "low": stretch.low,
            "high": stretch.high,
            "stretch_value": stretch.stretch_value,
        },
        "channels": {
            name: {
                "kind": ch.spec.kind,
                "files": [str(p) for p in ch.spec.paths],
                "n_frames_used": len(ch.spec.frames) if ch.spec.kind == "frames" else None,
                "skipped": [{"path": str(i.path), "reason": why} for i, why in ch.spec.skipped],
                "object": ch.object_name,
                "filter": ch.filter_name,
                "exposure_s": ch.exposure_s,
                "exposure_source": ch.exposure_source,
                "texptime": ch.texptime,
                "ncombine": ch.ncombine,
                "fwhm_px": ch.fwhm_px,
                "fwhm_source": ch.fwhm_source,
                "psf_kernel_fwhm_px": ch.matched_with_fwhm_px,
                "sky_rate": ch.sky,
            }
            for name, ch in channels.items()
        },
    }
    return ColourResult(
        rgb=stretch.rgb,
        planes=planes,
        wcs=wcs,
        channels=channels,
        params=params,
        object_name=object_name,
    )


# ---------------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------------


def output_paths(outdir: str | Path, name: str, *, for_print: bool = False) -> dict[str, Path]:
    """The files :func:`write_colour` creates for a composite called ``name``."""
    base = Path(outdir)
    stem = re.sub(r"[^0-9A-Za-z]+", "", name).upper() or "COLOUR"
    paths = {
        "png": base / f"{stem}_colour.png",
        "fits": base / f"{stem}_colour.fits",
        "json": base / f"{stem}_colour.json",
    }
    if for_print:
        paths["png_print"] = base / f"{stem}_colour_print.png"
    return paths


def _header_cards(result: ColourResult) -> list[tuple[str, Any, str]]:
    p = result.params
    cs = p["colour_settings"]
    cards: list[tuple[str, Any, str]] = [
        *identity_cards("photometry"),
        ("PIPECFG", p["config_hash"], "config hash"),
        ("COLSTRCH", cs["stretch"], "stretch multiplier"),
        ("COLQ", cs["q"], "Lupton Q"),
        ("COLLOWP", cs["low_percentile"], "black-point percentile"),
        ("COLHIGHP", cs["high_percentile"], "upper percentile"),
        ("COLSMOOT", cs["smooth_sigma"], "smoothing sigma, pixels"),
        ("COLPSF", p["psf_matching"], "channels PSF-matched"),
        ("COLWCS", p["wcs_from"], "channel that supplied the WCS"),
        ("COLSKYSB", p["subtract_sky"], "channel medians subtracted before the stretch"),
        ("COLNORM", p["stretch"]["norm"], "common normalisation (rate units)"),
        ("COLLOW", p["stretch"]["low"], "black point after normalisation"),
        ("COLSTRV", p["stretch"]["stretch_value"], "Lupton stretch value"),
    ]
    if p["fwhm_target_px"] is not None:
        cards.append(("COLFWHM", p["fwhm_target_px"], "common FWHM, pixels"))
    if p["cutout"] is not None:
        for key, value in zip(("CUTRA", "CUTDEC", "CUTW", "CUTH"), p["cutout"], strict=True):
            cards.append((key, value, "cutout RA/DEC deg, width/height px"))
    for i, name in enumerate(CHANNELS):
        ch = result.channels[name]
        cards.extend(
            [
                (f"CHANNEL{i + 1}", name, f"plane {i + 1}"),
                (f"RGBW{name}", p["colour_settings"]["rgb_weights"][i], f"weight of {name}"),
                (f"EXPS_{name}", ch.exposure_s, f"exposure the {name} counts refer to, s"),
                (f"TEXP_{name}", ch.texptime, f"total exposure of {name}, s"),
                (f"NCMB_{name}", ch.ncombine, f"frames combined in {name}"),
                (f"FILT_{name}", ch.filter_name, f"filter of {name}"),
                (f"FWHM_{name}", ch.fwhm_px, f"FWHM of {name} before matching, px"),
            ]
        )
    return cards


def write_colour(
    result: ColourResult,
    outdir: str | Path,
    name: str,
    *,
    overwrite: bool = False,
    for_print: bool = False,
    dpi: int | None = None,
    print_dpi: int | None = None,
) -> dict[str, Path]:
    """Write the PNG, the FITS cube and the JSON sidecar (plus a print PNG with ``for_print``).

    Nothing is written, and :class:`~robo43.exceptions.ProductError` is raised, if any target
    exists and ``overwrite`` is false.
    """
    paths = output_paths(outdir, name, for_print=for_print)
    existing = [p.name for p in paths.values() if p.exists()]
    if existing and not overwrite:
        msg = f"{', '.join(existing)} already exist(s) in {outdir} (pass --clobber to replace)"
        raise ProductError(msg)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    cs = result.params["colour_settings"]
    _write_png(result, paths["png"], dpi=dpi or cs["dpi"])
    if for_print:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.imsave(paths["png_print"], result.rgb, origin="lower", dpi=print_dpi or cs["print_dpi"])

    header = fits.Header()
    header.update(result.wcs.to_header(relax=True))
    header["BUNIT"] = (f"{next(iter(result.channels.values())).bunit}/s", "rate = SCI / exposure")
    for key, value, comment in _header_cards(result):
        if value is not None:
            header[key] = (value, comment)
    cube = fits.PrimaryHDU(data=result.planes, header=header)
    write_fits(paths["fits"], fits.HDUList([cube]), overwrite=overwrite)

    payload = {**result.params, "outputs": {k: str(v) for k, v in paths.items()}}
    paths["json"].write_text(json.dumps(payload, indent=2, default=str))
    return paths


def _write_png(result: ColourResult, path: Path, *, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection=result.wcs)
    ax.imshow(result.rgb, origin="lower")
    ax.set_xlabel("RA")
    ax.set_ylabel("Dec")
    ax.grid(color="white", ls="dotted")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
