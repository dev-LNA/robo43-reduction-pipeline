"""The polarimetry stage: one waveplate sequence of reduced frames -> one product.

A sequence is processed in two steps so that all sequences of a run can be
prepared before any is measured: :func:`prepare_sequence` detects the sources on
every frame and measures the beam offset on the reference (brightest) frame;
:func:`measure_sequence` pairs the beams, measures them in every frame, fits the
Stokes parameters and writes the product.  The split exists for sparse fields:
their offset is cross-checked against the other sequences of the same night.

Neither step raises: a failure is recorded as
:class:`~robo43.polarimetry.flags.SequenceFail` bits in the status row and, where
possible, in an empty product.

A product is never silently replaced (contract section 1): the previous version
is kept under ``<night>/superseded/<PRODUUID>/``, and a failed attempt leaves an
existing good product in place (the status row then has an empty ``uuid``).
"""

from __future__ import annotations

import logging
import math
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.convolution import convolve
from astropy.io import fits
from photutils.segmentation import (
    SourceCatalog,
    deblend_sources,
    detect_sources,
    make_2dgaussian_kernel,
)
from photutils.utils.exceptions import NoDetectionsWarning

from robo43.astrometry.centroids import estimate_background, measure_fwhm
from robo43.photometry.catalog import estimate_sky_background
from robo43.polarimetry.beams import BeamOffset, measure_beam_offset, pair_beams
from robo43.polarimetry.flags import SequenceFail, SourceFlag
from robo43.polarimetry.photometry import frame_shift, measure_beams
from robo43.polarimetry.product import write_sequence_product
from robo43.polarimetry.stokes import (
    best_aperture,
    fit_half_wave,
    fit_quarter_wave,
    linear_sigma_p,
    polarization,
)
from robo43.products.catalog import flux_unit_from_bunit
from robo43.products.dq import DQ
from robo43.products.failflag import FailFlag
from robo43.products.versioning import new_uuid, read_uuid, write_versioned
from robo43.provenance import provenance_cards

if TYPE_CHECKING:
    from robo43.config import Settings
    from robo43.polarimetry.sequences import PolFrame, Sequence

__all__ = [
    "STATUS_FIELDNAMES",
    "InputInfo",
    "Prepared",
    "measure_sequence",
    "prepare_sequence",
    "product_path",
    "reference_offsets",
]

logger = logging.getLogger(__name__)

STATUS_FIELDNAMES: tuple[str, ...] = (
    "product",
    "night",
    "object",
    "filter",
    "n_frames",
    "positions",
    "n_pairs",
    "beam_dx",
    "beam_dy",
    "offset_method",
    "status",
    "failflag",
    "reason",
    "target_id",
    "target_p",
    "target_p_err",
    "target_theta",
    "duration_s",
    "polcfg",
    "instrume",
    "channel",
    "retarder",
    "uuid",  # PRODUUID written by this run; empty when nothing was written
)

#: Defects that keep a pixel out of detection.  Saturated pixels stay in, so that
#: a saturated bright star is still found (and flagged by the photometry).
_DETECT_BAD = int(DQ.NO_DATA | DQ.DEAD | DQ.HOT | DQ.BAD_COLUMN)

#: Aperture flags that keep an aperture from being chosen as the best one.
_AVOID = int(SourceFlag.EDGE | SourceFlag.SATURATED | SourceFlag.PARTNER_CONTAMINATED)

_FITS_SUFFIX = re.compile(r"\.(fits|fit|fts)(\.fz|\.gz)?$", re.IGNORECASE)


@dataclass
class Detections:
    """Sources of one frame, brightest first (0-based pixels, electrons)."""

    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray
    fwhm_px: float

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])


@dataclass(frozen=True)
class InputInfo:
    """What the product records about one input frame (from its SCI header)."""

    rawfile: str
    product_uuid: str = ""
    exptime: float = math.nan
    unit: str | None = None  #: ``electron`` or ``adu``; None when the header is unreadable
    instprof: str | None = None
    instpver: str | None = None
    telescop: str | None = None


@dataclass
class Prepared:
    """A sequence after detection, and what is already known about its fate."""

    sequence: Sequence
    path: Path
    detections: list[Detections] = field(default_factory=list)
    reference: int = 0
    shape: tuple[int, int] = (0, 0)
    pointing: tuple[str | None, str | None] = (None, None)
    offset: BeamOffset | None = None
    flags: SequenceFail = SequenceFail.OK
    reason: str = ""
    exists: bool = False
    duration_s: float = 0.0
    inputs: list[InputInfo] = field(default_factory=list)  #: one per frame of the sequence

    @property
    def flux_unit(self) -> str | None:
        """The one flux unit of the inputs; None when mixed or unknown."""
        units = {info.unit for info in self.inputs if info.unit}
        return units.pop() if len(units) == 1 else None

    @property
    def binning(self) -> int:
        """Horizontal binning factor of the sequence."""
        return max(1, int(str(self.sequence.frames[0].config_key[-1]).split("x")[0]))


@dataclass(frozen=True)
class ReferenceOffset:
    """A robustly measured beam offset other sequences can be checked against."""

    offset: BeamOffset
    group: tuple[Any, ...]
    filter: str
    name: str


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+_-]", "", str(text)) or "unknown"


def product_path(outdir: Path, sequence: Sequence) -> Path:
    """``<outdir>/<night>/polarimetry/<object>_<filter>_<first raw stem>_pol.fits``.

    The night level is left out when ``outdir`` is already that night's directory
    (as in ``robo43 db run``).
    """
    first = sequence.frames[0]
    base = outdir if outdir.name == first.night else outdir / first.night
    stem = _FITS_SUFFIX.sub("", first.raw_name)
    name = "_".join(_safe(part) for part in (first.object_key, first.filter, stem))
    return base / "polarimetry" / f"{name}_pol.fits"


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, fits.Header]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)
        with fits.open(path) as hdul:
            sci = np.array(hdul["SCI"].data, dtype=float)
            err = np.array(hdul["ERR"].data, dtype=float)
            dq = np.array(hdul["DQ"].data)
            header = hdul["SCI"].header.copy()
    return sci, err, dq, header


def _input_info(frame: PolFrame) -> InputInfo:
    """Provenance of one input; never raises (the measurement reports unreadable files)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", fits.verify.VerifyWarning)
            header = fits.getheader(frame.path, "SCI")
        exptime = header.get("EXPTIME")
        return InputInfo(
            rawfile=str(header.get("RAWFILE") or frame.raw_name),
            product_uuid=str(header.get("PRODUUID") or ""),
            exptime=math.nan if exptime is None else float(exptime),
            unit=flux_unit_from_bunit(header.get("BUNIT")),
            instprof=header.get("INSTPROF"),
            instpver=header.get("INSTPVER"),
            telescop=header.get("TELESCOP"),
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logger.warning("cannot read the header of %s: %s", frame.path, exc)
        return InputInfo(rawfile=frame.raw_name)


def detect(sci: np.ndarray, dq: np.ndarray, settings: Settings) -> Detections:
    """Segmentation detection, with the sky model of the photometry stage."""
    ps = settings.photometry
    bad = ~np.isfinite(sci) | ((dq.astype(np.int64) & _DETECT_BAD) != 0)
    clean = np.where(np.isfinite(sci), sci, 0.0)
    med, sd = estimate_background(clean)
    fwhm = measure_fwhm(clean, med, sd, fallback_px=4.0)
    background = estimate_sky_background(clean, bad, ps)
    subtracted = np.where(bad, 0.0, clean - background.background)
    size = int(2.5 * fwhm) | 1
    convolved = convolve(subtracted, make_2dgaussian_kernel(fwhm=fwhm, size=max(5, size)))
    empty = np.empty(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        segm = detect_sources(
            convolved,
            settings.polarimetry.detect_threshold_sigma * background.background_rms,
            npixels=ps.detect_minarea,
            mask=bad,
        )
        if segm is None:
            return Detections(empty, empty, empty, fwhm)
        segm = deblend_sources(
            convolved,
            segm,
            npixels=ps.detect_minarea,
            nlevels=ps.deblend_nthresh,
            contrast=ps.deblend_mincont,
            progress_bar=False,
        )
    catalog = SourceCatalog(subtracted, segm)
    x = np.asarray(catalog.xcentroid, float)
    y = np.asarray(catalog.ycentroid, float)
    flux = np.asarray(catalog.segment_flux, float)
    good = np.flatnonzero(np.isfinite(x) & np.isfinite(y) & np.isfinite(flux) & (flux > 0))
    order = good[np.argsort(flux[good])[::-1]]
    return Detections(x[order], y[order], flux[order], fwhm)


def _offset(prepared: Prepared, settings: Settings, *, sparse: bool) -> BeamOffset | None:
    pol = settings.polarimetry
    found = prepared.detections[prepared.reference]
    extra = {"min_pairs": pol.min_pairs_sparse, "max_fap": None} if sparse else {}
    return measure_beam_offset(
        found.x,
        found.y,
        found.flux,
        min_sep_px=pol.beam_min_sep_px / prepared.binning,
        max_sep_px=pol.beam_max_sep_px / prepared.binning,
        flux_ratio=pol.beam_flux_ratio,
        **extra,
    )


def prepare_sequence(
    sequence: Sequence, path: Path, *, settings: Settings, clobber: bool
) -> Prepared:
    """Detect the sources of every frame and measure the offset on the reference."""
    start = time.monotonic()
    prepared = Prepared(sequence=sequence, path=path)
    if path.exists() and not clobber:
        prepared.exists = True
        prepared.reason = "product exists (use --clobber)"
        return prepared
    try:
        prepared.inputs = [_input_info(frame) for frame in sequence.frames]
        units = sorted({info.unit for info in prepared.inputs if info.unit})
        if len(units) > 1:
            prepared.flags |= SequenceFail.PHOTOMETRY_FAILED
            prepared.reason = f"mixed flux units in the sequence ({', '.join(units)})"
            prepared.duration_s = time.monotonic() - start
            return prepared
        for frame in sequence.frames:
            sci, _err, dq, header = _load(frame.path)
            if not prepared.detections:
                prepared.shape = sci.shape
                prepared.pointing = (header.get("RA"), header.get("DEC"))
            elif sci.shape != prepared.shape:
                msg = f"{frame.raw_name}: frame shape {sci.shape} differs from {prepared.shape}"
                raise ValueError(msg)
            prepared.detections.append(detect(sci, dq, settings))
        depth = [float(d.flux[:10].sum()) for d in prepared.detections]
        prepared.reference = int(np.argmax(depth))
        if not depth[prepared.reference] > 0:
            prepared.flags |= SequenceFail.NO_SOURCES
            prepared.reason = "no source detected on any frame"
        else:
            prepared.offset = _offset(prepared, settings, sparse=False)
    except Exception as exc:  # one sequence must never abort the run
        logger.error("%s: preparation failed: %s", path.name, exc)
        prepared.flags |= SequenceFail.PHOTOMETRY_FAILED
        prepared.reason = f"{type(exc).__name__}: {exc}"
    prepared.duration_s = time.monotonic() - start
    return prepared


def _group(prepared: Prepared) -> tuple[Any, ...]:
    """What two sequences must share for their beam offsets to be comparable."""
    first = prepared.sequence.frames[0]
    return (prepared.sequence.instrument, first.night, first.channel, first.config_key)


def reference_offsets(prepared: list[Prepared]) -> list[ReferenceOffset]:
    """The robust offsets of a run."""
    return [
        ReferenceOffset(p.offset, _group(p), p.sequence.frames[0].filter, p.path.name)
        for p in prepared
        if p.offset is not None
    ]


def _resolve_offset(
    prepared: Prepared, references: list[ReferenceOffset], settings: Settings
) -> tuple[BeamOffset | None, str, str]:
    """``(offset, method, reference product)`` for one sequence.

    ``field``: measured robustly on this sequence.  Otherwise the sparse-field
    measurement is compared with the best (most pairs) robust offset of the same
    night and camera configuration, preferably in the same filter:
    ``sparse_checked`` when they agree, ``borrowed`` when they disagree but the
    other sequence's offset (same filter) pairs this field, ``sparse_unchecked``
    when there is nothing to compare with.  The offset depends slightly on the
    filter, so across filters the tolerance is 4 times ``beam_tol_px``.
    """
    if prepared.offset is not None:
        return prepared.offset, "field", ""
    pol = settings.polarimetry
    sparse = _offset(prepared, settings, sparse=True)
    same_group = [r for r in references if r.group == _group(prepared)]
    same_filter = [r for r in same_group if r.filter == prepared.sequence.frames[0].filter]
    candidates = same_filter or same_group
    if not candidates:
        return sparse, "sparse_unchecked" if sparse else "none", ""
    best = max(candidates, key=lambda r: r.offset.n_pairs)
    tolerance = pol.beam_tol_px * (1 if same_filter else 4)
    if sparse is not None:
        difference = math.hypot(sparse.dx - best.offset.dx, sparse.dy - best.offset.dy)
        if difference <= tolerance:
            return sparse, "sparse_checked", best.name
    if same_filter:
        found = prepared.detections[prepared.reference]
        if pair_beams(
            found.x,
            found.y,
            found.flux,
            best.offset,
            tol_px=pol.beam_tol_px,
            flux_ratio=pol.beam_flux_ratio,
        ):
            return best.offset, "borrowed", best.name
    return None, "none", best.name


def _frame_shifts(prepared: Prepared, settings: Settings) -> list[tuple[float, float] | None]:
    reference = prepared.detections[prepared.reference]
    shifts: list[tuple[float, float] | None] = []
    for index, found in enumerate(prepared.detections):
        if index == prepared.reference:
            shifts.append((0.0, 0.0))
            continue
        shift = frame_shift(reference.xy, found.xy, tol_px=settings.polarimetry.beam_tol_px)
        needed = min(2, len(reference.x), len(found.x))
        if shift is None or shift.n_match < needed:
            shifts.append(None)
        else:
            shifts.append((shift.dx, shift.dy))
    return shifts


def _measure_frames(
    prepared: Prepared,
    pairs: list[tuple[int, int]],
    shifts: list[tuple[float, float] | None],
    used: list[int],
    radii: np.ndarray,
    annulus: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Beam fluxes, errors and flags with shape ``(n_frames_used, n_pairs, n_radii)``.

    ``sky_lower`` / ``sky_upper`` (per pixel) have shape ``(n_frames_used, n_pairs)``.
    """
    reference = prepared.detections[prepared.reference]
    lower = reference.xy[[i for i, _ in pairs]]
    upper = reference.xy[[j for _, j in pairs]]
    names = (
        "flux_lower", "err_lower", "flux_upper", "err_upper", "flags_lower", "flags_upper",
        "sky_lower", "sky_upper",
    )
    stacks: dict[str, list[np.ndarray]] = {name: [] for name in names}
    box = max(7, int(1.5 * reference.fwhm_px) | 1)
    for index in used:
        sci, err, dq, _header = _load(prepared.sequence.frames[index].path)
        shift = np.array(shifts[index])
        measured = measure_beams(
            sci,
            err,
            dq,
            lower + shift,
            upper + shift,
            radii,
            annulus=annulus,
            recentre_box=box,
            other_xy=reference.xy + shift,
        )
        for name in names:
            stacks[name].append(getattr(measured, name))
    return {name: np.stack(values) for name, values in stacks.items()}


def _fit_sources(
    prepared: Prepared,
    pairs: list[tuple[int, int]],
    used: list[int],
    data: dict[str, np.ndarray],
    radii: np.ndarray,
    settings: Settings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """POLSRC, POLAPER and POLPOS rows, and whether the position set is ill-conditioned."""
    pol = settings.polarimetry
    sequence = prepared.sequence
    fitter = fit_quarter_wave if sequence.retarder == "quarter" else fit_half_wave
    psi = np.array([sequence.frames[i].psi_deg for i in used])
    e_beam, o_beam = ("upper", "lower") if pol.e_beam == "upper" else ("lower", "upper")
    reference = prepared.detections[prepared.reference]
    sources: list[dict[str, Any]] = []
    apertures: list[dict[str, Any]] = []
    positions: list[dict[str, Any]] = []
    ill = False
    for number, (i_low, i_up) in enumerate(pairs, start=1):
        rows: list[dict[str, Any]] = []
        statistical: list[float] = []  # p_err without the instrumental uncertainties
        for j, radius in enumerate(radii):
            f_e = data[f"flux_{e_beam}"][:, number - 1, j]
            f_o = data[f"flux_{o_beam}"][:, number - 1, j]
            s_e = data[f"err_{e_beam}"][:, number - 1, j]
            s_o = data[f"err_{o_beam}"][:, number - 1, j]
            fit = fitter(psi, f_e, f_o, s_e, s_o)
            # P and its error follow the corrected vector, not the measured one.
            q, u = fit.q - pol.q_inst, fit.u - pol.u_inst
            statistical.append(linear_sigma_p(q, u, fit.sigma_q, fit.sigma_u))
            sigma_p = linear_sigma_p(
                q,
                u,
                math.hypot(fit.sigma_q, pol.q_inst_err or 0.0),
                math.hypot(fit.sigma_u, pol.u_inst_err or 0.0),
            )
            value = polarization(
                fit.q,
                fit.u,
                sigma_p,
                theta0_deg=pol.theta0_deg,
                sign=pol.theta_sign,
                q_inst=pol.q_inst,
                u_inst=pol.u_inst,
            )
            flags = int(
                np.bitwise_or.reduce(data["flags_lower"][:, number - 1, j])
                | np.bitwise_or.reduce(data["flags_upper"][:, number - 1, j])
                | int(fit.flags)
            )
            ill = ill or (fit.ill_conditioned and np.isfinite(fit.q))
            finite = np.isfinite(f_e) & np.isfinite(f_o) & np.isfinite(s_e) & np.isfinite(s_o)
            positions.extend(
                {
                    "id": number,
                    "aper_px": float(radius),
                    "frame": frame,
                    "position": sequence.frames[frame].position,
                    "psi": sequence.frames[frame].psi_deg,
                    "flux_e": float(f_e[i]),
                    "err_e": float(s_e[i]),
                    "flux_o": float(f_o[i]),
                    "err_o": float(s_o[i]),
                    "z": float(fit.z[i]),
                    "in_k": bool(fit.in_k[i]),
                    "flags": int(
                        data["flags_lower"][i, number - 1, j]
                        | data["flags_upper"][i, number - 1, j]
                    ),
                    "sky_e": float(data[f"sky_{e_beam}"][i, number - 1]),
                    "sky_o": float(data[f"sky_{o_beam}"][i, number - 1]),
                }
                for i, frame in enumerate(used)
            )
            noise = float(np.sqrt(np.sum(s_e[finite] ** 2 + s_o[finite] ** 2)))
            rows.append(
                {
                    "id": number,
                    "aper_px": float(radius),
                    "q": q,
                    "u": u,
                    "v": fit.v,
                    "sigma_q": fit.sigma_q,
                    "sigma_u": fit.sigma_u,
                    "sigma_v": fit.sigma_v,
                    "p": float(value.p),
                    "p_err": float(value.sigma_p),
                    "p_debiased": float(value.p_debiased),
                    "theta": float(value.theta_deg),
                    "theta_err": float(value.sigma_theta),
                    "k": fit.k,
                    "n_pos": fit.n_pos,
                    "sigma_fit": fit.sigma_fit,
                    "sigma_photon": fit.sigma_photon,
                    "sigma_z_photon": fit.sigma_z_photon,
                    "flux_e": float(np.mean(f_e[finite])) if finite.any() else np.nan,
                    "flux_o": float(np.mean(f_o[finite])) if finite.any() else np.nan,
                    "snr": float((f_e + f_o)[finite].sum() / noise) if noise > 0 else np.nan,
                    "flags": flags,
                }
            )
        apertures.extend(rows)
        # A fit with few degrees of freedom can have a fortuitously small residual
        # scatter, so the photon noise is a floor when apertures are compared.
        criterion = np.array(
            [max(s, r["sigma_photon"]) for s, r in zip(statistical, rows, strict=True)]
        )
        clean = np.array([not r["flags"] & _AVOID for r in rows])
        index = best_aperture(np.where(clean, criterion, np.inf))
        if index < 0:
            index = best_aperture(criterion)
        row = dict(rows[max(index, 0)])
        low = (float(reference.x[i_low]), float(reference.y[i_low]))
        up = (float(reference.x[i_up]), float(reference.y[i_up]))
        ny, nx = prepared.shape
        row.update(
            x_lower=low[0],
            y_lower=low[1],
            x_upper=up[0],
            y_upper=up[1],
            r_centre=math.hypot((low[0] + up[0] - nx + 1) / 2, (low[1] + up[1] - ny + 1) / 2),
            target=False,
        )
        sources.append(row)

    # The target: bright and near the image centre (there is no WCS to use RA/Dec).
    scale = pol.target_radius_px / prepared.binning
    score = [
        float(reference.flux[i] + reference.flux[j]) * math.exp(-((row["r_centre"] / scale) ** 2))
        for (i, j), row in zip(pairs, sources, strict=True)
    ]
    sources[int(np.argmax(score))]["target"] = True
    return sources, apertures, positions, bool(ill)


def _status_row(prepared: Prepared) -> dict[str, Any]:
    first = prepared.sequence.frames[0]
    row: dict[str, Any] = dict.fromkeys(STATUS_FIELDNAMES, "")
    row.update(
        product=str(prepared.path),
        night=first.night,
        object=first.object,
        filter=first.filter,
        n_frames=len(prepared.sequence.frames),
        positions=",".join(str(p) for p in prepared.sequence.positions),
        reason=prepared.reason,
        instrume=prepared.sequence.instrument,
        channel="" if first.channel is None else first.channel,
        retarder=prepared.sequence.retarder or "",
    )
    return row


def measure_sequence(
    prepared: Prepared,
    *,
    references: list[ReferenceOffset],
    settings: Settings,
    clobber: bool,
) -> dict[str, Any]:
    """Measure and fit one prepared sequence, write its product, return its status row."""
    start = time.monotonic()
    row = _status_row(prepared)
    if prepared.exists:
        # The hash of the run that wrote the product, not of this one.
        try:
            row["polcfg"] = fits.getheader(prepared.path, 0).get("POLCFG", "")
        except (OSError, ValueError) as exc:
            logger.warning("%s: cannot read POLCFG: %s", prepared.path.name, exc)
        row.update(status="exists", duration_s=0.0)
        return row
    row["polcfg"] = settings.polarimetry_config_hash()

    pol = settings.polarimetry
    sequence = prepared.sequence
    flags = sequence.flags | prepared.flags
    reason = prepared.reason
    offset: BeamOffset | None = None
    method = offset_reference = ""
    pairs: list[tuple[int, int]] = []
    shifts: list[tuple[float, float] | None] = [None] * len(sequence.frames)
    sources: list[dict[str, Any]] = []
    apertures: list[dict[str, Any]] = []
    positions: list[dict[str, Any]] = []
    stage_bit = SequenceFail.PHOTOMETRY_FAILED
    try:
        if not flags:
            if sequence.retarder not in ("half", "quarter"):
                flags |= SequenceFail.UNKNOWN_RETARDER
                reason = "retarder unknown"
            else:
                offset, method, offset_reference = _resolve_offset(prepared, references, settings)
                if offset is None:
                    flags |= SequenceFail.NO_OFFSET | SequenceFail.TOO_FEW_PAIRS
                    reason = "no beam offset found"
        if not flags:
            found = prepared.detections[prepared.reference]
            pairs = pair_beams(
                found.x,
                found.y,
                found.flux,
                offset,
                tol_px=pol.beam_tol_px,
                flux_ratio=pol.beam_flux_ratio,
            )
            if len(pairs) < pol.min_pairs_sparse:
                flags |= SequenceFail.TOO_FEW_PAIRS
                reason = f"{len(pairs)} beam pair(s)"
        if not flags:
            shifts = _frame_shifts(prepared, settings)
            used = [i for i, shift in enumerate(shifts) if shift is not None]
            lost = len(sequence.frames) - len(used)
            if lost:
                reason = f"{lost} frame(s) without a shift left out"
            if len({sequence.frames[i].position for i in used}) < pol.min_positions:
                flags |= SequenceFail.TOO_FEW_POSITIONS
            else:
                radii = np.array(pol.aperture_radii_px, float) / prepared.binning
                annulus = (
                    pol.sky_annulus_px[0] / prepared.binning,
                    pol.sky_annulus_px[1] / prepared.binning,
                )
                data = _measure_frames(prepared, pairs, shifts, used, radii, annulus)
                stage_bit = SequenceFail.FIT_FAILED
                sources, apertures, positions, ill = _fit_sources(
                    prepared, pairs, used, data, radii, settings
                )
                if not any(np.isfinite(s["p"]) for s in sources):
                    flags |= SequenceFail.FIT_FAILED
                    reason = "no finite Stokes fit"
                if ill:
                    flags |= SequenceFail.ILL_CONDITIONED
    except Exception as exc:  # one sequence must never abort the run
        logger.error("%s: measurement failed: %s", prepared.path.name, exc)
        flags |= stage_bit
        reason = f"{type(exc).__name__}: {exc}"

    status = "failed" if flags & ~SequenceFail.ILL_CONDITIONED else "ok"
    target = next((s for s in sources if s["target"]), None)
    if target is not None and target["flags"] & SourceFlag.SATURATED:
        # The sequence stays "ok" (the field stars are good); the target is not.
        reason = "; ".join(part for part in (reason, "target pair saturated") if part)
    row.update(
        n_pairs=len(pairs),
        beam_dx=round(offset.dx, 3) if offset else "",
        beam_dy=round(offset.dy, 3) if offset else "",
        offset_method=f"{method}({offset_reference})" if offset_reference else method,
        status=status,
        failflag=int(flags),
        reason=reason,
    )
    if target is not None:
        row.update(
            target_id=target["id"],
            target_p=target["p"],
            target_p_err=target["p_err"],
            target_theta=target["theta"],
        )
    try:
        written = _write(
            prepared,
            settings=settings,
            flags=flags,
            status=status,
            offset=offset,
            method=method,
            offset_reference=offset_reference,
            shifts=shifts,
            sources=sources,
            apertures=apertures,
            positions=positions,
            target_id=target["id"] if target else None,
            clobber=clobber,
        )
    except Exception as exc:
        logger.error("%s: could not write the product: %s", prepared.path, exc)
        row.update(status="failed", reason=f"write failed: {exc}")
        row["failflag"] = int(flags) | int(FailFlag.WRITE_FAILED)
    else:
        row["uuid"] = written
        if not written:
            row["reason"] = "; ".join(p for p in (reason, "existing good product kept") if p)
    row["duration_s"] = round(prepared.duration_s + time.monotonic() - start, 2)
    return row


def _is_good(path: Path) -> bool:
    try:
        return fits.getheader(path, 0).get("STATUS") == "OK"
    except (OSError, ValueError):
        return False


def _write(
    prepared: Prepared,
    *,
    settings: Settings,
    flags: SequenceFail,
    status: str,
    offset: BeamOffset | None,
    method: str,
    offset_reference: str,
    shifts: list[tuple[float, float] | None],
    sources: list[dict[str, Any]],
    apertures: list[dict[str, Any]],
    positions: list[dict[str, Any]],
    target_id: int | None,
    clobber: bool,
) -> str:
    """Write the product and return its ``PRODUUID``.

    Returns ``""`` without writing when a failed attempt would replace a good product.
    """
    if status == "failed" and clobber and _is_good(prepared.path):
        logger.warning("%s: failed; the existing good product is kept", prepared.path.name)
        return ""
    pol = settings.polarimetry
    sequence = prepared.sequence
    first = sequence.frames[0]
    k = [s["k"] for s in sources if np.isfinite(s["k"])]
    inputs = prepared.inputs or [InputInfo(rawfile=f.raw_name) for f in sequence.frames]
    context = next((i for i in inputs if i.unit), inputs[0])
    uid = new_uuid()
    meta = {
        **{key: value for key, value, _comment in provenance_cards(settings, "polarimetry")},
        "PRODUUID": uid,
        "PROCSTAT": status,
        "INSTPROF": context.instprof,
        "INSTPVER": context.instpver,
        "TELESCOP": context.telescop,
        "FLUXUNIT": prepared.flux_unit,
        "INSTRUME": sequence.instrument,
        "NIGHT": first.night,
        "OBJECT": first.object,
        "FILTER": first.filter,
        "CHANNEL": first.channel,
        "RETARDER": sequence.retarder,
        "NPOS": len(set(sequence.positions)),
        "POSITIONS": sequence.positions,
        "BEAMDX": offset.dx if offset else None,
        "BEAMDY": offset.dy if offset else None,
        "BEAMSCAT": offset.scatter_px if offset else None,
        "NPAIRS": len(sources),
        "THETA0": pol.theta0_deg,
        "TH0ERR": pol.theta0_err_deg,
        "TH0REF": pol.theta0_ref
        or ("config" if pol.theta0_deg or pol.theta0_err_deg else "default"),
        "POLSIGN": pol.theta_sign,
        "QINST": pol.q_inst,
        "UINST": pol.u_inst,
        "QINSTERR": pol.q_inst_err,
        "UINSTERR": pol.u_inst_err,
        "QUREF": pol.qu_ref
        or (
            "config"
            if any((pol.q_inst, pol.u_inst, pol.q_inst_err, pol.u_inst_err))
            else "default"
        ),
        "KMIN": min(k) if k else None,
        "KMAX": max(k) if k else None,
        "POLCFG": settings.polarimetry_config_hash(),
        "STATUS": status.upper(),
        "FAILFLAG": int(flags),
        "EBEAM": pol.e_beam,
        "OFFMETH": method or None,
        "OFFREF": offset_reference or None,
        "TARGETID": target_id,
        "EXPTIME": first.exptime,
        "BINNING": prepared.binning,
        "NFRAMES": len(sequence.frames),
        "REFFRAME": sequence.frames[prepared.reference].raw_name,
        "RA": prepared.pointing[0],
        "DEC": prepared.pointing[1],
    }
    frames = [
        {
            "position": frame.position,
            "psi": frame.psi_deg,
            "dx": shift[0] if shift else None,
            "dy": shift[1] if shift else None,
            "raw_name": frame.raw_name,
            "product_path": str(frame.path),
            "rawfile": info.rawfile,
            "product_uuid": info.product_uuid,
            "exptime": info.exptime,
            "used": bool(sources) and shift is not None,
        }
        for frame, shift, info in zip(sequence.frames, shifts, inputs, strict=True)
    ]

    def write(path: Path, *, overwrite: bool) -> None:
        write_sequence_product(
            path,
            meta=meta,
            sources=sources or None,
            apertures=apertures or None,
            frames=frames,
            positions=positions or None,
            overwrite=overwrite,
        )

    prepared.path.parent.mkdir(parents=True, exist_ok=True)
    if clobber and prepared.path.is_file():
        old = read_uuid(prepared.path) or new_uuid()
        meta["PRODSUPR"] = old
        write_versioned(
            prepared.path,
            lambda staged: write(staged, overwrite=True),
            root=prepared.path.parent.parent,
            uid=old,
        )
    else:
        write(prepared.path, overwrite=clobber)
    return uid
