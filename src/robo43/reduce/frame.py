"""Reduce one science frame to a MEF product, recording which corrections were applied.

This module implements the reduction pipeline for a single frame. The
original order specified in the interface contract (section 4.4) was
overscan -> trim -> bias -> dark (scaled) -> flat -> bad-pixel mask ->
cosmic-ray rejection -> gain to electrons -> variance and DQ planes; gain to
electrons has since moved to immediately after dark subtraction, before
flat fielding, because per-amplifier-tile gain (robo43.calib.gain) must be
applied before a per-tile-built master flat divides it out -- applying a
single global gain after an ADU-domain flat division would reintroduce
amplifier seams whenever tiles' gains differ. The order used here is:
overscan -> trim -> bias -> dark (scaled) -> gain to electrons (per
amplifier tile) -> flat -> bad-pixel mask -> cosmic-ray rejection ->
variance and DQ planes. Saturation and non-linearity are evaluated on the
RAW ADC read returned by ``read_image``, before overscan subtraction, trim,
bias, or dark -- see ``raw_saturated``/``raw_nonlinear`` below -- because
both ``profile.saturation_adu`` and ``profile.nonlinearity_adu`` are raw-ADC
quantities: once the bias pedestal is removed, no pixel can reach
``profile.saturation_adu``. Both masks are trimmed by
``robo43.calib.overscan.trim_to_science`` to the exact geometry Step 1
applies to the science data, then folded into the DQ plane unconditionally,
in every branch of Step 6, whether or not a master bad-pixel mask is
present.

Each step is optional and independently recorded. Missing calibrations are handled
gracefully per the graceful-degradation table in the interface contract (§1B.5):
always produce a reduced image and catalogue, and record precisely which
corrections were applied and which were not.

Module deviation from contract: overscan geometry is now passed as a runtime
parameter (``overscan`` keyword argument to ``reduce_frame``) rather than read
from the profile, because overscan detection is now a separate calibration step.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from robo43.calib.masks import minimal_mask, nonlinearity_mask, saturation_mask
from robo43.calib.overscan import apply_overscan, trim_to_science
from robo43.calib.seal import sealed_form
from robo43.products.dq import DQ, DQ_DTYPE
from robo43.products.failflag import FailFlag, status_from_flags
from robo43.products.mef import ReducedProduct, calibration_cards
from robo43.products.nominal_wcs import override_nominal_wcs
from robo43.products.versioning import new_uuid
from robo43.products.weight import build_weight
from robo43.provenance import pipeline_mode
from robo43.reduce.cosmics import apply_to_dq, detect_cosmics

if TYPE_CHECKING:
    from robo43.calib.overscan import OverscanGeometry
    from robo43.calib.set import CalibrationSet
    from robo43.config import Settings
    from robo43.instruments.profile import InstrumentProfile
    from robo43.io.meta import FrameMeta

logger = logging.getLogger(__name__)

__all__ = ["ReductionStatus", "reduce_frame"]


@dataclass(slots=True)
class ReductionStatus:
    """Record of which corrections were applied to a frame."""

    path: Path
    raw_name: str
    proc_code: int
    proc_status: str
    steps_applied: tuple[str, ...]
    steps_skipped: tuple[str, ...]
    error: str | None = None
    product_path: Path | None = None
    wcs_solved: bool = False
    astrom_rms_arcsec: float | None = None
    fwhm_arcsec: float | None = None
    zeropoint: float | None = None
    is_photometric: bool | None = None
    duration_s: float | None = None
    failflag: int = 0
    produuid: str | None = None
    supersedes: str | None = None
    #: The header ``FILENAME`` when it has one; ``raw_name`` is the name on disk.
    rawfile: str = ""

    def as_row(self) -> dict[str, Any]:
        """Return a flat dict of plain Python scalars and strings, suitable as one CSV row.

        Joins tuples with ';' and renders Paths as strings. Every value is a
        str, int, float, or None (never a Path, tuple, or ndarray).
        """
        return {
            "path": str(self.path),
            "raw_name": self.raw_name,
            "proc_code": self.proc_code,
            "proc_status": self.proc_status,
            "steps_applied": ";".join(self.steps_applied),
            "steps_skipped": ";".join(self.steps_skipped),
            "error": self.error,
            "product_path": str(self.product_path) if self.product_path is not None else None,
            "wcs_solved": self.wcs_solved,
            "astrom_rms_arcsec": self.astrom_rms_arcsec,
            "fwhm_arcsec": self.fwhm_arcsec,
            "zeropoint": self.zeropoint,
            "is_photometric": self.is_photometric,
            "duration_s": self.duration_s,
            "failflag": int(self.failflag),
            "status": status_from_flags(self.failflag),
            "rawfile": self.rawfile or self.raw_name,
            "rawpath": os.path.abspath(self.path),  # noqa: PTH100
            "produuid": self.produuid,
            "supersedes": self.supersedes,
        }


def reduce_frame(
    meta: FrameMeta,
    calib: CalibrationSet,
    *,
    settings: Settings,
    profile: InstrumentProfile,
    overscan: OverscanGeometry | None = None,
) -> tuple[ReducedProduct, ReductionStatus]:
    """Reduce one science frame to a MEF product with a status record.

    Implements the reduction pipeline in exact order, with each step optional
    and independently recorded. Missing calibrations are handled gracefully:
    the frame is always reduced and returned, with its status recording which
    corrections were applied and which were skipped.

    The function does NOT write the product to disk; the caller decides the path.

    Args:
        meta: Frame metadata, including path to the raw image.
        calib: Pre-loaded calibration set (bias, flats, darks, masks).
        settings: Pipeline settings (calib, runtime, etc.).
        profile: Instrument profile (gain, saturation, etc.).
        overscan: Detected overscan geometry, or None to skip overscan/trim.

    Returns:
        (product, status): a ReducedProduct and its ReductionStatus record.
        proc_code is 0 (fully reduced) if every available calibration was applied,
        3 if one or more calibrations were missing/skipped, or 4 if an error
        prevented reduction (though errors do not raise; they are caught and
        recorded in the status).
    """
    start_time = time.monotonic()
    steps_applied: list[str] = []
    steps_skipped: list[str] = []
    header_cards: list[tuple[str, Any, str]] = []

    # Start with the raw frame
    from robo43.io.fits_io import raw_file_name, read_image_peak

    try:
        data, raw_header, peak = read_image_peak(meta.path, profile)
    except Exception as e:
        logger.error("failed to read raw frame %s: %s", meta.path, e)
        # The caller's exception handler records the frame; tell it which bit applies.
        e.robo43_failflag = int(FailFlag.PIXELS_UNREADABLE)
        raise

    # Saturation/non-linearity are evaluated here, on the RAW ADC read,
    # straight out of read_image -- before overscan subtraction, trim,
    # bias, or dark -- because both profile.saturation_adu and
    # profile.nonlinearity_adu are raw-ADC quantities: once the bias
    # pedestal is removed, no pixel can reach profile.saturation_adu, so
    # evaluating this any later means SATURATED/NONLINEAR could never fire
    # (see the module docstring). Trimmed further down, once Step 1
    # determines whether overscan/trim actually changed the data's shape,
    # so both masks stay pixel-aligned with the (possibly trimmed/stitched)
    # science data. ``None`` when the profile has no threshold configured.
    # For a collapsed kinetics cube the test is on the maximum over the planes:
    # a pixel saturated in any plane is flagged even though its mean is lower.
    level = data if peak is None else peak
    raw_saturated = (
        saturation_mask(level, profile.saturation_adu)
        if profile.saturation_adu is not None
        else None
    )
    raw_nonlinear = (
        nonlinearity_mask(level, profile.nonlinearity_adu)
        if profile.nonlinearity_adu is not None
        else None
    )
    # Number of exposures averaged into this frame (1 for an ordinary image):
    # both the read-noise and the photon variance of the mean scale as 1/N.
    n_planes = max(1, int(raw_header.get("NCOLLAPS", 1) or 1))

    # Gain: looked up once, from the night's runtime PTC measurement (see
    # robo43.calib.gain) for this frame's own (readout_mode, gain_setting,
    # binning) -- never from the frame's header or the instrument profile,
    # since the QHY600M's GAIN keyword is a vendor setting index, not an
    # e-/ADU conversion factor. Reused for every gain-derived quantity below
    # -- cosmic-ray detection, the ADU/e- gain-to-electrons step, and the
    # read-noise-in-ADU variance term -- so the same value is applied
    # exactly once and consistently throughout. ``None`` means this frame's
    # group was never measured (e.g. no flats/biases at that setting); the
    # frame is then reduced in ADU rather than guessed at.
    gain_measurement = calib.gain_for(meta.readout_mode, meta.gain_setting, meta.binning)
    # Per-amplifier-tile measurements for this same group, in tile-index
    # order, or None when this group has no per-tile records (never
    # measured, or measured before per-tile storage existed) -- Step 4
    # below then falls back to a single whole-frame multiply by
    # `gain_measurement`'s frame-level summary, numerically identical to
    # today's single-amplifier behaviour.
    tile_measurements = calib.tiles_for(meta.readout_mode, meta.gain_setting, meta.binning)
    gain = gain_measurement.gain_e_per_adu if gain_measurement is not None else None
    read_noise_e = (
        gain_measurement.read_noise_e if gain_measurement is not None else profile.read_noise_e
    )
    if gain_measurement is not None:
        header_cards.extend(gain_measurement.header_cards())
        from robo43.calib.gain import per_tile_header_cards

        header_cards.extend(per_tile_header_cards(tile_measurements))
    else:
        from robo43.calib.gain import no_measurement_cards

        header_cards.extend(no_measurement_cards(meta.gain_setting, meta.readout_mode))
    header_cards.append(("MEDRAW", float(np.nanmedian(data)), "median of the raw frame (ADU)"))

    # --- Step 1: Overscan and Trim ---
    oscan_cards: list[tuple[str, Any, str]] = []
    pre_overscan_shape = data.shape
    if overscan is not None:
        try:
            data, oscan_cards = apply_overscan(data, overscan, settings=settings)
            steps_applied.append("overscan")
            steps_applied.append("trim")
            if data.shape != pre_overscan_shape:
                # apply_overscan actually trimmed (and, for a multi-block
                # geometry, stitched) the science data -- as opposed to one
                # of its own no-op fallbacks (overscan_correct=False, or a
                # non-finite overscan level) -- so the raw-domain
                # saturation/non-linearity masks must be trimmed by the
                # exact same block geometry to stay pixel-aligned with it.
                if raw_saturated is not None:
                    raw_saturated = trim_to_science(raw_saturated, overscan)
                if raw_nonlinear is not None:
                    raw_nonlinear = trim_to_science(raw_nonlinear, overscan)
        except Exception as e:
            logger.error("overscan correction failed: %s", e)
            steps_skipped.append("overscan")
            steps_skipped.append("trim")
    else:
        steps_skipped.append("overscan")
        steps_skipped.append("trim")
        oscan_cards.append(("OSCANCOR", False, "Overscan correction applied"))
        oscan_cards.append(("TRIMMED", False, "Frame trimmed to science region"))

    header_cards.extend(oscan_cards)
    if overscan is not None:
        header_cards.extend(overscan.tile_header_cards())
    header_cards.append(
        ("MEDOSC", float(np.nanmedian(data)), "median after overscan/trim (ADU)")
    )

    # Initialize DQ plane (all pixels good initially) after overscan/trim
    # so its shape matches the (possibly trimmed) science data
    dq = np.zeros(data.shape, dtype=DQ_DTYPE)
    assert dq.dtype == DQ_DTYPE, f"DQ dtype is {dq.dtype}, expected {DQ_DTYPE}"

    # Saturation/non-linearity, computed on the raw ADC frame above and
    # trimmed to match this shape, are folded in here -- unconditionally,
    # in every branch of Step 6 below, whether or not a master bad-pixel
    # mask is present. (Previously this only ran inside Step 6's
    # minimal-mask fallback, so a frame with a master mask never got
    # SATURATED/NONLINEAR at all, and it ran on an already bias/dark
    # subtracted snapshot, so no pixel could ever reach
    # profile.saturation_adu -- see the module docstring.)
    if raw_saturated is not None:
        dq[raw_saturated] |= int(DQ.SATURATED)
    if raw_nonlinear is not None:
        dq[raw_nonlinear] |= int(DQ.NONLINEAR)

    # --- Step 2: Bias Subtraction ---
    if calib.bias is not None:
        try:
            if data.shape != calib.bias.shape:
                logger.error(
                    "bias shape %s does not match frame shape %s; skipping bias",
                    calib.bias.shape, data.shape
                )
                steps_skipped.append("bias")
                header_cards.append(("BIASFIL", "NONE", "no master bias applied"))
            else:
                data = data - calib.bias
                steps_applied.append("bias")
                header_cards.append(
                    ("BIASFIL", sealed_form(calib.bias_path).name, "master bias used")
                )
                if calib.bias_fallback:
                    header_cards.append(
                        ("BIASNGT", ",".join(calib.bias_source_nights), "Bias borrowed from night(s)")
                    )
                if calib.bias_path is not None:
                    from robo43.provenance import sha256_file
                    header_cards.append(
                        (
                            "HISTORY",
                            f"BIASFIL sha256={sha256_file(sealed_form(calib.bias_path))}",
                            "",
                        )
                    )
        except Exception as e:
            logger.error("bias subtraction failed: %s", e)
            steps_skipped.append("bias")
            header_cards.append(("BIASFIL", "NONE", "no master bias applied"))
    else:
        steps_skipped.append("bias")
        header_cards.append(("BIASFIL", "NONE", "no master bias applied"))

    header_cards.append(
        ("MEDBIAS", float(np.nanmedian(data)), "median after bias subtraction (ADU)")
    )

    # --- Step 3: Dark Subtraction (scaled) ---
    dark_cards: list[tuple[str, Any, str]] = []
    dark_scale: float | None = None
    dark_path: Path | None = None
    try:
        dark_selection = calib.dark_for(meta.exptime, meta.ccd_temp,
                                        settings=settings, profile=profile, gain=gain)
        if dark_selection.method == "none" or dark_selection.entry is None:
            logger.warning("dark current is uncorrected: %s", dark_selection.reason)
            steps_skipped.append("dark")
            dark_cards.append(("DARKFIL", "NONE", "No usable master dark applied"))
            dark_cards.append(("DARKMETH", "none", "Dark selection method"))
        else:
            from robo43.calib.dark import scale_dark
            dark_data, dark_cards = scale_dark(
                dark_selection,
                meta.exptime,
                meta.ccd_temp,
                settings=settings,
            )
            # Guard against the zero-size sentinel array
            if dark_data.size > 0:
                data = data - dark_data
                steps_applied.append("dark")
                dark_scale = dark_selection.scale
                # The current_map selection wraps the map under a bare file name.
                dark_path = (
                    calib.dark_current_path
                    if dark_selection.method == "current_map"
                    else dark_selection.entry.path
                )
            else:
                steps_skipped.append("dark")
                dark_cards = [
                    ("DARKFIL", "NONE", "No usable master dark applied"),
                    ("DARKMETH", "none", "Dark selection method"),
                ]
    except Exception as e:
        logger.error("dark subtraction failed: %s", e)
        steps_skipped.append("dark")
        dark_cards = [
            ("DARKFIL", "NONE", "No usable master dark applied"),
            ("DARKMETH", "none", "Dark selection method"),
        ]

    if dark_path is not None:
        dark_cards = [
            (key, sealed_form(dark_path).name if key == "DARKFIL" else value, comment)
            for key, value, comment in dark_cards
        ]
    header_cards.extend(dark_cards)
    header_cards.append(
        ("MEDDARK", float(np.nanmedian(data)), "median after dark subtraction (ADU)")
    )

    # --- Step 4: Gain to Electrons (per amplifier tile) ---
    # Applied here -- immediately after bias/dark subtraction and BEFORE
    # flat fielding -- because the master flat is itself built in electrons
    # using each tile's own gain (robo43.calib.flat.build_master_flats).
    # Converting later, after an ADU-domain flat division, would reintroduce
    # amplifier seams wherever per-tile gains differ. `tile_measurements`
    # is None either when this group has no measurement at all (`gain` is
    # then also None; nothing to apply) or when it predates per-tile
    # storage -- both fall back to a single whole-frame multiply by `gain`,
    # numerically identical to today's behaviour (and exactly what a
    # single-amplifier instrument's own one tile spanning the whole frame
    # already reduces to).
    bunit = "adu"
    tile_slices = (
        overscan.science_tile_slices
        if overscan is not None and overscan.science_tile_slices
        else [(slice(None), slice(None))]
    )
    read_noise_map = np.full(
        data.shape, read_noise_e if read_noise_e is not None else 0.0, dtype=np.float64
    )
    gain_map = np.ones(data.shape, dtype=np.float64)
    if tile_measurements is not None:
        for tile_idx, (row_sl, col_sl) in enumerate(tile_slices):
            tm = tile_measurements[tile_idx] if tile_idx < len(tile_measurements) else None
            if tm is not None:
                gain_map[row_sl, col_sl] = tm.gain_e_per_adu
                read_noise_map[row_sl, col_sl] = tm.read_noise_e
    elif gain is not None:
        gain_map[:] = gain
    if n_planes > 1:
        read_noise_map /= np.sqrt(n_planes)
        if read_noise_e is not None:
            header_cards.append(
                (
                    "RNEFF",
                    float(read_noise_e / np.sqrt(n_planes)),
                    "read noise of the collapsed frame (e-)",
                )
            )

    if settings.calib.apply_gain:
        if gain is None:
            logger.warning(
                "gain requested but no measured gain for readout=%s setting=%s "
                "binning=%s; reducing this frame in ADU.",
                meta.readout_mode, meta.gain_setting, meta.binning,
            )
            steps_skipped.append("gain")
        else:
            try:
                if tile_measurements is not None:
                    for tile_idx, (row_sl, col_sl) in enumerate(tile_slices):
                        tm = (
                            tile_measurements[tile_idx]
                            if tile_idx < len(tile_measurements)
                            else None
                        )
                        if tm is not None:
                            data[row_sl, col_sl] = data[row_sl, col_sl] * tm.gain_e_per_adu
                else:
                    data = data * gain
                bunit = "electron"
                steps_applied.append("gain")
            except Exception as e:
                logger.error("gain conversion failed: %s", e)
                steps_skipped.append("gain")
    else:
        # apply_gain=False: gain_map/read_noise_map above still carry the
        # per-tile values (used by Step 7's cosmics and Step 8's variance),
        # but `data` itself is deliberately left in ADU.
        steps_skipped.append("gain")

    header_cards.append(("BUNIT", bunit, "Unit of the SCI plane"))
    header_cards.append(
        (
            "MEDGAIN",
            float(np.nanmedian(data)),
            "median after gain step (pre-flat)",
        )
    )

    # --- Step 5: Flat Fielding ---
    flat_array, flat_path = calib.flat_for(meta.filter)
    is_photometric: bool | None = None
    if flat_array is None:
        logger.warning("no master flat for filter %s; setting NO_FLAT on all pixels", meta.filter)
        steps_skipped.append("flat")
        dq = dq.astype(np.int32) | np.int32(int(DQ.NO_FLAT))
        is_photometric = False
        header_cards.append(("FLATFIL", "NONE", "no master flat applied"))
    else:
        try:
            # Guard against division by zero and non-finite flat pixels
            safe_flat = np.array(flat_array, dtype=np.float32, copy=True)
            bad_flat = (safe_flat <= 0) | ~np.isfinite(safe_flat)

            if np.any(bad_flat):
                dq[bad_flat] |= int(DQ.NO_FLAT)
                safe_flat[bad_flat] = 1.0  # Set to 1 to avoid division by zero

            with np.errstate(divide="ignore", invalid="ignore"):
                data = data / safe_flat

            # Mark pixels where flat was zero/non-finite
            data[bad_flat] = np.nan
            del safe_flat

            steps_applied.append("flat")
            header_cards.append(("FLATFIL", sealed_form(flat_path).name, "master flat used"))
            if calib.flat_fallback.get(meta.filter, False):
                header_cards.append(
                    (
                        "FLATNGT",
                        ",".join(calib.flat_source_nights.get(meta.filter, ())),
                        "Flat borrowed from night(s)",
                    )
                )
            if flat_path is not None:
                from robo43.provenance import sha256_file
                header_cards.append(
                    ("HISTORY", f"FLATFIL sha256={sha256_file(sealed_form(flat_path))}", "")
                )
        except Exception as e:
            logger.error("flat fielding failed: %s", e)
            steps_skipped.append("flat")
            dq[:] |= int(DQ.NO_FLAT)
            is_photometric = False
            header_cards.append(("FLATFIL", "NONE", "no master flat applied"))

    header_cards.append(
        ("MEDFLAT", float(np.nanmedian(data)), "median after flat fielding")
    )

    header_cards.append(
        (
            "CALFBACK",
            bool(calib.bias_fallback or calib.flat_fallback.get(meta.filter, False)),
            "Any calibration borrowed from a previous night",
        )
    )

    # --- Step 6: Bad-Pixel Mask ---
    # SATURATED/NONLINEAR were already folded into `dq` right after it was
    # initialized, from the raw-ADC masks computed before Step 1 -- in
    # every branch below, not only the no-mask fallback (see the module
    # docstring). The minimal-mask fallback here now only ever contributes
    # NO_DATA, evaluated on the live `data` (whatever unit Step 4 left it
    # in, so a NaN introduced later -- e.g. by Step 5's flat division --
    # is still caught).
    if calib.mask is not None:
        try:
            if calib.mask.dq.shape == dq.shape:
                dq = dq | calib.mask.dq.astype(DQ_DTYPE)
                steps_applied.append("mask")
                mask_name = sealed_form(calib.mask_path).name if calib.mask_path else "mask.fits"
                header_cards.append(("MASKFIL", mask_name, "bad-pixel mask used"))
            else:
                logger.error("mask shape %s does not match frame shape %s",
                           calib.mask.dq.shape, dq.shape)
                steps_skipped.append("mask")
                # Fall back to minimal mask
                dq = dq | minimal_mask(data, saturation=None).dq
        except Exception as e:
            logger.error("mask application failed: %s", e)
            steps_skipped.append("mask")
            # Fall back to minimal mask
            try:
                dq = dq | minimal_mask(data, saturation=None).dq
            except Exception as e2:
                logger.error("minimal mask fallback failed: %s", e2)
    else:
        # Use minimal mask as fallback
        try:
            dq = dq | minimal_mask(data, saturation=None).dq
            steps_skipped.append("mask")
            header_cards.append(
                ("MASKFIL", "NONE", "no master mask; using minimal NaN mask")
            )
        except Exception as e:
            logger.error("minimal mask fallback failed: %s", e)
            steps_skipped.append("mask")

    # The profile's static defective columns, with or without mask.fits.
    static_columns = profile.calib.bad_columns
    if static_columns:
        if dq.shape == profile.calib.bad_column_shape:
            for x, first_row, last_row in static_columns:
                dq[first_row : last_row + 1, x] |= int(DQ.BAD_COLUMN)
            header_cards.append(
                ("NBADCOL", len(static_columns), "profile bad-column segments flagged")
            )
        else:
            logger.warning(
                "profile bad columns not applied: frame shape %s is not %s",
                dq.shape, profile.calib.bad_column_shape,
            )

    # --- Step 7: Cosmic-Ray Rejection ---
    # `data` is already in whatever unit Step 4 left it in (electron if gain
    # was applied there, ADU otherwise); `in_electrons` and `saturation`
    # must both match that unit or astroscrappy's internal noise/saturation
    # model is built in the wrong units (see detect_cosmics's docstring).
    cr_cards: list[tuple[str, Any, str]] = []
    if settings.calib.cosmic_ray_rejection and n_planes > 1:
        # A collapsed kinetics cube is not L.A.Cosmic-filtered: a hit is
        # already diluted N times by the mean, and on such high-S/N data the
        # algorithm flags and replaces the cores of bright stars.
        steps_skipped.append("cosmics")
        cr_cards = [
            ("CRREJ", False, "cosmic-ray rejection applied"),
        ]
    elif settings.calib.cosmic_ray_rejection:
        if gain is None:
            # No runtime PTC measurement for this frame's group (e.g. no
            # flats/biases at this readout/gain-setting/binning combination):
            # an expected, known condition -- not an astroscrappy failure --
            # so it is handled explicitly here rather than via the ValueError
            # path below, mirroring Step 4's identical gain-is-None handling.
            logger.warning(
                "cosmic-ray rejection requires a measured gain; no measured "
                "gain for readout=%s setting=%s binning=%s; skipping "
                "cosmic-ray rejection for this frame.",
                meta.readout_mode, meta.gain_setting, meta.binning,
            )
            steps_skipped.append("cosmics")
            cr_cards = [
                ("CRREJ", False, "cosmic-ray rejection applied"),
            ]
        else:
            in_electrons = bunit == "electron"
            saturation_for_cosmics = profile.saturation_adu
            if saturation_for_cosmics is not None and in_electrons:
                # detect_cosmics only auto-scales `saturation` by gain when
                # in_electrons=False (its own gain_e_per_adu path); with
                # in_electrons=True it uses gain=1.0 internally, so an ADU
                # saturation level must be pre-converted here instead.
                saturation_for_cosmics = saturation_for_cosmics * gain
            try:
                cr_result = detect_cosmics(
                    data,
                    settings=settings.calib,
                    gain_e_per_adu=gain,
                    read_noise_e=read_noise_e,
                    saturation=saturation_for_cosmics,
                    dq=dq,
                    in_electrons=in_electrons,
                )
                data = cr_result.cleaned
                dq = apply_to_dq(dq, cr_result.mask)
                steps_applied.append("cosmics")
                cr_cards = cr_result.header_cards()
            except Exception as e:
                logger.error("cosmic-ray rejection failed: %s", e)
                steps_skipped.append("cosmics")
                cr_cards = [
                    ("CRREJ", False, "cosmic-ray rejection applied"),
                ]
    else:
        steps_skipped.append("cosmics")
        cr_cards = [
            ("CRREJ", False, "cosmic-ray rejection applied"),
        ]

    header_cards.extend(cr_cards)
    header_cards.append(
        ("MEDCOSM", float(np.nanmedian(data)), f"median after cosmic-ray rejection ({bunit})")
    )

    # --- Step 8: Variance and Error Plane ---
    # Build a variance estimate from read noise and photon noise.
    # When gain was applied (Step 4), variance is in electrons^2; otherwise
    # in ADU^2. ERR plane is 1-sigma (sqrt of variance). Both terms use each
    # tile's own gain and read noise, via the per-pixel gain_map/
    # read_noise_map built in Step 4 (uniform across the whole frame --
    # filled with the single frame-level `gain`/`read_noise_e` -- whenever
    # tile_measurements was unavailable, so a single-amplifier instrument or
    # an ungained group sees exactly the old scalar formula).

    variance = np.zeros_like(data, dtype=np.float64)

    if bunit == "electron":
        read_noise_var = read_noise_map ** 2
    else:
        # In ADU: read_noise_e / gain, per tile.
        safe_gain_map = np.where(gain_map > 0, gain_map, 1.0)
        read_noise_var = (read_noise_map / safe_gain_map) ** 2

    variance += read_noise_var

    # Photon noise: sqrt(signal) in the data's native units
    # For ADU: poisson(signal_adu) has variance = signal_adu
    # For electrons: poisson(signal_e) has variance = signal_e
    with np.errstate(invalid="ignore"):
        photon_var = np.maximum(data, 0.0)  # Avoid negative variance from cosmic rays
    if n_planes > 1:
        photon_var = photon_var / n_planes  # variance of a mean of N exposures
    variance += photon_var

    # Convert variance to 1-sigma
    err = np.sqrt(np.maximum(variance, 0.0)).astype(np.float32)

    # Guard against non-finite values in error plane
    err[~np.isfinite(err)] = 0.0

    # --- Step 9: Weight Plane ---
    # Inverse-variance weight, derived from the final ERR/DQ planes (mask and
    # cosmic-ray flagging already folded into dq above). Not a calibration
    # step: its success or failure must never affect proc_code.
    try:
        weight = build_weight(err, dq)
        steps_applied.append("weight")
    except Exception as e:
        logger.error("weight plane construction failed: %s", e)
        steps_skipped.append("weight")
        weight = None

    # --- Build Product Header ---
    product_header = raw_header.copy()
    override_nominal_wcs(product_header, profile, ny=data.shape[0], nx=data.shape[1])
    product_header["EXTNAME"] = "SCI"
    product_header["BUNIT"] = bunit

    # Add calibration provenance cards
    calib_cards_list = calibration_cards(
        bias=calib.bias_path,
        dark=None,  # Already included in header_cards from scale_dark
        flat=flat_path,
        mask=None,  # Already handled
        dark_scale=dark_scale,
        crrej=settings.calib.cosmic_ray_rejection,
        overscan=overscan is not None,
        profile=profile,
        meta=meta,
        settings=settings,
    )

    # Merge the calibration cards with header cards we've built
    for key, value, comment in header_cards:
        # Skip duplicates that might be in both
        if key not in ("BUNIT", "EXTNAME"):
            product_header[key] = (value, comment)

    for key, value, comment in calib_cards_list:
        if key not in product_header:
            product_header[key] = (value, comment)

    # Identity and status (contract section 4.1).
    flags = _reduction_flags(
        steps_applied,
        steps_skipped,
        bunit=bunit,
        overscan=overscan,
        oscan_cards=oscan_cards,
        settings=settings,
    )
    masters = (
        ("BIAS", "bias", calib.bias_path),
        ("DARK", "dark", dark_path),
        ("FLAT", "flat", flat_path),
        ("MASK", "mask", calib.mask_path),
    )
    borrowed = False
    master_cards: list[tuple[str, Any, str]] = []
    for prefix, step, path in masters:
        applied = step in steps_applied
        uid, sha, from_elsewhere = calib.identity(path if applied else None)
        borrowed = borrowed or from_elsewhere
        master_cards.append((f"{prefix}UUID", uid, f"PRODUUID of the master {step}"))
        master_cards.append((f"{prefix}SHA", sha, ""))
    if (
        borrowed
        or ("bias" in steps_applied and calib.bias_fallback)
        or ("flat" in steps_applied and calib.flat_fallback.get(meta.filter, False))
    ):
        flags |= FailFlag.CALIB_BORROWED

    product_header.remove("PRODSUPR", ignore_missing=True)
    product_header.remove("PIPETAG", ignore_missing=True)  # written by the delivery only
    product_header["PIPEMODE"] = (pipeline_mode(raw_header), "pipeline module")
    rawfile = raw_file_name(meta.path)
    product_header["RAWFILE"] = (rawfile, "raw file name")
    product_header["RAWPATH"] = (os.path.abspath(meta.path), "")  # noqa: PTH100
    product_header["PRODUUID"] = (new_uuid(), "uuid4 of this product")
    product_header["PROCSTAT"] = (status_from_flags(flags), "ok / degraded / failed")
    product_header["FAILFLAG"] = (int(flags), "failure bits, see robo43 manifest")
    for key, value, comment in master_cards:
        product_header[key] = (value, comment)

    # Guard against non-finite header values
    for key in list(product_header.keys()):
        try:
            val = product_header[key]
            if isinstance(val, float) and not np.isfinite(val):
                del product_header[key]
        except (KeyError, TypeError):
            pass

    # Construct the product
    product = ReducedProduct(
        sci=data.astype(np.float32),
        err=err,
        dq=dq.astype(DQ_DTYPE),
        header=product_header,
        catalog=None,  # Filled by photometry phase
        catalog_header=None,
        bunit=bunit,
        weight=weight,
    )

    # Build status
    duration_s = time.monotonic() - start_time

    # proc_code is determined by whether any *calibrations* were skipped.
    # Pipeline steps (overscan, trim, cosmics) are not calibrations.
    # Calibrations are: bias, dark, flat, mask -- and, now that gain is a
    # runtime-measured calibration product rather than a profile constant,
    # "gain" too, but only when apply_gain was requested and skipped for
    # want of a measurement (or a conversion failure); a deliberate
    # apply_gain=False is a settings choice, not a missing calibration.
    calib_steps_skipped = [s for s in steps_skipped if s in ("bias", "dark", "flat", "mask")]
    if "gain" in steps_skipped and settings.calib.apply_gain:
        calib_steps_skipped.append("gain")
    if calib_steps_skipped:
        proc_code = 3  # Reduced but with missing calibrations
        proc_status = "reduced_degraded"
    else:
        proc_code = 0  # Fully reduced (all available calibrations applied)
        proc_status = "reduced"

    status = ReductionStatus(
        path=meta.path,
        raw_name=meta.path.name,
        rawfile=rawfile,
        proc_code=proc_code,
        proc_status=proc_status,
        steps_applied=tuple(steps_applied),
        steps_skipped=tuple(steps_skipped),
        error=None,
        product_path=None,  # Caller fills this in
        is_photometric=is_photometric,
        duration_s=duration_s,
        failflag=int(flags),
    )

    return product, status


def _reduction_flags(
    steps_applied: list[str],
    steps_skipped: list[str],
    *,
    bunit: str,
    overscan: OverscanGeometry | None,
    oscan_cards: list[tuple[str, Any, str]],
    settings: Settings,
) -> FailFlag:
    """The degraded and warning bits of a frame that was reduced."""
    flags = FailFlag(0)
    for step, bit in (
        ("bias", FailFlag.NO_BIAS),
        ("dark", FailFlag.NO_DARK),
        ("flat", FailFlag.NO_FLAT),
        ("mask", FailFlag.NO_MASK),
        ("cosmics", FailFlag.COSMICS_SKIPPED),
        ("weight", FailFlag.WEIGHT_FAILED),
    ):
        if step not in steps_applied:
            flags |= bit
    if bunit != "electron":
        flags |= FailFlag.NO_GAIN
    # apply_overscan's own fallbacks leave the data unchanged and say OSCANCOR = F.
    fell_back = (
        settings.calib.overscan_correct
        and getattr(overscan, "detected", False)
        and any(card[0] == "OSCANCOR" and card[1] is False for card in oscan_cards)
    )
    if overscan is not None and ("overscan" in steps_skipped or fell_back):
        flags |= FailFlag.OVERSCAN_FAILED
    return flags
