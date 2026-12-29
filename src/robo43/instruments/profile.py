"""Instrument profiles: per-telescope keywords, layout, and site geometry.

A profile describes everything that varies from telescope to telescope --
plate scale, gain, saturation, the filter map, header keyword aliases, and
site location -- so the rest of the pipeline can stay instrument-agnostic.
Profiles are loaded from TOML files, either packaged with the distribution
(``robo43.data.instruments``) or dropped by a user into
``~/.config/robo43/instruments``, where a user file shadows a packaged one of
the same name.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import statistics
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import astropy.units as u
from astropy.coordinates import EarthLocation

from robo43.exceptions import ConfigError
from robo43.instruments.keywords import DEFAULT_IMAGETYP_MAP, DEFAULT_KEYWORD_ALIASES

if TYPE_CHECKING:
    from astropy.io import fits

logger = logging.getLogger(__name__)

USER_PROFILE_DIR = Path.home() / ".config" / "robo43" / "instruments"

#: Known keys inside the top-level ``[instrument]`` table.
_KNOWN_INSTRUMENT_KEYS = {
    "name",
    "matches",
    "pixel_scale_arcsec",
    "gain_e_per_adu",
    "read_noise_e",
    "saturation_adu",
    "nonlinearity_adu",
    "binning_keyword",
    "trust_header_wcs",
    "calib",
    "readout_mode_rule",
    "readout_mode_keywords",
    "gain_keyword",
    "read_noise_keyword",
    "tile_gain_pattern",
    "layout",
    "filters",
    "keywords",
    "imagetyp_map",
    "site",
    "astrometry",
    "version",
}


@dataclass(frozen=True, slots=True)
class InstrumentLayout:
    """CCD readout geometry: HDU, amplifiers, overscan/trim regions."""

    science_hdu: int | str = 0
    n_amplifiers: int = 1
    overscan: str | None = None
    trim: str | None = None
    flip_y: bool = False
    # False for a detector with no overscan/prescan at all: the runtime
    # overscan detection is then not run (it could mistake a vignetted edge for
    # overscan and trim it).
    detect_overscan: bool = True


@dataclass(frozen=True, slots=True)
class InstrumentCalibOptions:
    """Optional per-instrument calibration-fallback policy (``[instrument.calib]``).

    Defaults mean "pooling off": an instrument profile that omits this table
    keeps today's zero-trigger flat fallback
    (:func:`robo43.calib.fallback.collect_fallback_frames`) unchanged.
    Setting ``flat_pool = true`` switches every filter's flat build to the
    always-on multi-night pooling policy
    (:func:`robo43.calib.fallback.pool_flat_frames`): pool the current
    night's own flats with every matching flat from the previous
    ``flat_pool_min_nights`` calendar days, extend night by night up to
    ``flat_pool_max_nights`` days if the pool is still short of
    ``flat_pool_target_frames``, and accept fewer than the target rather
    than searching further within that window.

    Two further, independent policies pool on **both** sides of the night
    (:mod:`robo43.calib.pool`); both default to off, and a profile that does
    not set their keys behaves exactly as before:

    * ``bias_pool = true`` pools the master bias from the night's own bias
      plus sibling nights within ``bias_pool_window_nights`` calendar days
      (earlier and later), nearest first, whole nights, until at least
      ``bias_pool_target_frames`` frames.  ``bias_pool_gain_max_frames`` caps
      how many of those frames the runtime gain measurement reads (it keeps
      one full-frame array alive per bias frame); 0 = no cap.
    * ``flat_pool = true`` together with ``flat_pool_window_nights > 0``
      replaces the backward-only flat pool above by the same symmetric,
      nearest-first, whole-night pool within ``flat_pool_window_nights``
      days, until at least ``flat_pool_target_frames`` frames;
      ``flat_pool_min_nights`` / ``flat_pool_max_nights`` are then unused.
      With ``flat_master_roots`` (a list of directories ``<root>/YYYYMMDD/
      calib/`` holding earlier reductions' masters) a flat pool short of the
      target is replaced by the existing master of that filter closest in
      time (see :func:`robo43.calib.pool.find_nearest_master_flat`); without
      it a short pool is built as-is.
      With ``flat_pool_level_check`` (default true) the symmetric pool reads a
      central subsample of each candidate raw flat and does not count frames
      outside the master builder's level cut towards the target (see
      :mod:`robo43.calib.pool`).

    In both, only frames matching the science frames' camera configuration
    (readout mode, gain setting, binning, frame shape) and, for flats, the
    filter are counted.

    ``split_by_config = true`` is for an instrument that changes camera
    configuration (amplifier, gain, binning, frame size) within a night:
    ``robo43 reduce`` then processes each configuration of the science frames
    separately, with its own masters in ``<calibdir>/cfg_<configuration>/``,
    so calibrations are never mixed or applied across configurations. In a
    configuration without any bias frame the darks are not used either (they
    still hold the bias pedestal and must not be scaled).

    ``bad_columns`` lists defective column segments of the sensor as
    ``(x, first_row, last_row)``, 0-based and inclusive, in the reduced
    (trimmed) frame of shape ``bad_column_shape`` = ``(rows, columns)``.
    ``robo43 reduce`` flags them ``DQ.BAD_COLUMN`` in every frame of that
    shape, with or without a static mask.
    """

    split_by_config: bool = False
    flat_pool: bool = False
    flat_pool_min_nights: int = 10
    flat_pool_max_nights: int = 20
    flat_pool_target_frames: int = 20
    flat_pool_window_nights: int = 0
    flat_master_roots: tuple[str, ...] = ()
    flat_pool_level_check: bool = True
    bias_pool: bool = False
    bias_pool_window_nights: int = 10
    bias_pool_target_frames: int = 20
    bias_pool_gain_max_frames: int = 12
    bad_columns: tuple[tuple[int, int, int], ...] = ()
    bad_column_shape: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class ReadoutModeVote:
    """One header card's vote on a frame's readout mode.

    Either a threshold vote (``threshold`` with ``below`` and ``at_or_above``:
    the card's number below the threshold votes ``below``, at or above it
    ``at_or_above``) or a value-map vote (``values``: ``(number, mode)`` pairs;
    a card number equal to one of them votes that mode, any other number gives
    no vote).  A missing or non-numeric card gives no vote.
    """

    keyword: str
    threshold: float | None = None
    below: str | None = None
    at_or_above: str | None = None
    values: tuple[tuple[float, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ReadoutModeRule:
    """Profile-driven readout-mode derivation (``[instrument.readout_mode_rule]``).

    ``votes`` are listed in priority order; the first vote that gives a mode
    decides it.  When the votes present disagree a WARNING is logged (once per
    process per profile); when no vote is present at all ``default`` is used
    and a WARNING is logged the same way.  The result is the frame's
    ``readout_mode`` (origin ``DERIVED``); it replaces a ``readout_mode`` read
    from the header keyword aliases but never an explicit ``--set`` /
    overrides value.  A profile without the table has no rule
    (``InstrumentProfile.readout_mode_rule`` is ``None``).
    """

    default: str
    votes: tuple[ReadoutModeVote, ...]


@dataclass(frozen=True, slots=True)
class InstrumentProfile:
    """Everything the pipeline needs to know about one instrument."""

    name: str
    matches: dict[str, tuple[str, ...]]
    pixel_scale_arcsec: float | None
    # A static e-/ADU conversion, loadable for an instrument whose gain truly
    # is a fixed constant. ROBO43's profile omits it: the QHY600M's GAIN
    # header keyword is a vendor setting index, not a conversion factor, so
    # nothing may fall back to this field for it -- the physical value is
    # measured at runtime instead (see robo43.calib.gain). ``None`` here
    # means "not a fixed instrument property"; it is never silently assumed.
    gain_e_per_adu: float | None
    read_noise_e: float | None
    saturation_adu: float | None
    nonlinearity_adu: float | None
    binning_keyword: str
    layout: InstrumentLayout
    valid_filters: tuple[str, ...]
    filter_map: dict[str, str]
    keywords: dict[str, tuple[str, ...]]
    imagetyp_map: dict[str, str]
    site_lat_deg: float | None
    site_lon_deg: float | None
    site_elevation_m: float | None
    index_scales: tuple[int, ...] | None
    search_radius_deg: float
    # Optional Gaia-referenced absolute-calibration maps (robo43.photometry.gaia_zp):
    # canonical filter name -> gaiaxpy PhotometricSystem.JPLUS band name, and
    # canonical filter name -> robo43.photometry.gaia_zp.GAIA_TRANSFORMS key.
    # Empty dicts (the default, so every pre-existing InstrumentProfile(...)
    # call site keeps working unchanged) mean "no Gaia reference mapping for
    # any filter of this instrument" -- absolute calibration then reports
    # "unavailable" for every frame rather than raising.
    filter_gaia_xp: dict[str, str] = field(default_factory=dict)
    filter_gaia_transform: dict[str, str] = field(default_factory=dict)
    # Whether the raw header's WCS (CD matrix, or CDELT/PC pair) can be
    # trusted as a real plate solve. False for an instrument whose header
    # WCS is a known-nominal design value (see t80s.toml): derive_pixel_scale
    # then skips the header-WCS step, and reduced products get their WCS
    # rescaled to pixel_scale_arcsec instead of carrying the nominal one.
    trust_header_wcs: bool = True
    calib: InstrumentCalibOptions = field(default_factory=InstrumentCalibOptions)
    # Optional derivation of readout_mode from header cards (see ReadoutModeRule);
    # None (the default) means readout_mode is taken from the header aliases only.
    readout_mode_rule: ReadoutModeRule | None = None
    version: str = "1"
    source: str = "packaged"
    # Optional relative per-tile (per-amplifier) gain pattern per readout mode
    # (``[instrument.tile_gain_pattern]``): readout mode -> one value per
    # tile in row-major tile order, normalised to median 1. When a mode has an
    # entry, robo43.calib.gain.apply_tile_gain_pattern makes that mode's
    # per-tile gains K_run * p_t instead of the noisy per-tile PTC values.
    # Empty (the default) means every group keeps its per-tile PTC gains.
    tile_gain_pattern: dict[str, tuple[float, ...]] = field(default_factory=dict)
    # Header cards whose values, joined with "/", name the readout mode (for a
    # camera whose amplifier is described by several cards). Empty (the
    # default) keeps the header-alias / readout_mode_rule behaviour.
    readout_mode_keywords: tuple[str, ...] = ()
    # Header cards holding a physical gain (e-/ADU) and read noise (e-). When
    # both are set they are used instead of the runtime photon-transfer
    # measurement (unless settings.calib.gain_from_header is false). None (the
    # default) for every camera whose GAIN card is only a setting index.
    gain_keyword: str | None = None
    read_noise_keyword: str | None = None
    # Astrometric residual-RMS limit for this instrument (``[instrument.astrometry]
    # rms_max_arcsec``).  It replaces the built-in default of astrometry.rms_max_arcsec
    # only; a user-set value wins (see Settings.astrometry_for).
    rms_max_arcsec: float | None = None
    # The file the profile was loaded from and its sha256 (card ``INSTPSHA``): delivery keeps a
    # copy of it.  None for an inline profile.
    path: Path | None = None
    sha256: str | None = None

    def canonical_filter(self, raw: str | None) -> str | None:
        """Map a raw ``FILTER`` header value onto its canonical name."""
        if raw is None:
            return None
        if raw in self.filter_map:
            return self.filter_map[raw]
        if not self.valid_filters:
            return raw
        if raw.lower() in {v.lower() for v in self.valid_filters}:
            return raw
        logger.debug("%s: unrecognised filter name %r", self.name, raw)
        return raw

    def canonical_frame_type(self, raw: str | None) -> str | None:
        """Map a raw ``IMAGETYP`` value onto ``bias``/``dark``/``flat``/``science``."""
        if raw is None:
            return None
        needle = raw.lower()
        for key, value in self.imagetyp_map.items():
            if key.lower() == needle:
                return value
        for key, value in DEFAULT_IMAGETYP_MAP.items():
            if key.lower() == needle:
                return value
        return None

    def aliases_for(self, field: str) -> tuple[str, ...]:
        """Return the ordered header-keyword aliases for a canonical field."""
        own = self.keywords.get(field, ())
        seen = {a.lower() for a in own}
        extra = tuple(
            a for a in DEFAULT_KEYWORD_ALIASES.get(field, ()) if a.lower() not in seen
        )
        return tuple(own) + extra

    def earth_location(self) -> EarthLocation | None:
        """Return the observatory location, or ``None`` if the site is unset."""
        if self.site_lat_deg is None or self.site_lon_deg is None:
            return None
        height = self.site_elevation_m if self.site_elevation_m is not None else 0.0
        return EarthLocation.from_geodetic(
            lon=self.site_lon_deg * u.deg,
            lat=self.site_lat_deg * u.deg,
            height=height * u.m,
        )


def _float_or_none(instrument: dict[str, Any], key: str, origin: str) -> float | None:
    if key not in instrument:
        return None
    value = instrument[key]
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        msg = f"{origin}: {key} must be a number, got {value!r}"
        raise ConfigError(msg) from exc


_READOUT_RULE_KEYS = {"default", "votes"}
_READOUT_VOTE_KEYS = {"keyword", "threshold", "below", "at_or_above", "map"}


def _nonempty_str(value: Any, what: str, origin: str) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = (
            f"{origin}: [instrument.readout_mode_rule] {what} must be a "
            f"non-empty string, got {value!r}"
        )
        raise ConfigError(msg)
    return value.strip()


def _finite_number(value: Any, what: str, origin: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = (
            f"{origin}: [instrument.readout_mode_rule] {what} must be a "
            f"number, got {value!r}"
        )
        raise ConfigError(msg)
    number = float(value)
    if not math.isfinite(number):
        msg = f"{origin}: [instrument.readout_mode_rule] {what} must be finite, got {value!r}"
        raise ConfigError(msg)
    return number


def _parse_readout_mode_vote(raw: Any, index: int, origin: str) -> ReadoutModeVote:
    label = f"votes[{index}]"
    if not isinstance(raw, dict):
        msg = f"{origin}: [instrument.readout_mode_rule] {label} must be a table"
        raise ConfigError(msg)
    unknown = set(raw) - _READOUT_VOTE_KEYS
    if unknown:
        msg = (
            f"{origin}: unknown key(s) {sorted(unknown)} in "
            f"[instrument.readout_mode_rule] {label}"
        )
        raise ConfigError(msg)
    if "keyword" not in raw:
        msg = f"{origin}: [instrument.readout_mode_rule] {label} is missing key 'keyword'"
        raise ConfigError(msg)
    keyword = _nonempty_str(raw["keyword"], f"{label} keyword", origin)
    threshold_keys = {"threshold", "below", "at_or_above"} & set(raw)
    has_map = "map" in raw
    if has_map and threshold_keys:
        msg = (
            f"{origin}: [instrument.readout_mode_rule] {label} cannot combine 'map' "
            f"with {sorted(threshold_keys)}"
        )
        raise ConfigError(msg)
    if has_map:
        raw_map = raw["map"]
        if not isinstance(raw_map, dict) or not raw_map:
            msg = (
                f"{origin}: [instrument.readout_mode_rule] {label} map must be a "
                f"non-empty table of number = mode, got {raw_map!r}"
            )
            raise ConfigError(msg)
        pairs: list[tuple[float, str]] = []
        for raw_key, raw_mode in raw_map.items():
            try:
                number = float(raw_key)
            except (TypeError, ValueError) as exc:
                msg = (
                    f"{origin}: [instrument.readout_mode_rule] {label} map key "
                    f"{raw_key!r} is not a number"
                )
                raise ConfigError(msg) from exc
            if not math.isfinite(number):
                msg = (
                    f"{origin}: [instrument.readout_mode_rule] {label} map key "
                    f"{raw_key!r} must be finite"
                )
                raise ConfigError(msg)
            pairs.append((number, _nonempty_str(raw_mode, f"{label} map value", origin)))
        return ReadoutModeVote(keyword=keyword, values=tuple(pairs))
    missing = [k for k in ("threshold", "below", "at_or_above") if k not in raw]
    if missing:
        msg = (
            f"{origin}: [instrument.readout_mode_rule] {label} needs either 'map' or "
            f"'threshold', 'below' and 'at_or_above' (missing {missing})"
        )
        raise ConfigError(msg)
    return ReadoutModeVote(
        keyword=keyword,
        threshold=_finite_number(raw["threshold"], f"{label} threshold", origin),
        below=_nonempty_str(raw["below"], f"{label} below", origin),
        at_or_above=_nonempty_str(raw["at_or_above"], f"{label} at_or_above", origin),
    )


def _parse_readout_mode_rule(raw: Any, origin: str) -> ReadoutModeRule:
    """Validate an ``[instrument.readout_mode_rule]`` table (``default`` and ``votes`` required)."""
    if not isinstance(raw, dict):
        msg = f"{origin}: [instrument.readout_mode_rule] must be a table"
        raise ConfigError(msg)
    unknown = set(raw) - _READOUT_RULE_KEYS
    if unknown:
        msg = f"{origin}: unknown key(s) {sorted(unknown)} in [instrument.readout_mode_rule]"
        raise ConfigError(msg)
    missing = [k for k in ("default", "votes") if k not in raw]
    if missing:
        msg = f"{origin}: [instrument.readout_mode_rule] is missing key(s) {missing}"
        raise ConfigError(msg)
    default = _nonempty_str(raw["default"], "default", origin)
    raw_votes = raw["votes"]
    if not isinstance(raw_votes, list) or not raw_votes:
        msg = (
            f"{origin}: [instrument.readout_mode_rule] votes must be a non-empty "
            f"list of tables ([[instrument.readout_mode_rule.votes]])"
        )
        raise ConfigError(msg)
    votes = tuple(_parse_readout_mode_vote(v, i, origin) for i, v in enumerate(raw_votes))
    return ReadoutModeRule(default=default, votes=votes)


#: How far from 1 the median of a tile gain pattern may be (the tool writes 6
#: decimals, so rounding stays far inside this).
_TILE_PATTERN_MEDIAN_TOL = 1e-5


def _parse_tile_gain_pattern(
    raw: Any,
    *,
    n_tiles: int,
    readout_mode_rule: ReadoutModeRule | None,
    origin: str,
) -> dict[str, tuple[float, ...]]:
    """Validate an ``[instrument.tile_gain_pattern]`` table.

    Each key is a readout mode (one of the modes the profile's
    ``[instrument.readout_mode_rule]`` can produce, when it has one) and each
    value a list of exactly ``n_tiles`` (``[instrument.layout] n_amplifiers``)
    finite, positive numbers with median 1 (the definition of the summary K,
    the median over tiles).
    """
    where = f"{origin}: [instrument.tile_gain_pattern]"
    if not isinstance(raw, dict):
        msg = f"{where} must be a table"
        raise ConfigError(msg)
    known_modes: set[str] | None = None
    if readout_mode_rule is not None:
        known_modes = {readout_mode_rule.default}
        for vote in readout_mode_rule.votes:
            if vote.below is not None:
                known_modes.add(vote.below)
            if vote.at_or_above is not None:
                known_modes.add(vote.at_or_above)
            known_modes.update(mode for _number, mode in vote.values)
    table: dict[str, tuple[float, ...]] = {}
    for mode, values in raw.items():
        label = f"{where} {mode!r}"
        if not isinstance(mode, str) or not mode.strip():
            msg = f"{where} keys must be non-empty readout-mode names, got {mode!r}"
            raise ConfigError(msg)
        if known_modes is not None and mode not in known_modes:
            msg = (
                f"{label}: unknown readout mode (the profile's readout_mode_rule "
                f"produces {sorted(known_modes)})"
            )
            raise ConfigError(msg)
        if not isinstance(values, list):
            msg = f"{label} must be a list of {n_tiles} numbers"
            raise ConfigError(msg)
        if len(values) != n_tiles:
            msg = (
                f"{label} has {len(values)} value(s), expected {n_tiles} "
                f"([instrument.layout] n_amplifiers)"
            )
            raise ConfigError(msg)
        numbers: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                msg = f"{label} values must be numbers, got {value!r}"
                raise ConfigError(msg)
            number = float(value)
            if not math.isfinite(number) or number <= 0:
                msg = f"{label} values must be finite and > 0, got {value!r}"
                raise ConfigError(msg)
            numbers.append(number)
        median = statistics.median(numbers)
        if abs(median - 1.0) > _TILE_PATTERN_MEDIAN_TOL:
            msg = (
                f"{label} must be normalised to median 1 (the summary K is the median "
                f"over tiles), got median {median!r}"
            )
            raise ConfigError(msg)
        table[mode] = tuple(numbers)
    return table


def _parse_bad_columns(
    raw_calib: Mapping[str, Any], origin: str
) -> tuple[tuple[tuple[int, int, int], ...], tuple[int, int] | None]:
    """``bad_columns`` and ``bad_column_shape`` of ``[instrument.calib]``."""
    raw_columns = raw_calib.get("bad_columns", [])
    raw_shape = raw_calib.get("bad_column_shape")
    if not raw_columns and raw_shape is None:
        return (), None
    try:
        rows, width = (int(v) for v in raw_shape)
        columns = tuple((int(x), int(y0), int(y1)) for x, y0, y1 in raw_columns)
    except (TypeError, ValueError) as exc:
        msg = (
            f"{origin}: [instrument.calib] bad_columns needs [x, first_row, last_row] "
            "entries and bad_column_shape = [rows, columns]"
        )
        raise ConfigError(msg) from exc
    for x, y0, y1 in columns:
        if not (0 <= x < width and 0 <= y0 <= y1 < rows):
            msg = (
                f"{origin}: [instrument.calib] bad_columns entry [{x}, {y0}, {y1}] is "
                f"outside bad_column_shape {[rows, width]}"
            )
            raise ConfigError(msg)
    return columns, (rows, width)


def _profile_from_toml_dict(
    data: dict[str, Any], *, path_for_errors: str, source: str
) -> InstrumentProfile:
    unknown_top = set(data) - {"instrument"}
    if unknown_top:
        msg = f"{path_for_errors}: unknown top-level key(s) {sorted(unknown_top)}"
        raise ConfigError(msg)
    if "instrument" not in data:
        msg = f"{path_for_errors}: missing top-level [instrument] table"
        raise ConfigError(msg)
    instrument = data["instrument"]
    if not isinstance(instrument, dict):
        msg = f"{path_for_errors}: [instrument] must be a table"
        raise ConfigError(msg)

    unknown = set(instrument) - _KNOWN_INSTRUMENT_KEYS
    if unknown:
        msg = f"{path_for_errors}: unknown key(s) {sorted(unknown)} in [instrument]"
        raise ConfigError(msg)

    name = instrument.get("name")
    if not name:
        msg = f"{path_for_errors}: [instrument] is missing required key 'name'"
        raise ConfigError(msg)

    raw_matches = instrument.get("matches", {})
    matches = {k: tuple(v) for k, v in raw_matches.items()}

    raw_scale = instrument.get("pixel_scale_arcsec")
    if raw_scale is None or raw_scale == "derive":
        pixel_scale_arcsec = None
    else:
        try:
            pixel_scale_arcsec = float(raw_scale)
        except (TypeError, ValueError) as exc:
            msg = (
                f"{path_for_errors}: pixel_scale_arcsec must be 'derive' or a "
                f"number, got {raw_scale!r}"
            )
            raise ConfigError(msg) from exc

    gain_e_per_adu = _float_or_none(instrument, "gain_e_per_adu", path_for_errors)
    read_noise_e = _float_or_none(instrument, "read_noise_e", path_for_errors)
    saturation_adu = _float_or_none(instrument, "saturation_adu", path_for_errors)
    nonlinearity_adu = _float_or_none(instrument, "nonlinearity_adu", path_for_errors)
    binning_keyword = instrument.get("binning_keyword", "XBINNING")
    trust_header_wcs = bool(instrument.get("trust_header_wcs", True))

    raw_calib = instrument.get("calib", {})
    bad_columns, bad_column_shape = _parse_bad_columns(raw_calib, path_for_errors)
    calib_options = InstrumentCalibOptions(
        split_by_config=bool(raw_calib.get("split_by_config", False)),
        flat_pool=bool(raw_calib.get("flat_pool", False)),
        flat_pool_min_nights=int(raw_calib.get("flat_pool_min_nights", 10)),
        flat_pool_max_nights=int(raw_calib.get("flat_pool_max_nights", 20)),
        flat_pool_target_frames=int(raw_calib.get("flat_pool_target_frames", 20)),
        flat_pool_window_nights=int(raw_calib.get("flat_pool_window_nights", 0)),
        flat_master_roots=tuple(str(r) for r in raw_calib.get("flat_master_roots", ())),
        flat_pool_level_check=bool(raw_calib.get("flat_pool_level_check", True)),
        bias_pool=bool(raw_calib.get("bias_pool", False)),
        bias_pool_window_nights=int(raw_calib.get("bias_pool_window_nights", 10)),
        bias_pool_target_frames=int(raw_calib.get("bias_pool_target_frames", 20)),
        bias_pool_gain_max_frames=int(raw_calib.get("bias_pool_gain_max_frames", 12)),
        bad_columns=bad_columns,
        bad_column_shape=bad_column_shape,
    )
    for _key in (
        "flat_pool_window_nights",
        "bias_pool_window_nights",
        "bias_pool_gain_max_frames",
    ):
        if getattr(calib_options, _key) < 0:
            msg = f"[instrument.calib] {_key} must be >= 0, got {getattr(calib_options, _key)}"
            raise ConfigError(msg)
    for _key in ("flat_pool_target_frames", "bias_pool_target_frames"):
        if getattr(calib_options, _key) < 1:
            msg = f"[instrument.calib] {_key} must be >= 1, got {getattr(calib_options, _key)}"
            raise ConfigError(msg)

    readout_mode_rule = (
        _parse_readout_mode_rule(instrument["readout_mode_rule"], path_for_errors)
        if "readout_mode_rule" in instrument
        else None
    )

    version = instrument.get("version", "1")

    raw_layout = instrument.get("layout", {})
    layout = InstrumentLayout(
        science_hdu=raw_layout.get("science_hdu", 0),
        n_amplifiers=raw_layout.get("n_amplifiers", 1),
        overscan=raw_layout.get("overscan"),
        trim=raw_layout.get("trim"),
        flip_y=raw_layout.get("flip_y", False),
        detect_overscan=bool(raw_layout.get("detect_overscan", True)),
    )

    raw_mode_keywords = instrument.get("readout_mode_keywords", [])
    if not isinstance(raw_mode_keywords, list) or not all(
        isinstance(k, str) and k for k in raw_mode_keywords
    ):
        msg = f"{path_for_errors}: readout_mode_keywords must be a list of header keywords"
        raise ConfigError(msg)
    header_keywords: dict[str, str | None] = {}
    for key in ("gain_keyword", "read_noise_keyword"):
        value = instrument.get(key)
        if value is not None and not (isinstance(value, str) and value):
            msg = f"{path_for_errors}: {key} must be a header keyword, got {value!r}"
            raise ConfigError(msg)
        header_keywords[key] = value

    tile_gain_pattern = (
        _parse_tile_gain_pattern(
            instrument["tile_gain_pattern"],
            n_tiles=layout.n_amplifiers,
            readout_mode_rule=readout_mode_rule,
            origin=path_for_errors,
        )
        if "tile_gain_pattern" in instrument
        else {}
    )

    raw_filters = instrument.get("filters", {})
    valid_filters = tuple(raw_filters.get("valid", ()))
    filter_map = dict(raw_filters.get("map", {}))
    filter_gaia_xp = dict(raw_filters.get("gaia_xp", {}))
    filter_gaia_transform = dict(raw_filters.get("gaia_transform", {}))

    raw_keywords = instrument.get("keywords", {})
    keywords = {k: tuple(v) for k, v in raw_keywords.items()}

    raw_imagetyp_map = instrument.get("imagetyp_map", {})
    imagetyp_map = {str(k).lower(): v for k, v in raw_imagetyp_map.items()}

    raw_site = instrument.get("site", {})
    site_lat_deg = raw_site.get("lat_deg")
    site_lon_deg = raw_site.get("lon_deg")
    site_elevation_m = raw_site.get("elevation_m")

    raw_astrometry = instrument.get("astrometry", {})
    raw_index_scales = raw_astrometry.get("index_scales")
    if raw_index_scales is None or raw_index_scales == "derive":
        index_scales = None
    else:
        index_scales = tuple(int(v) for v in raw_index_scales)
    search_radius_deg = float(raw_astrometry.get("search_radius_deg", 0.5))
    rms_max_arcsec = _float_or_none(raw_astrometry, "rms_max_arcsec", path_for_errors)
    if rms_max_arcsec is not None and not rms_max_arcsec > 0:
        msg = f"{path_for_errors}: rms_max_arcsec must be > 0, got {rms_max_arcsec!r}"
        raise ConfigError(msg)

    return InstrumentProfile(
        name=name,
        matches=matches,
        pixel_scale_arcsec=pixel_scale_arcsec,
        gain_e_per_adu=gain_e_per_adu,
        read_noise_e=read_noise_e,
        saturation_adu=saturation_adu,
        nonlinearity_adu=nonlinearity_adu,
        binning_keyword=binning_keyword,
        layout=layout,
        valid_filters=valid_filters,
        filter_map=filter_map,
        filter_gaia_xp=filter_gaia_xp,
        filter_gaia_transform=filter_gaia_transform,
        keywords=keywords,
        imagetyp_map=imagetyp_map,
        site_lat_deg=site_lat_deg,
        site_lon_deg=site_lon_deg,
        site_elevation_m=site_elevation_m,
        index_scales=index_scales,
        search_radius_deg=search_radius_deg,
        trust_header_wcs=trust_header_wcs,
        calib=calib_options,
        readout_mode_rule=readout_mode_rule,
        version=str(version),
        source=source,
        tile_gain_pattern=tile_gain_pattern,
        readout_mode_keywords=tuple(raw_mode_keywords),
        gain_keyword=header_keywords["gain_keyword"],
        read_noise_keyword=header_keywords["read_noise_keyword"],
        rms_max_arcsec=rms_max_arcsec,
    )


def load_profile_file(
    path: str | os.PathLike[str], *, source: str = "packaged"
) -> InstrumentProfile:
    """Load and validate an instrument profile TOML file."""
    path = Path(path)
    try:
        content = path.read_bytes()
        data = tomllib.loads(content.decode("utf-8"))
    except OSError as exc:
        msg = f"cannot read instrument profile {path}: {exc}"
        raise ConfigError(msg) from exc
    except tomllib.TOMLDecodeError as exc:
        msg = f"malformed TOML in {path}: {exc}"
        raise ConfigError(msg) from exc
    profile = _profile_from_toml_dict(data, path_for_errors=str(path), source=source)
    return replace(profile, path=path, sha256=hashlib.sha256(content).hexdigest())


def available_profiles() -> dict[str, Path]:
    """Return ``{stem: path}`` for every packaged and user profile TOML.

    User profiles under :data:`USER_PROFILE_DIR` shadow packaged ones with
    the same stem.
    """
    from importlib.resources import files

    profiles: dict[str, Path] = {}
    packaged_dir = files("robo43.data.instruments")
    for entry in packaged_dir.iterdir():
        if entry.name.endswith(".toml"):
            profiles[Path(entry.name).stem] = Path(str(entry))

    if USER_PROFILE_DIR.is_dir():
        for entry in USER_PROFILE_DIR.iterdir():
            if entry.suffix == ".toml":
                profiles[entry.stem] = entry

    return profiles


def resolve_profile(
    *,
    name: str | os.PathLike[str] | None = None,
    header: fits.Header | Mapping[str, Any] | None = None,
    profile_toml: str | None = None,
) -> InstrumentProfile:
    """Resolve an :class:`InstrumentProfile` by explicit name, inline TOML, or header match."""
    profiles = available_profiles()

    if name is not None:
        candidate_path = Path(name)
        if candidate_path.suffix == ".toml" and candidate_path.is_file():
            logger.info("instrument profile loaded from filesystem path '%s'", candidate_path)
            return load_profile_file(candidate_path, source="path")
        name = str(name)
        if name not in profiles:
            known = ", ".join(sorted(profiles))
            msg = (
                f"instrument profile {name!r} not found as a registered name "
                f"(available: {known}) or as an existing .toml file path"
            )
            raise ConfigError(msg)
        logger.info("instrument profile '%s' selected explicitly by name", name)
        return load_profile_file(profiles[name])

    if profile_toml is not None:
        try:
            data = tomllib.loads(profile_toml)
        except tomllib.TOMLDecodeError as exc:
            msg = f"<profile_toml string>: malformed TOML: {exc}"
            raise ConfigError(msg) from exc
        profile = _profile_from_toml_dict(
            data, path_for_errors="<profile_toml string>", source="inline"
        )
        logger.info(
            "instrument profile selected from inline profile_toml (name='%s')",
            profile.name,
        )
        return profile

    if header is not None:
        for profile_name in sorted(profiles):
            if profile_name == "generic":
                continue
            candidate = load_profile_file(profiles[profile_name])
            if _header_matches(candidate, header):
                logger.info(
                    "instrument profile '%s' selected by header match (%s)",
                    candidate.name,
                    candidate.matches,
                )
                return candidate

    if "generic" not in profiles:
        msg = "no instrument profile matched and 'generic' fallback is not available"
        raise ConfigError(msg)
    logger.info("instrument profile 'generic' selected as fallback")
    return load_profile_file(profiles["generic"])


def _header_matches(
    profile: InstrumentProfile, header: fits.Header | Mapping[str, Any]
) -> bool:
    for keyword, accepted in profile.matches.items():
        if "*" in accepted:
            continue
        value = header.get(keyword)
        if value is None:
            return False
        value_str = str(value).strip().lower()
        if value_str not in {str(a).strip().lower() for a in accepted}:
            return False
    return True
