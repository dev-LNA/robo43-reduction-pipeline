"""Grouping of reduced (or raw) frames into waveplate sequences.

Cam1 + IAGPOL writes only the waveplate position (``LAMINA`` / ``LAM-POS``), so
sequences are inferred from object, filter, detector configuration, exposure time,
order of positions and time gaps.  SPARC4 writes the sequence bookkeeping itself
(``NSEQ``, ``SEQINDEX``, ``CYCLIND``).  A reduced robo43 product keeps the raw
header cards in its ``SCI`` header, so either header can be passed.

The caller selects the frames: calibration frames (bias, flat, dark) also carry a
waveplate position on Cam1 and are not recognised here.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from robo43.polarimetry.flags import SequenceFail

__all__ = [
    "PERIOD_POSITIONS",
    "PolFrame",
    "RejectedGroup",
    "Sequence",
    "complete_cycles",
    "group_cam1",
    "group_sparc4",
    "has_waveplate_position",
    "normalise_object",
    "pol_frame_from_header",
]

logger = logging.getLogger(__name__)

#: Waveplate step between consecutive positions, degrees.
STEP_DEG = 22.5

#: Positions in one modulation period: the half-wave signal repeats every 90 deg of
#: waveplate angle, the quarter-wave signal every 180 deg.
PERIOD_POSITIONS: Mapping[str, int] = {"half": 4, "quarter": 8}

_NIGHT_DIR = re.compile(r"^\d{8}$")
_PROC_SUFFIX = re.compile(r"_proc(?=\.(fits|fit|fts)(\.fz|\.gz)?$)", re.IGNORECASE)
_WPSEL = {"L2": "half", "L4": "quarter"}


@dataclass(frozen=True)
class PolFrame:
    """One frame taken through the waveplate."""

    path: Path
    raw_name: str
    night: str
    object: str
    object_key: str
    filter: str
    channel: int | None
    position: int
    psi_deg: float
    exptime: float
    date_obs: datetime
    mjd: float
    config_key: tuple[Hashable, ...]
    image_name: str | None = None
    retarder: str | None = None
    calw: str | None = None
    nseq: int | None = None
    seqindex: int | None = None
    ncycles: int | None = None
    cycind: int | None = None


@dataclass
class Sequence:
    """An ordered waveplate sequence, ready to be measured."""

    frames: list[PolFrame]
    instrument: str
    key: tuple[Hashable, ...]
    retarder: str | None
    positions: tuple[int, ...]
    complete_cycles: int
    flags: SequenceFail = SequenceFail.OK
    notes: list[str] = field(default_factory=list)


@dataclass
class RejectedGroup:
    """Frames that did not become a sequence, and why."""

    frames: list[PolFrame]
    key: tuple[Hashable, ...]
    reason: str
    flags: SequenceFail = SequenceFail.OK


def normalise_object(name: str) -> str:
    """Object name used for grouping: lower case, no spaces, underscores or hyphens."""
    return re.sub(r"[\s_\-]+", "", str(name)).lower()


def complete_cycles(positions: Iterable[int], retarder: str | None) -> int:
    """Number of complete modulation cycles in a set of positions.

    A cycle needs every residue of the position modulo the modulation period, so
    ``0,1,2,3,8,9,10,11`` counts as two half-wave cycles and ``2,3,0,1`` as one.
    An unknown retarder is treated as half-wave.
    """
    period = PERIOD_POSITIONS.get(retarder or "half", 4)
    counts = Counter(p % period for p in positions)
    return min(counts.get(r, 0) for r in range(period))


# ---------------------------------------------------------------------------
# headers
# ---------------------------------------------------------------------------


def _text(header: Mapping[str, Any], key: str) -> str | None:
    value = header.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int(header: Mapping[str, Any], key: str) -> int | None:
    value = header.get(key)
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _float(header: Mapping[str, Any], key: str) -> float | None:
    value = header.get(key)
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _date_obs(header: Mapping[str, Any]) -> datetime | None:
    text = _text(header, "DATE-OBS")
    if text is None or "T" not in text:
        return None
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)


def _night(path: Path, date_obs: datetime) -> str:
    for part in reversed(path.parts[:-1]):
        if _NIGHT_DIR.match(part):
            try:
                datetime.strptime(part, "%Y%m%d")  # validity check only
            except ValueError:
                continue
            return part
    return (date_obs - timedelta(hours=12)).strftime("%Y%m%d")


def _cam1_position(header: Mapping[str, Any], path: Path) -> int | None:
    lamina = _text(header, "LAMINA")
    from_lamina = None
    if lamina is not None:
        match = re.fullmatch(r"[Ll]([0-9A-Fa-f])", lamina)
        if match:
            from_lamina = int(match.group(1), 16)
    lam_pos = _int(header, "LAM-POS")
    if lam_pos is not None and not 0 <= lam_pos <= 15:
        lam_pos = None
    if from_lamina is None:
        return lam_pos
    if lam_pos is not None and lam_pos != from_lamina:
        logger.warning("%s: LAMINA %s and LAM-POS %s disagree; using LAMINA", path, lamina, lam_pos)
    return from_lamina


def _sparc4_psi(header: Mapping[str, Any], position: int, path: Path) -> float:
    expected = STEP_DEG * position
    angle = _float(header, "WPANG")
    if angle is not None:
        angle %= 360.0
        if abs((angle - expected + 180.0) % 360.0 - 180.0) <= 1.0:
            return angle
    logger.warning(
        "%s: WPANG %s does not match WPPOS %d; using %.1f deg", path, angle, position + 1, expected
    )
    return expected


def has_waveplate_position(header: Mapping[str, Any]) -> bool:
    """Whether the frame has the usable waveplate position the polarimetry stage needs.

    The same test as :func:`pol_frame_from_header`: Cam1 ``LAMINA`` / ``LAM-POS``, or a SPARC4
    half/quarter-wave plate (``WPSEL`` ``L2``/``L4``) with ``WPPOS`` 1-16.  ``INSTMODE`` is not
    used.
    """
    if _cam1_position(header, Path("<header>")) is not None:
        return True
    plate = _WPSEL.get((_text(header, "WPSEL") or "").upper())
    wppos = _int(header, "WPPOS")
    return bool(plate) and wppos is not None and 1 <= wppos <= 16


def pol_frame_from_header(
    header: Mapping[str, Any],
    path: str | Path,
    instrument: str,
    *,
    retarder: str = "half",
) -> PolFrame | None:
    """Build a :class:`PolFrame`, or ``None`` when the frame is not polarimetric.

    ``instrument`` is ``'cam1'`` or ``'sparc4'``.  ``retarder`` applies to Cam1
    only, whose headers do not record the waveplate.  ``None`` is returned when
    there is no usable waveplate position (Cam1), no half/quarter-wave plate or
    position (SPARC4), or no usable ``DATE-OBS``.
    """
    path = Path(path)
    kind = instrument.lower()
    if kind == "cam1":
        position = _cam1_position(header, path)
        plate: str | None = retarder
    elif kind == "sparc4":
        plate = _WPSEL.get((_text(header, "WPSEL") or "").upper())
        wppos = _int(header, "WPPOS")
        position = wppos - 1 if plate and wppos is not None and 1 <= wppos <= 16 else None
    else:
        msg = f"unknown polarimetry instrument {instrument!r} (expected 'cam1' or 'sparc4')"
        raise ValueError(msg)
    if position is None:
        return None

    date_obs = _date_obs(header)
    if date_obs is None:
        logger.warning("%s: no usable DATE-OBS; frame skipped", path)
        return None

    psi = STEP_DEG * position if kind == "cam1" else _sparc4_psi(header, position, path)
    if kind == "cam1":
        amplifier = "/".join(str(_text(header, k)) for k in ("OUTPTAMP", "PREAMP", "GAIN"))
    else:
        amplifier = "/".join(
            str(_text(header, k)) for k in ("PREAMP", "GAIN", "READRATE", "EMGAIN")
        )
    binning = f"{_int(header, 'HBIN') or 1}x{_int(header, 'VBIN') or 1}"
    exptime = _float(header, "EXPTIME")
    obj = _text(header, "OBJECT") or ""
    epoch = datetime(1858, 11, 17, tzinfo=UTC)
    sparc = kind == "sparc4"

    return PolFrame(
        path=path,
        raw_name=_PROC_SUFFIX.sub("", path.name),
        night=_night(path, date_obs),
        object=obj,
        object_key=normalise_object(obj),
        filter=_text(header, "FILTER") or "",
        channel=_int(header, "CHANNEL") if sparc else None,
        position=position,
        psi_deg=psi,
        exptime=exptime if exptime is not None else 0.0,
        date_obs=date_obs,
        mjd=(date_obs - epoch).total_seconds() / 86400.0,
        config_key=(amplifier, _int(header, "NAXIS1"), _int(header, "NAXIS2"), binning),
        image_name=None if sparc else _text(header, "IMAGE"),
        retarder=plate,
        calw=_text(header, "CALW") if sparc else None,
        nseq=_int(header, "NSEQ") if sparc else None,
        seqindex=_int(header, "SEQINDEX") if sparc else None,
        ncycles=_int(header, "NCYCLES") if sparc else None,
        cycind=_int(header, "CYCLIND") if sparc else None,
    )


# ---------------------------------------------------------------------------
# grouping
# ---------------------------------------------------------------------------


def _finish(
    frames: list[PolFrame],
    notes: list[str],
    key: tuple[Hashable, ...],
    instrument: str,
    min_positions: int,
    sequences: list[Sequence],
    rejected: list[RejectedGroup],
) -> None:
    positions = tuple(f.position for f in frames)
    distinct = len(set(positions))
    if distinct < min_positions:
        rejected.append(
            RejectedGroup(
                frames=frames,
                key=key,
                reason=f"only {distinct} distinct positions (need {min_positions})",
                flags=SequenceFail.TOO_FEW_POSITIONS,
            )
        )
        return
    retarder = frames[0].retarder
    sequences.append(
        Sequence(
            frames=frames,
            instrument=instrument,
            key=key,
            retarder=retarder,
            positions=positions,
            complete_cycles=complete_cycles(positions, retarder),
            notes=notes,
        )
    )


def group_cam1(
    frames: Iterable[PolFrame],
    *,
    min_positions: int = 4,
    max_gap_s: float = 600.0,
    drop_prefixes: tuple[str, ...] = ("acq", "test", "teste", "calag", "foco"),
    drop_substrings: tuple[str, ...] = ("_teste_",),
) -> tuple[list[Sequence], list[RejectedGroup]]:
    """Group Cam1 frames into sequences; return ``(sequences, rejected)``.

    Frames whose ``IMAGE`` card marks an acquisition or test exposure are dropped.
    Within one (night, object, filter, configuration incl. binning, exposure time)
    the frames are taken in time order and a new group starts when the gap to the
    previous frame exceeds ``max_gap_s + exptime`` or a position already in the
    group comes back.  An immediate repeat of a position is a retry and replaces
    the previous frame.  A cycle may start anywhere (``2,3,0,1``), skip positions
    or stop early; groups with fewer than ``min_positions`` distinct positions are
    rejected.
    """
    sequences: list[Sequence] = []
    rejected: list[RejectedGroup] = []
    dropped: list[PolFrame] = []
    buckets: dict[tuple[Hashable, ...], list[PolFrame]] = {}
    for frame in frames:
        name = (frame.image_name or "").lower()
        if name.startswith(tuple(drop_prefixes)) or any(s in name for s in drop_substrings):
            dropped.append(frame)
            continue
        key = (frame.night, frame.object_key, frame.filter, frame.config_key,
               round(frame.exptime, 4))
        buckets.setdefault(key, []).append(frame)
    if dropped:
        rejected.append(
            RejectedGroup(frames=dropped, key=(), reason="acquisition/test frames (IMAGE name)")
        )

    for key, bucket in buckets.items():
        current: list[PolFrame] = []
        notes: list[str] = []
        for frame in sorted(bucket, key=lambda f: (f.date_obs, f.raw_name)):
            if current:
                gap = (frame.date_obs - current[-1].date_obs).total_seconds()
                late = gap > max_gap_s + frame.exptime
                if not late and frame.position == current[-1].position:
                    notes.append(
                        f"retry at position {frame.position}: dropped {current[-1].raw_name}"
                    )
                    current[-1] = frame
                    continue
                if late or any(f.position == frame.position for f in current):
                    _finish(current, notes, key, "cam1", min_positions, sequences, rejected)
                    current, notes = [], []
            current.append(frame)
        if current:
            _finish(current, notes, key, "cam1", min_positions, sequences, rejected)

    sequences.sort(key=lambda s: (s.frames[0].date_obs, s.frames[0].raw_name))
    return sequences, rejected


def group_sparc4(
    frames: Iterable[PolFrame], *, min_positions: int = 4
) -> tuple[list[Sequence], list[RejectedGroup]]:
    """Group SPARC4 frames into sequences; return ``(sequences, rejected)``.

    Within one (night, channel, retarder, ``NSEQ``, ``CALW``, exposure time,
    object, detector configuration) a new sequence starts when ``CYCLIND`` changes
    or ``SEQINDEX`` does not increase (without ``SEQINDEX``: when a position comes
    back).  Positions come from ``WPPOS``.
    """
    sequences: list[Sequence] = []
    rejected: list[RejectedGroup] = []
    buckets: dict[tuple[Hashable, ...], list[PolFrame]] = {}
    for frame in frames:
        key = (frame.night, frame.channel, frame.retarder, frame.nseq, frame.calw,
               round(frame.exptime, 5), frame.object_key, frame.config_key)
        buckets.setdefault(key, []).append(frame)

    for key, bucket in buckets.items():
        current: list[PolFrame] = []
        for frame in sorted(bucket, key=lambda f: (f.date_obs, f.seqindex or 0, f.raw_name)):
            if current:
                previous = current[-1]
                if frame.seqindex is not None and previous.seqindex is not None:
                    restart = frame.seqindex <= previous.seqindex
                else:
                    restart = any(f.position == frame.position for f in current)
                if restart or frame.cycind != previous.cycind:
                    _finish(current, [], key, "sparc4", min_positions, sequences, rejected)
                    current = []
            current.append(frame)
        if current:
            _finish(current, [], key, "sparc4", min_positions, sequences, rejected)

    sequences.sort(key=lambda s: (s.frames[0].date_obs, s.frames[0].channel or 0))
    return sequences, rejected
