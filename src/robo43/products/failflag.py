"""``FAILFLAG`` bits of the robo43 -> lnapgdb contract (``docs/CONTRACT_lnapgdb.md`` section 3).

A frame is **failed** when any fatal bit is set, **degraded** when a degraded bit is set and no
fatal one, **ok** otherwise.  Astrometry and photometry bits never change the status.  Bits 24-31
belong to the polarimetry stage (one per sequence; :class:`robo43.polarimetry.flags.SequenceFail`
has the same values) and 32+ are reserved for spectroscopy.
"""

from __future__ import annotations

from enum import IntFlag

__all__ = [
    "ASTROMETRY_BITS",
    "DEGRADED_BITS",
    "FAILFLAG_BITS",
    "FATAL_BITS",
    "INFO_BITS",
    "PHOTOMETRY_BITS",
    "POLARIMETRY_BITS",
    "WARNING_BITS",
    "FailFlag",
    "flag_names",
    "status_from_flags",
]


class FailFlag(IntFlag):
    """One bit per way a frame can fail or be degraded."""

    HEADER_UNREADABLE = 1 << 0
    PIXELS_UNREADABLE = 1 << 1
    CALIB_SETUP_FAILED = 1 << 2
    WRITE_FAILED = 1 << 3
    REDUCTION_EXCEPTION = 1 << 4
    INVALID_INPUT = 1 << 5
    NO_BIAS = 1 << 6
    NO_DARK = 1 << 7
    NO_FLAT = 1 << 8
    NO_MASK = 1 << 9
    NO_GAIN = 1 << 10
    OVERSCAN_FAILED = 1 << 11
    COSMICS_SKIPPED = 1 << 12
    WEIGHT_FAILED = 1 << 13
    CALIB_BORROWED = 1 << 14
    ASTROM_FAILED = 1 << 15
    ASTROM_ERROR = 1 << 16
    PHOT_FAILED = 1 << 17
    FEW_SOURCES = 1 << 18
    ZP_FAILED = 1 << 19
    PSF_FAILED = 1 << 20
    # polarimetry sequences
    NO_OFFSET = 1 << 24
    TOO_FEW_PAIRS = 1 << 25
    TOO_FEW_POSITIONS = 1 << 26
    NO_SOURCES = 1 << 27
    PHOTOMETRY_FAILED = 1 << 28
    FIT_FAILED = 1 << 29
    UNKNOWN_RETARDER = 1 << 30
    ILL_CONDITIONED = 1 << 31


FATAL_BITS = (
    FailFlag.HEADER_UNREADABLE
    | FailFlag.PIXELS_UNREADABLE
    | FailFlag.CALIB_SETUP_FAILED
    | FailFlag.WRITE_FAILED
    | FailFlag.REDUCTION_EXCEPTION
    | FailFlag.INVALID_INPUT
)
DEGRADED_BITS = (
    FailFlag.NO_BIAS | FailFlag.NO_DARK | FailFlag.NO_FLAT | FailFlag.NO_MASK | FailFlag.NO_GAIN
)
WARNING_BITS = FailFlag.OVERSCAN_FAILED | FailFlag.COSMICS_SKIPPED | FailFlag.WEIGHT_FAILED
INFO_BITS = FailFlag.CALIB_BORROWED
ASTROMETRY_BITS = FailFlag.ASTROM_FAILED | FailFlag.ASTROM_ERROR
PHOTOMETRY_BITS = (
    FailFlag.PHOT_FAILED | FailFlag.FEW_SOURCES | FailFlag.ZP_FAILED | FailFlag.PSF_FAILED
)
POLARIMETRY_BITS = (
    FailFlag.NO_OFFSET
    | FailFlag.TOO_FEW_PAIRS
    | FailFlag.TOO_FEW_POSITIONS
    | FailFlag.NO_SOURCES
    | FailFlag.PHOTOMETRY_FAILED
    | FailFlag.FIT_FAILED
    | FailFlag.UNKNOWN_RETARDER
    | FailFlag.ILL_CONDITIONED
)

#: The manifest's ``failflag_bits``: bit number (a string, as JSON keys are) -> name.
FAILFLAG_BITS: dict[str, str] = {
    str(flag.value.bit_length() - 1): str(flag.name) for flag in FailFlag
}


def status_from_flags(flags: int) -> str:
    """``"ok"``, ``"degraded"`` or ``"failed"`` for a ``FAILFLAG`` value."""
    value = int(flags)
    if value & int(FATAL_BITS):
        return "failed"
    if value & int(DEGRADED_BITS):
        return "degraded"
    return "ok"


def flag_names(flags: int) -> list[str]:
    """Names of the set bits, lowest first; a bit without a name here is ``BIT<n>``."""
    value = int(flags)
    return [
        FAILFLAG_BITS.get(str(bit), f"BIT{bit}")
        for bit in range(value.bit_length())
        if value >> bit & 1
    ]
