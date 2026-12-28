"""Bit flags of the polarimetry products.

The values are written to FITS files and database columns, so they are fixed:
add new bits at the end and never renumber.
"""

from __future__ import annotations

import enum

__all__ = ["SequenceFail", "SourceFlag"]


class SourceFlag(enum.IntFlag):
    """Per-source (per beam pair) flags, the ``flags`` column of POLSRC/POLAPER."""

    GOOD = 0
    #: A saturated pixel lies inside the aperture of one of the beams.
    SATURATED = 1 << 0
    #: The aperture of one of the beams leaves the frame.
    EDGE = 1 << 1
    #: A bad (masked or non-finite) pixel lies inside the aperture of one of the beams.
    MASKED = 1 << 2
    #: Another beam (the partner or a neighbour) is closer than two aperture radii.
    PARTNER_CONTAMINATED = 1 << 3
    #: The positions used do not contain one complete modulation cycle.
    INCOMPLETE_CYCLE = 1 << 4
    #: The scatter of the fit residuals exceeds three times the photon-noise expectation.
    POOR_FIT = 1 << 5


class SequenceFail(enum.IntFlag):
    """Per-sequence failure bits, the ``FAILFLAG`` header card of a product."""

    OK = 0
    #: No significant beam offset was found.
    NO_OFFSET = 1 << 0
    #: Fewer beam pairs than required.
    TOO_FEW_PAIRS = 1 << 1
    #: Fewer distinct waveplate positions than required.
    TOO_FEW_POSITIONS = 1 << 2
    #: Source detection found nothing on the reference frame.
    NO_SOURCES = 1 << 3
    #: The beams could not be measured.
    PHOTOMETRY_FAILED = 1 << 4
    #: No source gave a finite Stokes fit.
    FIT_FAILED = 1 << 5
    #: The retarder (half-wave or quarter-wave) is not known.
    UNKNOWN_RETARDER = 1 << 6
    #: The position set cannot separate the Stokes parameters well.
    ILL_CONDITIONED = 1 << 7
