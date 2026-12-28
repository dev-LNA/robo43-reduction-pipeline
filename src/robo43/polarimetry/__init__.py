"""Dual-beam imaging polarimetry (Cam1 + IAGPOL, SPARC4).

Method: frames taken at successive waveplate positions are grouped into sequences
(:mod:`~robo43.polarimetry.sequences`); the displacement between the two images
the analyser makes of every star is measured and the images are paired
(:mod:`~robo43.polarimetry.beams`); both beams are measured in several apertures
on every frame (:mod:`~robo43.polarimetry.photometry`); Q and U (and V with a
quarter-wave plate) are fitted by least squares to the normalised flux difference
(:mod:`~robo43.polarimetry.stokes`); one FITS product is written per sequence
(:mod:`~robo43.polarimetry.product`).

References (from memory of the IAGPOL literature; VERIFY them before citing):

* Magalhaes, Benedetti & Roland 1984, PASP 96, 383
* Magalhaes et al. 1996, ASP Conf. Ser. 97, 118
* Pereyra 2000, PhD thesis, IAG-USP
* Rodrigues, Cieslinski & Steiner 1998, A&A 335, 979
"""

from __future__ import annotations

from robo43.polarimetry.beams import BeamOffset, measure_beam_offset, pair_beams
from robo43.polarimetry.flags import SequenceFail, SourceFlag
from robo43.polarimetry.photometry import BeamPhotometry, FrameShift, frame_shift, measure_beams
from robo43.polarimetry.product import (
    SequenceProduct,
    read_sequence_product,
    write_sequence_product,
)
from robo43.polarimetry.sequences import (
    PolFrame,
    RejectedGroup,
    Sequence,
    complete_cycles,
    group_cam1,
    group_sparc4,
    pol_frame_from_header,
)
from robo43.polarimetry.stokes import (
    Polarization,
    StokesFit,
    best_aperture,
    fit_half_wave,
    fit_quarter_wave,
    polarization,
)

__all__ = [
    "BeamOffset",
    "BeamPhotometry",
    "FrameShift",
    "PolFrame",
    "Polarization",
    "RejectedGroup",
    "Sequence",
    "SequenceFail",
    "SequenceProduct",
    "SourceFlag",
    "StokesFit",
    "best_aperture",
    "complete_cycles",
    "fit_half_wave",
    "fit_quarter_wave",
    "frame_shift",
    "group_cam1",
    "group_sparc4",
    "measure_beam_offset",
    "measure_beams",
    "pair_beams",
    "pol_frame_from_header",
    "polarization",
    "read_sequence_product",
    "write_sequence_product",
]
