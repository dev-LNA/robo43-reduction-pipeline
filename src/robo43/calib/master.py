"""Shared ``MasterFrame`` container for combined calibration frames.

Every master calibration frame (bias, dark, dark-current map, flat) is
assembled into a :class:`MasterFrame` before being written to disk, so the
FITS layout (SCI + optional VAR/WEIGHT/DQ extensions) is defined in exactly
one place.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from robo43.exceptions import CalibrationError
from robo43.io.fits_io import raw_file_name, write_fits
from robo43.io.meta import FrameMeta
from robo43.products.dq import DQ_DTYPE
from robo43.products.versioning import master_uuid, new_uuid, superseded_root, write_versioned
from robo43.provenance import identity_cards

logger = logging.getLogger(__name__)

__all__ = ["MasterFrame", "input_cards"]


def input_cards(
    accepted: Sequence[FrameMeta], rejected: Sequence[FrameMeta] = ()
) -> list[tuple[str, Any, str]]:
    """Header cards naming the raw frames behind a master.

    ``IMCMBnnn`` (IRAF convention) is the basename of each frame combined, ``IMREJnnn`` that of
    each frame left out.  Where a raw header's ``FILENAME`` differs from the basename,
    ``ORCMBnnn`` / ``ORREJnnn`` carry it for the manifest.  No comment, so a long file name is
    never truncated.
    """
    cards: list[tuple[str, Any, str]] = []
    for prefix, original, metas in (("IMCMB", "ORCMB", accepted), ("IMREJ", "ORREJ", rejected)):
        for i, meta in enumerate(metas, start=1):
            name = Path(meta.path).name
            cards.append((f"{prefix}{i:03d}", name, ""))
            given = raw_file_name(meta.path)
            if given != name:
                cards.append((f"{original}{i:03d}", given, ""))
    return cards


@dataclass(slots=True)
class MasterFrame:
    """A combined master calibration frame, ready to write to disk."""

    data: np.ndarray
    variance: np.ndarray | None = None
    weight: np.ndarray | None = None
    mask: np.ndarray | None = None
    header_cards: list[tuple[str, Any, str]] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    bunit: str = "adu"
    path: Path | None = None

    def to_hdulist(self) -> fits.HDUList:
        """Assemble the SCI (+ VAR/WEIGHT/DQ) HDUList for this master frame."""
        primary = fits.PrimaryHDU(data=np.asarray(self.data, dtype=np.float32))
        primary.header["BUNIT"] = self.bunit
        for name, value, comment in self.header_cards:
            primary.header[name] = (value, comment)
        for name, value, comment in identity_cards("calibration"):
            primary.header.setdefault(name, (value, comment))
        primary.header["PRODUUID"] = (new_uuid(), "uuid4 of this master")
        for line in self.history:
            primary.header.add_history(line)

        hdus: list[fits.PrimaryHDU | fits.ImageHDU] = [primary]

        if self.variance is not None:
            var_hdu = fits.ImageHDU(
                data=np.asarray(self.variance, dtype=np.float32), name="VAR"
            )
            hdus.append(var_hdu)

        if self.weight is not None:
            weight_hdu = fits.ImageHDU(
                data=np.asarray(self.weight, dtype=np.float32), name="WEIGHT"
            )
            hdus.append(weight_hdu)

        if self.mask is not None:
            dq_hdu = fits.ImageHDU(
                data=np.asarray(self.mask).astype(np.int32), name="DQ"
            )
            hdus.append(dq_hdu)

        return fits.HDUList(hdus)

    def write(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write this master frame to ``path``, atomically.

        A master being replaced is kept under the night's ``superseded/`` directory.
        """
        path = Path(path)
        hdul = self.to_hdulist()
        if overwrite and path.is_file():
            old = master_uuid(path)
            hdul[0].header["PRODSUPR"] = (old, "replaced PRODUUID")
            written = write_versioned(
                path,
                lambda staged: write_fits(staged, hdul, overwrite=True),
                root=superseded_root(path.parent),
                uid=old,
            )
        else:
            written = write_fits(path, hdul, overwrite=overwrite)
        self.path = written
        return written

    @classmethod
    def load(cls, path: str | Path) -> MasterFrame:
        """Read a master frame previously written by :meth:`write`."""
        path = Path(path)
        try:
            with fits.open(path) as hdul:
                # Read primary HDU data
                primary = hdul[0]
                data = np.array(primary.data, dtype=np.float32)

                # Read BUNIT from header
                bunit = primary.header.get("BUNIT", "adu")

                # Read optional extensions
                variance = None
                weight = None
                mask = None

                if "VAR" in hdul:
                    variance = np.array(hdul["VAR"].data, dtype=np.float32)

                if "WEIGHT" in hdul:
                    weight = np.array(hdul["WEIGHT"].data, dtype=np.float32)

                if "DQ" in hdul:
                    mask = np.array(hdul["DQ"].data, dtype=DQ_DTYPE)

                # Construct and return the instance
                return cls(
                    data=data,
                    variance=variance,
                    weight=weight,
                    mask=mask,
                    bunit=bunit,
                    path=path,
                )
        except FileNotFoundError as e:
            msg = f"Master frame not found: {path}"
            raise CalibrationError(msg) from e
