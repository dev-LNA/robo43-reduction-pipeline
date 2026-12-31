"""The per-sequence polarimetry product: a multi-extension FITS file.

Layout: an empty primary HDU whose header describes the sequence, then the binary
tables ``POLSRC`` (one row per beam pair at its best aperture), ``POLAPER`` (pair
x aperture), ``POLFRAME`` (one row per input frame) and ``POLPOS`` (pair x
aperture x measured frame: the beam fluxes the Stokes fit used).  Pixel
coordinates are 0-based; Stokes parameters and P are fractions, not percent.
Fluxes are in the unit of the input frames, card ``FLUXUNIT``: electrons
(``TUNIT`` ``ct``, because FITS has no electron unit) or ``adu``.  The formulas
that recompute ``q``, ``u``, ``p`` and ``theta`` from ``POLPOS`` and the header
are in ``docs/CONTRACT_lnapgdb.md`` section 5b.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Column, Table

from robo43.io.fits_io import write_fits
from robo43.polarimetry.flags import SequenceFail
from robo43.products.catalog import flux_tunit
from robo43.provenance import identity_cards

__all__ = [
    "APERTURE_COLUMNS",
    "FRAME_COLUMNS",
    "POSITION_COLUMNS",
    "SOURCE_COLUMNS",
    "SequenceProduct",
    "read_sequence_product",
    "write_sequence_product",
]

#: ``TUNIT`` of electron fluxes, total and per pixel, as in the catalogues.
_CT = flux_tunit("electron")
_CT_PIX = f"{_CT}/pix"

_STOKES = (
    ("q", "f8", None), ("u", "f8", None), ("v", "f8", None),
    ("sigma_q", "f8", None), ("sigma_u", "f8", None), ("sigma_v", "f8", None),
    ("p", "f8", None), ("p_err", "f8", None), ("p_debiased", "f8", None),
    ("theta", "f8", "deg"), ("theta_err", "f8", "deg"),
    ("k", "f8", None), ("n_pos", "i4", None),
    ("sigma_fit", "f8", None), ("sigma_photon", "f8", None), ("sigma_z_photon", "f8", None),
    ("flux_e", "f8", _CT), ("flux_o", "f8", _CT),  # electrons; FITS has no unit for them
    ("snr", "f8", None), ("flags", "i4", None),
)

#: (name, dtype, unit) of the columns every product has; extra columns are kept.
SOURCE_COLUMNS = (
    ("id", "i4", None),
    ("x_lower", "f8", "pix"), ("y_lower", "f8", "pix"),
    ("x_upper", "f8", "pix"), ("y_upper", "f8", "pix"),
    ("ra", "f8", "deg"), ("dec", "f8", "deg"),
    ("aper_px", "f8", "pix"),
    *_STOKES,
    ("r_centre", "f8", None), ("target", "bool", None),
)
APERTURE_COLUMNS = (("id", "i4", None), ("aper_px", "f8", "pix"), *_STOKES)
FRAME_COLUMNS = (
    ("position", "i4", None),
    ("psi", "f8", "deg"),
    ("dx", "f8", "pix"),
    ("dy", "f8", "pix"),
    ("raw_name", "U", None),
    ("product_path", "U", None),
    ("rawfile", "U", None),
    ("product_uuid", "U", None),
    ("exptime", "f8", "s"),
)
#: One row per pair x aperture x measured frame; ``frame`` is the 0-based row of POLFRAME.
#: ``e`` / ``o`` follow the ``EBEAM`` card; errors are 1 sigma, sky is per pixel.
POSITION_COLUMNS = (
    ("id", "i4", None),
    ("aper_px", "f8", "pix"),
    ("frame", "i4", None),
    ("position", "i4", None),
    ("psi", "f8", "deg"),
    ("flux_e", "f8", _CT), ("err_e", "f8", _CT),
    ("flux_o", "f8", _CT), ("err_o", "f8", _CT),
    ("z", "f8", None),
    ("in_k", "bool", None),
    ("flags", "i4", None),
    ("sky_e", "f4", _CT_PIX), ("sky_o", "f4", _CT_PIX),
)

_HEADER_KEYS = (
    "INSTRUME", "NIGHT", "OBJECT", "FILTER", "CHANNEL", "RETARDER", "NPOS", "POSLIST",
    "BEAMDX", "BEAMDY", "BEAMSCAT", "NPAIRS", "THETA0", "POLSIGN", "QINST", "UINST",
    "KMIN", "KMAX", "PIPENAME", "PIPEMODE", "PIPEVER", "PIPEGIT", "PIPECFG", "POLCFG",
    "STATUS", "FAILFLAG",
)

#: Count units of the schemas and what they become for inputs left in ADU.
_ADU_UNITS = {_CT: "adu", _CT_PIX: "adu/pix"}


@dataclass
class SequenceProduct:
    """A product read back from disk."""

    meta: dict[str, Any]
    sources: Table
    apertures: Table
    frames: Table
    positions: Table


def _ascii(value: Any) -> str:
    return str(value).encode("ascii", "replace").decode("ascii")


def _table(
    data: Any,
    schema: tuple[tuple[str, str, str | None], ...],
    name: str,
    flux_unit: str | None = None,
) -> Table:
    """Coerce a Table, mapping of columns or list of row dicts to the schema."""
    if data is None:
        given = Table()
    elif isinstance(data, Table):
        given = data
    elif isinstance(data, Mapping):
        given = Table(dict(data))
    else:
        rows = list(data)
        names = list(dict.fromkeys(key for row in rows for key in row))
        given = Table({key: [row.get(key) for row in rows] for key in names})
    n = len(given)
    out = Table()
    for column, dtype, unit in schema:
        if column in given.colnames:
            values = given[column]
        elif column in ("id", "position") and n:
            msg = f"{name} needs a {column!r} column"
            raise ValueError(msg)
        else:
            values = [None] * n
        values = list(values)
        if dtype == "U":
            text = ["" if v is None or v is np.ma.masked else _ascii(v) for v in values]
            out[column] = np.array(text) if n else np.empty(0, "U1")
            continue
        missing = np.nan if dtype.startswith("f") else 0
        filled = [missing if v is None or v is np.ma.masked else v for v in values]
        if flux_unit == "adu":
            unit = _ADU_UNITS.get(unit, unit)
        out[column] = Column(np.array(filled, dtype=dtype), unit=unit)
    known = {column for column, _, _ in schema}
    for column in given.colnames:
        if column not in known:
            out[column] = _extra(given[column])
    return out


def _extra(column: Column) -> Any:
    """Make an extra column of mixed or missing values writable to FITS."""
    if column.dtype != object:
        return column
    values = list(column)
    present = [v for v in values if v is not None]
    if all(isinstance(v, (bool, int, float, np.number)) for v in present):
        return np.array([np.nan if v is None else v for v in values], dtype="f8")
    return np.array(["" if v is None else _ascii(v) for v in values])


def _card_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _ascii(value)


def _primary_header(meta: Mapping[str, Any]) -> fits.Header:
    cards = {str(key).upper(): value for key, value in meta.items()}
    if "POSITIONS" in cards:
        cards["POSLIST"] = cards.pop("POSITIONS")  # FITS keywords have 8 characters
    for key, value, _comment in identity_cards("polarimetry"):
        cards.setdefault(key, value)
    cards["FAILFLAG"] = int(cards.get("FAILFLAG", SequenceFail.OK))
    cards.setdefault("STATUS", "FAILED" if cards["FAILFLAG"] else "OK")
    header = fits.Header()
    ordered = [k for k in _HEADER_KEYS if k in cards]
    ordered += [k for k in cards if k not in _HEADER_KEYS]
    for key in ordered:
        value = _card_value(cards[key])
        if value is not None:
            header[key] = value
    return header


def write_sequence_product(
    path: str | os.PathLike[str],
    *,
    meta: Mapping[str, Any],
    sources: Any,
    apertures: Any,
    frames: Any,
    positions: Any = None,
    overwrite: bool = False,
) -> Path:
    """Write one sequence product atomically and return its path.

    ``meta`` maps header keywords (``INSTRUME``, ``NIGHT``, ...; ``POSITIONS`` is
    stored as ``POSLIST``) to values; ``None`` and non-finite values are omitted.
    ``PIPENAME``, ``PIPEMODE``, ``PIPEVER``, ``PIPEGIT``, ``FAILFLAG`` and
    ``STATUS`` are filled in when absent.  The four tables may be astropy tables,
    mappings of columns or lists of row dicts; missing columns are filled with NaN
    (floats), 0 or ''.
    """
    hdus: list[Any] = [fits.PrimaryHDU(header=_primary_header(meta))]
    for name, data, schema in (
        ("POLSRC", sources, SOURCE_COLUMNS),
        ("POLAPER", apertures, APERTURE_COLUMNS),
        ("POLFRAME", frames, FRAME_COLUMNS),
        ("POLPOS", positions, POSITION_COLUMNS),
    ):
        hdu = fits.table_to_hdu(_table(data, schema, name, meta.get("FLUXUNIT")))
        hdu.name = name
        if meta.get("FLUXUNIT") != "adu":
            # astropy spells the unit "count"; the contract and the catalogues write "ct".
            # Set on the column: a header-only TUNIT is overwritten when the file is written.
            for column, _, unit in schema:
                if unit in (_CT, _CT_PIX):
                    hdu.columns.change_unit(column, unit)
        hdus.append(hdu)
    return write_fits(path, hdus, overwrite=overwrite)


def read_sequence_product(path: str | os.PathLike[str]) -> SequenceProduct:
    """Read a product written by :func:`write_sequence_product`."""
    skip = {"SIMPLE", "BITPIX", "NAXIS", "EXTEND", "CHECKSUM", "DATASUM", "COMMENT", "HISTORY"}
    with fits.open(path) as hdul:
        meta = {k: v for k, v in hdul[0].header.items() if k and k not in skip}
        names = [n for n in ("POLSRC", "POLAPER", "POLFRAME", "POLPOS") if n in hdul]
    tables = {
        name: Table.read(
            path, hdu=name, format="fits", character_as_bytes=False, mask_invalid=False
        )
        for name in names
    }
    positions = tables.get("POLPOS")
    if positions is None:  # written before the per-position table
        positions = _table(None, POSITION_COLUMNS, "POLPOS")
    return SequenceProduct(
        meta, tables["POLSRC"], tables["POLAPER"], tables["POLFRAME"], positions
    )
