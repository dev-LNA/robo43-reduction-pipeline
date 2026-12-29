"""The lossless fz form of a calibration master, as the archive keeps it.

The stages work on ``calib/<name>.fits``.  With delivery on, each master also gets
``<name>.<sha8>.fits.fz`` beside it, named by its own content and never rewritten: products
record that file's name and sha256, and delivery copies it byte for byte.  The two are paired
by their modification time, so a master written again gets a new form.
"""

from __future__ import annotations

import functools
import glob
import gzip
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.io.fits.hdu.compressed import _codecs as fz_codecs

from robo43.exceptions import CalibrationError
from robo43.provenance import sha256_file

__all__ = [
    "fixed_gzip_time",
    "plain_header",
    "seal",
    "sealed_form",
    "stamp_checksums",
    "unseal",
    "working_name",
]

_SEALED = re.compile(r"\.[0-9a-f]{8}\.fits\.fz$")
_DATASUM_COMMENT = "data unit checksum"
_CHECKSUM_COMMENT = "HDU checksum"
_CHECKSUM_CARDS = ("CHECKSUM", "DATASUM", "ZHECKSUM", "ZDATASUM")


@contextmanager
def fixed_gzip_time() -> Iterator[None]:
    """Gzipped tiles record the time, unless it is fixed: equal input must give equal bytes."""
    original = fz_codecs.gzip_compress
    fz_codecs.gzip_compress = functools.partial(gzip.compress, mtime=0)
    try:
        yield
    finally:
        fz_codecs.gzip_compress = original


def stamp_checksums(path: Path) -> None:
    """Fresh ``CHECKSUM``/``DATASUM`` on every HDU as stored (compressed ones included)."""
    with fits.open(path, mode="update", disable_image_compression=True) as hdul:
        for hdu in hdul:
            hdu.add_datasum(when=_DATASUM_COMMENT)
            hdu.add_checksum(when=_CHECKSUM_COMMENT, override_datasum=True)
    with path.open("rb+") as handle:
        os.fsync(handle.fileno())


def plain_header(hdu: Any) -> fits.Header:
    """A copy of the header of ``hdu`` without its checksum cards."""
    header = hdu.header.copy()
    for key in _CHECKSUM_CARDS:
        header.remove(key, ignore_missing=True)
    return header


def working_name(name: str) -> str:
    """``mask.1a2b3c4d.fits.fz`` -> ``mask.fits``; any other name unchanged."""
    return _SEALED.sub(".fits", name)


def sealed_form(path: str | os.PathLike[str]) -> Path:
    """The fz form paired with the master at ``path``, else ``path`` itself."""
    path = Path(path)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return path
    for candidate in path.parent.glob(f"{glob.escape(path.stem)}.????????.fits.fz"):
        if _SEALED.search(candidate.name) and candidate.stat().st_mtime_ns == mtime:
            return candidate
    return path


def _pack(hdu: Any) -> Any:
    header = plain_header(hdu)
    if isinstance(hdu, fits.BinTableHDU):
        return fits.BinTableHDU(data=hdu.data, header=header)  # tables stay as they are
    if hdu.data is None:
        return fits.ImageHDU(header=header)
    options: dict[str, Any] = {"compression_type": "RICE_1"}
    if hdu.data.dtype.kind == "f":
        # RICE would quantise floats; GZIP_2 without quantisation is lossless.
        options = {"compression_type": "GZIP_2", "quantize_level": 0}
    if "EXTNAME" in header:
        options["name"] = header["EXTNAME"]
    return fits.CompImageHDU(data=hdu.data, header=header, **options)


def _bits(data: np.ndarray) -> tuple[str, int, tuple[int, ...], bytes]:
    """Type, shape and values of ``data`` in native byte order (tiles unpack that way)."""
    data = np.asarray(data)
    native = data.astype(data.dtype.newbyteorder("="), copy=False)
    return data.dtype.kind, data.dtype.itemsize, data.shape, native.tobytes()


def _verify_lossless(path: Path, packed: Path) -> None:
    with fits.open(path) as original, fits.open(packed) as copy:
        first = 1 if original[0].data is None else 0
        same = len(copy) == len(original) + 1 - first
        for index in range(first, len(original)):
            if not same:
                break
            a, b = original[index].data, copy[index + 1 - first].data
            empty = a is None or b is None
            same = (a is None and b is None) if empty else _bits(a) == _bits(b)
    if not same:
        msg = f"{packed} does not read back as {path}"
        raise CalibrationError(msg)


def seal(path: str | os.PathLike[str]) -> Path:
    """The fz form of the master at ``path``, written when there is none; verified lossless."""
    path = Path(path)
    existing = sealed_form(path)
    if existing != path:
        return existing
    partial = path.with_name(f".{path.name}.sealing")
    try:
        with fits.open(path) as hdul:
            if hdul[0].data is None:
                out: list[Any] = [fits.PrimaryHDU(header=plain_header(hdul[0]))]
                out += [_pack(hdu) for hdu in hdul[1:]]
            else:
                # An empty primary; the packed header keeps SIMPLE (ZSIMPLE) for unseal().
                out = [fits.PrimaryHDU(), *(_pack(hdu) for hdu in hdul)]
            with fixed_gzip_time():
                fits.HDUList(out).writeto(partial, overwrite=True, checksum=False)
        stamp_checksums(partial)
        _verify_lossless(path, partial)
        sealed = path.with_name(f"{path.stem}.{sha256_file(partial)[:8]}.fits.fz")
        partial.replace(sealed)
    finally:
        partial.unlink(missing_ok=True)
    mtime = path.stat().st_mtime_ns
    os.utime(sealed, ns=(mtime, mtime))
    return sealed


def unseal(sealed: str | os.PathLike[str], target: str | os.PathLike[str]) -> Path:
    """Write the working ``.fits`` of the fz form ``sealed`` at ``target``, paired with it."""
    sealed, target = Path(sealed), Path(target)
    partial = target.with_name(f".{target.name}.partial")
    try:
        with fits.open(sealed) as hdul:
            had_data = len(hdul) > 1 and "SIMPLE" in hdul[1].header
            out: list[Any] = [] if had_data else [fits.PrimaryHDU(header=plain_header(hdul[0]))]
            for index, hdu in enumerate(hdul[1:], start=1):
                cls = fits.PrimaryHDU if had_data and index == 1 else fits.ImageHDU
                if isinstance(hdu, fits.BinTableHDU) and not isinstance(hdu, fits.CompImageHDU):
                    cls = fits.BinTableHDU
                out.append(cls(data=hdu.data, header=plain_header(hdu)))
            fits.HDUList(out).writeto(partial, overwrite=True, checksum=True)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    mtime = sealed.stat().st_mtime_ns
    os.utime(target, ns=(mtime, mtime))
    return target
