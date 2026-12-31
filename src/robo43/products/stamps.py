"""PNG quick-view stamps of a delivered science product (``docs/CONTRACT_lnapgdb.md`` §1.1).

Made from the delivered ``_proc.fits.fz`` itself, so they show the archived pixels: the image
only, 8-bit greyscale, north up and east left (flips and 90-degree turns, no resampling) when
the astrometry is solved.  Equal input gives equal bytes.
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS, FITSFixedWarning
from PIL import Image, PngImagePlugin

from robo43.products.dq import DQ
from robo43.provenance import sha256_file

__all__ = ["STAMP_SIZES", "STRETCH", "stamp_paths", "stamp_uuid", "write_stamps"]

#: Longest side, in pixels, of each stamp; a smaller frame is not enlarged.
STAMP_SIZES: dict[str, int] = {"thumb": 256, "preview": 1024}
#: Levels in units of the clipped sky sigma of the downsampled image, and the white percentile.
_BLACK, _WHITE_MIN, _SOFT, _PERCENTILE = 1.0, 20.0, 2.0, 99.8
STRETCH = "asinh sky-1sigma..max(p99.8,sky+20sigma), soft 2sigma"
#: DQ bits shown as sky.
_NO_VALUE = int(DQ.NO_DATA | DQ.BAD_COLUMN)
_TEXT_CARDS = ("PRODUUID", "PIPENAME", "PIPEVER", "PIPEGIT", "PIPETAG")

#: ``(transpose, step_x, step_y)``: which array axis is shown to the right, and the directions.
_Turn = tuple[bool, int, int]
#: The stored array with row 0 at the bottom, as FITS viewers show it.
_NATIVE: _Turn = (False, 1, 1)


def stamp_paths(product: Path) -> dict[str, Path]:
    """The stamps beside ``product`` (``<raw stem>_proc.fits.fz``, or ``.fits`` uncompressed)."""
    name = product.name
    stem = name.removesuffix(".fz").removesuffix(".fits")
    return {name: product.with_name(f"{stem}_{name}.png") for name in STAMP_SIZES}


def stamp_uuid(path: Path) -> str | None:
    """``PRODUUID`` of the product a stamp shows; None when it cannot be told."""
    try:
        with Image.open(path) as image:
            return image.text.get("PRODUUID")
    except Exception:  # damaged or not a PNG: the caller treats it as unknown
        return None


def _north_up(header: fits.Header) -> _Turn | None:
    """The flips and turns bringing a solved frame north up, east left; None: leave native."""
    if header.get("ASTRSOLV") is not True:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header).celestial
    if wcs.naxis != 2:
        return None
    # Rows: the change of (east, north) per pixel step in x and in y.
    matrix = wcs.pixel_scale_matrix[[wcs.wcs.lng, wcs.wcs.lat]]
    if not np.isfinite(matrix).all() or np.linalg.det(matrix) == 0:
        return None
    inverse = np.linalg.inv(matrix)
    east, north = (inverse / np.linalg.norm(inverse, axis=0)).T  # as (x, y) pixel directions

    def score(turn: _Turn) -> float:
        transpose, step_x, step_y = turn
        right, up = (1, 0) if transpose else (0, 1)
        return step_y * north[up] - step_x * east[right]

    # Ties (a turn of exactly 45 degrees) go to the first candidate, the native one.
    return max(itertools.product((False, True), (1, -1), (1, -1)), key=score)


def _turn(image: np.ndarray, turn: _Turn) -> np.ndarray:
    """``image`` (FITS row order) as PNG rows, top first."""
    transpose, step_x, step_y = turn
    if transpose:
        image = image.T
    return image[::-step_y, ::step_x]


def _block_mean(data: np.ndarray, dq: np.ndarray | None, factor: int) -> np.ndarray:
    """Mean of the valid pixels of each ``factor`` x ``factor`` block (NaN: none).

    The last block of a row or column may be partial.  One row of blocks is in float64 at a time.
    """
    ny, nx = data.shape
    columns = np.arange(0, nx, factor)
    out = np.empty((len(range(0, ny, factor)), len(columns)), dtype=np.float32)
    for row, first in enumerate(range(0, ny, factor)):
        strip = np.array(data[first : first + factor], dtype=np.float64)
        valid = np.isfinite(strip)
        if dq is not None:
            valid &= (dq[first : first + factor] & _NO_VALUE) == 0
        strip[~valid] = 0.0
        total = np.add.reduceat(strip.sum(axis=0), columns)
        count = np.add.reduceat(valid.sum(axis=0), columns)
        out[row] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out


def _stretch(image: np.ndarray) -> np.ndarray:
    """8-bit asinh stretch of ``image``; NaN is shown at the sky level."""
    values = image[np.isfinite(image)].astype(np.float64)
    if values.size == 0:
        msg = "no valid pixel"
        raise ValueError(msg)
    _, sky, sigma = sigma_clipped_stats(values, sigma=3.0, maxiters=5)
    sigma = float(sigma) if sigma > 0 else 1.0
    black = sky - _BLACK * sigma
    white = max(np.percentile(values, _PERCENTILE), sky + _WHITE_MIN * sigma)
    soft = _SOFT * sigma
    filled = np.where(np.isfinite(image), image, sky).astype(np.float64)
    scaled = np.arcsinh((np.clip(filled, black, white) - black) / soft)
    scaled /= np.arcsinh((white - black) / soft)
    return np.rint(255.0 * scaled).astype(np.uint8)


def write_stamps(product: Path) -> dict[str, Any]:
    """Write both stamps of the delivered ``product``; return its manifest ``stamps`` record."""
    with fits.open(product, memmap=False) as hdul:
        header = hdul["SCI"].header
        data = hdul["SCI"].data
        dq = hdul["DQ"].data if "DQ" in hdul else None
        turn = _north_up(header)
        orientation = "native" if turn is None else "north-up"
        info = PngImagePlugin.PngInfo()
        for key in _TEXT_CARDS:
            if key in header:
                info.add_text(key, str(header[key]))
        info.add_text("STRETCH", STRETCH)
        info.add_text("ORIENTATION", orientation)
        images = {}
        for name, size in STAMP_SIZES.items():
            factor = max(1, -(-max(data.shape) // size))
            small = _stretch(_block_mean(data, dq, factor))
            images[name] = np.ascontiguousarray(_turn(small, turn or _NATIVE))

    record: dict[str, Any] = {}
    paths = stamp_paths(product)
    for name, pixels in images.items():
        path = paths[name]
        partial = path.with_name(f".{path.name}.partial")
        try:
            Image.fromarray(pixels).save(partial, format="PNG", pnginfo=info, compress_level=6)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        height, width = pixels.shape
        record[name] = {
            "path": str(path), "sha256": sha256_file(path), "width": width, "height": height,
        }
    record.update(stretch=STRETCH, orientation=orientation)
    return record
