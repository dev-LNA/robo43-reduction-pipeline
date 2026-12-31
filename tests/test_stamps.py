"""PNG quick-view stamps (:mod:`robo43.products.stamps`); synthetic frames only."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from robo43.products import stamps
from robo43.products.delivery import compress_product
from robo43.products.dq import DQ
from robo43.provenance import sha256_file
from tests.fixtures.synthetic_proc import make_wcs, noisy_frame, write_proc

ARCSEC = 1.0 / 3600.0


def _header(cd, *, solved: bool = True, ctype=("RA---TAN", "DEC--TAN")) -> fits.Header:
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = header["NAXIS2"] = 21
    header["CTYPE1"], header["CTYPE2"] = ctype
    header["CRVAL1"], header["CRVAL2"] = 150.0, -10.0
    header["CRPIX1"] = header["CRPIX2"] = 11.0
    for (i, j), value in np.ndenumerate(np.asarray(cd, dtype=float)):
        header[f"CD{i + 1}_{j + 1}"] = value * ARCSEC
    header["ASTRSOLV"] = solved
    return header


@pytest.mark.parametrize(
    ("cd", "turn"),
    [
        # rows (east, north) per step in (x, y) -> (transpose, step_x, step_y)
        ([[-1, 0], [0, 1]], (False, 1, 1)),
        ([[1, 0], [0, 1]], (False, -1, 1)),
        ([[-1, 0], [0, -1]], (False, 1, -1)),
        ([[1, 0], [0, -1]], (False, -1, -1)),
        ([[0, -1], [1, 0]], (True, 1, 1)),
        ([[0, 1], [1, 0]], (True, -1, 1)),
        ([[0, -1], [-1, 0]], (True, 1, -1)),
        ([[0, 1], [-1, 0]], (True, -1, -1)),
    ],
)
def test_north_is_up_and_east_left_for_every_cd_orientation(cd, turn):
    header = _header(cd)
    assert stamps._north_up(header) == turn
    # A pixel marked north of the centre lands above it, one marked east to the left of it.
    image = np.zeros((21, 21))
    east, north = np.linalg.inv(np.asarray(cd, dtype=float)).T
    for value, (dx, dy) in ((1.0, north), (2.0, east)):
        image[10 + round(5 * dy), 10 + round(5 * dx)] = value
    shown = stamps._turn(image, turn)
    assert shown[5, 10] == 1.0 and shown[10, 5] == 2.0


def test_orientation_takes_the_nearest_turn_and_reads_the_axis_types():
    angle = np.radians(20.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert stamps._north_up(_header(rotation @ np.diag([-1.0, 1.0]))) == (False, 1, 1)
    # Declination on the first FITS axis: the rows of the CD matrix are the other way round.
    swapped = _header([[1, 0], [0, -1]], ctype=("DEC--TAN", "RA---TAN"))
    swapped["CRVAL1"], swapped["CRVAL2"] = -10.0, 150.0
    assert stamps._north_up(swapped) == (True, 1, 1)


def test_an_unsolved_frame_keeps_its_native_orientation():
    assert stamps._north_up(_header([[1, 0], [0, 1]], solved=False)) is None
    bare = fits.Header()
    bare["ASTRSOLV"] = True  # no celestial axes
    bare["NAXIS"] = 2
    assert stamps._north_up(bare) is None
    image = np.arange(6).reshape(2, 3)
    assert np.array_equal(stamps._turn(image, stamps._NATIVE), image[::-1])


def test_block_mean_leaves_out_pixels_without_data():
    data = np.arange(30, dtype=np.float32).reshape(5, 6)
    data[0, 0] = np.nan
    data[0, 1] = np.inf
    data[2:4, 0:2] = 1000.0
    dq = np.zeros(data.shape, dtype=np.int32)
    dq[2:4, 0:2] = DQ.BAD_COLUMN
    dq[0, 2] = DQ.NO_DATA
    dq[0, 3] = DQ.SATURATED  # still shown
    out = stamps._block_mean(data, dq, 2)
    assert out.shape == (3, 3) and out.dtype == np.float32
    assert out[0, 0] == pytest.approx((6 + 7) / 2)
    assert out[0, 1] == pytest.approx((3 + 8 + 9) / 3)
    assert np.isnan(out[1, 0])  # nothing valid in the block
    assert out[2, 2] == pytest.approx((28 + 29) / 2)  # partial block
    assert np.array_equal(stamps._block_mean(data, None, 1)[1:], data[1:])


def test_stretch_shows_the_sky_dark_and_pixels_without_data_as_sky():
    image = noisy_frame(2, shape=(100, 120), sky=500.0, noise=10.0).astype(np.float32)
    image[5, :] = np.nan
    image[50:60, 50:60] = 1.0e5
    out = stamps._stretch(image)
    assert out.dtype == np.uint8 and out[55, 55] == 255
    sky = np.median(out)
    assert 10 < sky < 80 and np.all(out[5] == out[5, 0]) and abs(int(out[5, 0]) - int(sky)) <= 3
    assert stamps._stretch(np.full((4, 4), 7.0)).std() == 0
    with pytest.raises(ValueError, match="no valid pixel"):
        stamps._stretch(np.full((4, 4), np.nan))


def _product(tmp_path, shape=(600, 1300), **kwargs):
    staged = write_proc(
        tmp_path / "a_proc.fits",
        noisy_frame(1, [(100.0, 100.0, 5000.0)], shape=shape),
        wcs=make_wcs(shape),
        extra={"PRODUUID": "u-1", "PIPENAME": "robo43", "PIPEVER": "1.0.0", "PIPEGIT": "abc"},
        **kwargs,
    )
    product = tmp_path / "a_proc.fits.fz"
    compress_product(staged, product)
    return product


def test_stamps_have_the_two_sizes_their_cards_and_equal_bytes(tmp_path):
    product = _product(tmp_path)
    record = stamps.write_stamps(product)
    paths = stamps.stamp_paths(product)
    assert [p.name for p in paths.values()] == ["a_proc_thumb.png", "a_proc_preview.png"]
    sizes = {"thumb": (217, 100), "preview": (650, 300)}  # factors 6 and 2
    for name, path in paths.items():
        factor = {"thumb": 6, "preview": 2}[name]
        entry = record[name]
        assert entry == {
            "path": str(path), "sha256": sha256_file(path),
            "width": sizes[name][0], "height": sizes[name][1],
        }
        with Image.open(path) as image:
            assert image.mode == "L" and image.size == sizes[name]
            assert image.text == {
                "PRODUUID": "u-1", "PIPENAME": "robo43", "PIPEVER": "1.0.0", "PIPEGIT": "abc",
                "STRETCH": stamps.STRETCH, "ORIENTATION": "north-up",
            }
            # The star at (100, 100), counted from the bottom: north up.
            pixels = np.asarray(image)
            row, column = np.unravel_index(np.argmax(pixels), pixels.shape)
            assert (column, sizes[name][1] - 1 - row) == pytest.approx(
                (100 / factor, 100 / factor), abs=1.5
            )
        assert stamps.stamp_uuid(path) == "u-1"
    assert record["orientation"] == "north-up" and record["stretch"] == stamps.STRETCH
    first = [p.read_bytes() for p in paths.values()]
    for path in paths.values():
        assert b"tIME" not in path.read_bytes()
        path.unlink()
    assert stamps.write_stamps(product) == record
    assert [p.read_bytes() for p in paths.values()] == first
    assert not list(tmp_path.glob("*.partial"))


def test_a_small_unsolved_frame_is_neither_enlarged_nor_turned(tmp_path):
    record = stamps.write_stamps(_product(tmp_path, shape=(40, 60), solved=False))
    assert record["orientation"] == "native"
    for name in stamps.STAMP_SIZES:
        assert (record[name]["width"], record[name]["height"]) == (60, 40)
        with Image.open(record[name]["path"]) as image:
            assert image.text["ORIENTATION"] == "native" and "PIPETAG" not in image.text


def test_an_unreadable_stamp_has_no_uuid(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"not a png")
    assert stamps.stamp_uuid(path) is None
    assert stamps.stamp_uuid(tmp_path / "absent.png") is None


def test_stamp_names_drop_the_fits_suffix(tmp_path):
    for name in ("a_proc.fits.fz", "a_proc.fits"):
        paths = stamps.stamp_paths(tmp_path / name)
        assert {p.name for p in paths.values()} == {"a_proc_thumb.png", "a_proc_preview.png"}
