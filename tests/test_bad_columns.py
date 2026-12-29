"""Bad columns: profile list, DQ flagging in reduce, detection and catalogue flags."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from robo43.calib.gain import GainMeasurementSet
from robo43.calib.set import CalibrationSet
from robo43.config import CalibSettings, PhotometrySettings, RuntimeSettings, Settings
from robo43.exceptions import ConfigError
from robo43.instruments.profile import resolve_profile
from robo43.io.meta import FrameMeta
from robo43.photometry.catalog import _fill_across_columns, measure_sources
from robo43.products.dq import DQ, DQ_DTYPE
from robo43.reduce.frame import reduce_frame

SHAPE = (300, 300)
SKY = 500.0
NOISE = 7.0
#: A column defective from row 0 to COLUMN_END only, and an adjacent pair.
COLUMN, PAIR, COLUMN_END = 120, (200, 201), 180
STARS = ((60.0, 60.0), (120.0, 90.0), (240.0, 240.0))  # the second sits on COLUMN
STAR_FLUX = 30000.0
STAR_FWHM = 4.0

_PROFILE_TOML = """
[instrument]
name = "test-instrument"
matches = {}
pixel_scale_arcsec = 0.5
[instrument.calib]
bad_column_shape = [64, 64]
bad_columns = [[10, 0, 40], [63, 63, 63]]
"""


def _settings() -> Settings:
    return Settings(
        photometry=PhotometrySettings(
            back_size=32,
            back_filtersize=3,
            detect_thresh=1.5,
            detect_minarea=5,
            seeing_fwhm_arcsec=2.0,
        ),
        calib=CalibSettings(cosmic_ray_rejection=False),
        runtime=RuntimeSettings(),
    )


def _frame(level: float):
    """Sky, three stars, and column defects of +/- ``level`` noise sigmas."""
    rng = np.random.default_rng(11)
    sci = rng.normal(SKY, NOISE, size=SHAPE)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    sigma = STAR_FWHM / 2.3548
    for x0, y0 in STARS:
        sci += (
            STAR_FLUX
            / (2 * np.pi * sigma**2)
            * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))
        )
    dq = np.zeros(SHAPE, dtype=DQ_DTYPE)
    for x in (COLUMN, *PAIR):
        # Alternating stretches above and below the sky, as a trap column shows.
        sign = np.where((np.arange(COLUMN_END) // 12) % 3 == 2, -1.0, 1.0)
        sci[:COLUMN_END, x] += sign * level * NOISE
        dq[:COLUMN_END, x] |= int(DQ.BAD_COLUMN)
    err = np.full(SHAPE, NOISE, dtype=np.float32)
    return sci.astype(np.float32), err, dq


def _measure(sci, err, dq):
    header = fits.Header()
    header["ASTRSCL"] = 0.5
    return measure_sources(
        sci, err, dq, header=header, settings=_settings(), profile=resolve_profile(name="generic")
    ).table


def _on_columns(table) -> int:
    """Detections within 2 px of a defect, away from the stars."""
    x = np.asarray(table["X_IMAGE"]) - 1.0
    y = np.asarray(table["Y_IMAGE"]) - 1.0
    near = np.min([np.abs(x - c) for c in (COLUMN, *PAIR)], axis=0) <= 2
    near &= y < COLUMN_END + 2
    for x0, y0 in STARS:
        near &= np.hypot(x - x0, y - y0) > 6
    return int(near.sum())


@pytest.mark.parametrize("level", [3.0, 40.0])  # low contrast and garbage
def test_no_sources_on_partial_bad_column(level):
    sci, err, dq = _frame(level)
    assert _on_columns(_measure(sci, err, np.zeros_like(dq))) > 0  # the defect is seen
    assert _on_columns(_measure(sci, err, dq)) == 0
    if level > 10:  # masking alone leaks: the convolution spreads the values sideways
        dead = np.where(dq > 0, int(DQ.DEAD), 0).astype(DQ_DTYPE)
        assert _on_columns(_measure(sci, err, dead)) > 0


def test_star_on_bad_column_is_one_flagged_source():
    sci, err, dq = _frame(40.0)
    table = _measure(sci, err, dq)
    x = np.asarray(table["X_IMAGE"]) - 1.0
    y = np.asarray(table["Y_IMAGE"]) - 1.0
    fluxes = []
    for x0, y0 in STARS:
        rows = np.flatnonzero(np.hypot(x - x0, y - y0) < 5)
        assert rows.size == 1
        fluxes.append(float(table["FLUX_AUTO"][rows[0]]))
        flagged = bool(table["IMAFLAGS_ISO"][rows[0]] & int(DQ.BAD_COLUMN))
        assert flagged == (x0 == COLUMN)
    assert fluxes[1] == pytest.approx(fluxes[0], rel=0.1)


def test_source_ending_at_bad_column_is_flagged():
    sci, err, dq = _frame(0.0)
    sci[20:26, COLUMN - 4 : COLUMN] += 30 * NOISE  # stops at the column's edge
    sci[20:26, COLUMN] = SKY - 100 * NOISE
    table = _measure(sci, err, dq)
    x = np.asarray(table["X_IMAGE"]) - 1.0
    y = np.asarray(table["Y_IMAGE"]) - 1.0
    rows = np.flatnonzero(np.hypot(x - (COLUMN - 2.5), y - 22.5) < 3)
    assert rows.size == 1
    assert table["IMAFLAGS_ISO"][rows[0]] & int(DQ.BAD_COLUMN)
    assert table["NIMAFLAGS_ISO"][rows[0]] > 0


def test_fill_across_columns():
    image = np.tile(np.arange(6.0), (2, 1))
    fill = np.zeros(image.shape, dtype=bool)
    fill[0, 2:4] = True  # both sides good
    fill[1, 0] = True  # only the right side exists
    out = _fill_across_columns(image, fill, fill)
    np.testing.assert_allclose(out[0], [0, 1, 2.5, 2.5, 4, 5])
    assert out[1, 0] == 1.0
    assert image[0, 2] == 2.0  # input untouched


def test_profile_bad_columns():
    t80s = resolve_profile(name="t80s").calib
    assert t80s.bad_column_shape == (9232, 9216)
    assert (4134, 1553, 4615) in t80s.bad_columns
    assert (3279, 4616, 8244) in t80s.bad_columns
    assert resolve_profile(name="generic").calib.bad_columns == ()
    test = resolve_profile(profile_toml=_PROFILE_TOML).calib
    assert test.bad_columns == ((10, 0, 40), (63, 63, 63))
    with pytest.raises(ConfigError, match="outside"):
        resolve_profile(profile_toml=_PROFILE_TOML.replace("[63, 63, 63]", "[64, 0, 1]"))
    with pytest.raises(ConfigError, match="bad_column_shape"):
        resolve_profile(profile_toml=_PROFILE_TOML.replace("bad_column_shape = [64, 64]\n", ""))


@pytest.mark.parametrize("shape", [(64, 64), (32, 64)])
def test_reduce_frame_flags_profile_bad_columns(tmp_path, shape):
    raw_path = tmp_path / "raw.fits"
    fits.PrimaryHDU(np.full(shape, 1000.0, dtype=np.float32)).writeto(raw_path)
    calib = CalibrationSet(
        bias=None,
        bias_var=None,
        bias_path=None,
        flats={},
        flat_var={},
        flat_paths={},
        darks=(),
        dark_current_map=None,
        dark_current_path=None,
        mask=None,  # the profile list does not need mask.fits
        gain_measurements=GainMeasurementSet({}),
    )
    meta = FrameMeta(
        path=raw_path, naxis1=shape[1], naxis2=shape[0], frame_type="science", exptime=10.0,
        date_obs=None, filter="R", ra_deg=None, dec_deg=None, pixel_scale=None, ccd_temp=None,
        gain_setting=None, read_noise=None, saturation=None, airmass=None, object=None,
        telescope=None, instrument=None, observer=None, binning=None, readout_mode=None,
        focal_length_mm=None, site_lat_deg=None, site_lon_deg=None, site_elevation_m=None,
        mjd=None, night=None, is_valid=True, profile_name="test-instrument", origins={},
    )
    product, _status = reduce_frame(
        meta, calib, settings=_settings(), profile=resolve_profile(profile_toml=_PROFILE_TOML)
    )
    expected = np.zeros(shape, dtype=bool)
    if shape == (64, 64):
        expected[0:41, 10] = True
        expected[63, 63] = True
    np.testing.assert_array_equal((product.dq & int(DQ.BAD_COLUMN)) != 0, expected)
