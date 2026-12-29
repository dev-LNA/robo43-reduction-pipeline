"""Close pairs must be detected as two sources; the seeing estimate must be the PSF's."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from robo43.astrometry.centroids import estimate_background
from robo43.exceptions import ConfigError
from robo43.instruments.profile import resolve_profile
from robo43.photometry.catalog import estimate_seeing_fwhm, measure_sources
from robo43.products.dq import DQ, DQ_DTYPE
from tests.test_contract_photometry import _load

SHAPE = (400, 400)
SKY = 500.0
NOISE = 10.0
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def _add_star(data, x, y, flux, sigma):
    yy, xx = np.mgrid[0 : data.shape[0], 0 : data.shape[1]]
    profile = np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma**2)
    data += flux * profile / (2.0 * np.pi * sigma**2)


def _field(sigma, *, saturated=0, seed=3):
    """A grid of Gaussian stars plus ``saturated`` flat-topped, DQ-flagged ones."""
    rng = np.random.default_rng(seed)
    data = rng.normal(SKY, NOISE, SHAPE)
    dq = np.zeros(SHAPE, dtype=DQ_DTYPE)
    for i, x in enumerate(range(40, 361, 64)):
        for j, y in enumerate(range(40, 297, 64)):
            _add_star(data, x + rng.uniform(-0.5, 0.5), y, 4e4 * (1 + i + j), sigma)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    for k in range(saturated):
        x, y = 40 + 64 * k, 362
        disc = (xx - x) ** 2 + (yy - y) ** 2 <= 100
        data[disc] = 60000.0
        dq[disc] = int(DQ.SATURATED)
    return data.astype(np.float32), dq


@pytest.mark.parametrize("sigma", [1.5, 2.2, 3.5])
def test_seeing_fwhm_of_a_gaussian_field_within_10_percent(sigma):
    data, dq = _field(sigma, saturated=6)
    med, sd = estimate_background(data)
    fwhm = estimate_seeing_fwhm(data, dq, med, sd, fallback_px=999.0)
    assert fwhm == pytest.approx(FWHM_PER_SIGMA * sigma, rel=0.10)


def test_seeing_fwhm_falls_back_on_an_empty_frame():
    data = np.random.default_rng(0).normal(SKY, NOISE, (100, 100)).astype(np.float32)
    med, sd = estimate_background(data)
    dq = np.zeros(data.shape, dtype=DQ_DTYPE)
    assert estimate_seeing_fwhm(data, dq, med, sd, fallback_px=4.5) == 4.5


@pytest.mark.parametrize("sigma", [1.5, 2.0])  # 1.5 px: T80S sampling
def test_close_pair_is_two_detections(sigma):
    separation = 1.5 * FWHM_PER_SIGMA * sigma
    data, dq = _field(sigma, saturated=6)
    pair = ((200.0, 330.0, 6e4), (200.0 + separation, 330.0, 2e4))  # flux ratio 3
    for x, y, flux in pair:
        _add_star(data, x, y, flux, sigma)
    header = fits.Header({"ASTRSCL": 0.55})
    result = measure_sources(
        data, np.full(SHAPE, NOISE, np.float32), dq, header=header, settings=_load(),
        profile=resolve_profile(name="t80s"),
    )
    assert result.metrics.det_filt == "default.conv_3x3"
    assert result.fwhm_px == pytest.approx(FWHM_PER_SIGMA * sigma, rel=0.10)
    x = result.table["X_IMAGE"] - 1.0
    y = result.table["Y_IMAGE"] - 1.0
    for px, py, _flux in pair:
        assert np.count_nonzero(np.hypot(x - px, y - py) < 1.5) == 1


def test_detection_kernel_scale_setting():
    data, dq = _field(2.0)
    settings = _load(**{"photometry.detect_kernel_scale": 0.7})
    result = measure_sources(
        data, np.full(SHAPE, NOISE, np.float32), dq, header=fits.Header({"ASTRSCL": 0.55}),
        settings=settings, profile=resolve_profile(name="t80s"),
    )
    assert result.metrics.det_filt == f"gauss_{0.7 * result.fwhm_px:.2f}px"
    with pytest.raises(ConfigError, match="detect_kernel_scale"):
        _load(**{"photometry.detect_kernel_scale": -1.0})


def test_noisy_blend_leaves_no_tiny_or_unlocated_sources():
    """1 px deblending of a noisy blended clump must not emit noise children."""
    rng = np.random.default_rng(0)
    data = rng.normal(SKY, NOISE, SHAPE)
    for x, y in rng.uniform(140, 260, (40, 2)):
        _add_star(data, x, y, 3e3, 4.0)
    dq = np.zeros(SHAPE, dtype=DQ_DTYPE)
    settings = _load()
    result = measure_sources(
        data.astype(np.float32), np.full(SHAPE, NOISE, np.float32), dq,
        header=fits.Header({"ASTRSCL": 0.55}), settings=settings,
        profile=resolve_profile(name="t80s"),
    )
    table = result.table
    assert len(table) > 0
    assert np.min(table["ISOAREA_IMAGE"]) >= settings.photometry.detect_minarea
    assert np.isfinite(table["X_IMAGE"]).all()
    assert np.isfinite(table["Y_IMAGE"]).all()
    np.testing.assert_array_equal(table["NUMBER"], np.arange(1, len(table) + 1))
