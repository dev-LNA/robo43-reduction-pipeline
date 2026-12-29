"""The real source-extractor + PSFEx chain on a synthetic star field."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from robo43.external import SEXTRACTOR_CANDIDATES
from robo43.photometry.psf import fit_psf
from robo43.photometry.psfex import PsfFailedError, build_psf_model
from robo43.products.dq import DQ

pytestmark = [
    pytest.mark.needs_sextractor,
    pytest.mark.skipif(
        not shutil.which("psfex") or not any(map(shutil.which, SEXTRACTOR_CANDIDATES)),
        reason="source-extractor and psfex are required",
    ),
]

SIZE = 768
SIGMA = 1.5
SKY = 300.0


def _field(n_side=11, seed=2):
    rng = np.random.default_rng(seed)
    centres = np.linspace(40, SIZE - 40, n_side)
    stars = np.array(
        [
            (cx + rng.uniform(-9, 9), cy + rng.uniform(-9, 9), 10 ** rng.uniform(4.3, 5.5))
            for cy in centres
            for cx in centres
        ]
    )
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    signal = np.full((SIZE, SIZE), SKY)
    for x, y, flux in stars:
        xi, yi = round(x), round(y)
        box = (slice(yi - 15, yi + 16), slice(xi - 15, xi + 16))
        profile = np.exp(-0.5 * ((xx[box] - x) ** 2 + (yy[box] - y) ** 2) / SIGMA**2)
        signal[box] += flux * profile / (2 * np.pi * SIGMA**2)
    err = np.sqrt(signal + 64.0)
    sci = signal + rng.normal(0.0, err)
    return sci.astype(np.float32), err.astype(np.float32), stars


def test_build_model_and_recover_fluxes(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    sci, err, stars = _field()
    dq = np.zeros(sci.shape, dtype=np.int32)
    xs, ys = round(stars[0, 0]), round(stars[0, 1])
    dq[ys, xs] = int(DQ.SATURATED)
    model = build_psf_model(sci, dq, pixel_scale_arcsec=0.55)
    assert list(tmp_path.iterdir()) == []
    assert model.fwhm_px == pytest.approx(2.355 * SIGMA, rel=0.15)
    assert 50 < model.n_accepted <= model.n_loaded
    assert model.version
    result = fit_psf(sci, err, dq, stars[:, 0], stars[:, 1], model, pixel_scale_arcsec=0.55)
    good = result.flags_psf == 0
    assert good.sum() > 80
    ratio = result.flux[good] / stars[good, 2]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.01)
    assert np.std(ratio) < 0.03


def test_starless_frame_raises_psf_failed():
    rng = np.random.default_rng(0)
    sci = rng.normal(SKY, 20.0, (256, 256)).astype(np.float32)
    with pytest.raises(PsfFailedError):
        build_psf_model(sci, np.zeros(sci.shape, dtype=np.int32), pixel_scale_arcsec=0.55)
