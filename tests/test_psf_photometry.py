"""PSF photometry on synthetic frames with a synthetic PSFEx-like model (no external binary)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from astropy.io import fits
from photutils.aperture import CircularAperture, aperture_photometry

from robo43.photometry.psf import PSF_BAD_BITS, fit_psf, spread_psf
from robo43.photometry.psfex import PsfFailedError, PsfModel, build_psf_model
from robo43.products.dq import DQ

SCALE = 0.55
FWHM = 3.2
BETA = 3.5
SKY = 300.0
RON = 8.0
HALF = 17
SHAPE = (300, 300)


def _moffat(dx: np.ndarray, dy: np.ndarray, fwhm: float) -> np.ndarray:
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / BETA) - 1.0))
    return (1.0 + (dx**2 + dy**2) / alpha**2) ** -BETA


def _psf_on_support(x: float, y: float, fwhm: float = FWHM) -> tuple[np.ndarray, int, int]:
    """Pixel-integrated, unit-sum Moffat on the 35x35 pixels around ``(x, y)``."""
    xi, yi = round(x), round(y)
    sub = (np.arange(9) - 4) / 9.0
    offsets = (np.arange(-HALF, HALF + 1)[:, None] + sub[None, :]).ravel()
    dx = offsets + xi - x
    dy = offsets + yi - y
    fine = _moffat(dx[None, :], dy[:, None], fwhm)
    size = 2 * HALF + 1
    image = fine.reshape(size, 9, size, 9).sum(axis=(1, 3))
    return image / image.sum(), xi, yi


def _model(**kwargs) -> PsfModel:
    plane, _, _ = _psf_on_support(0.0, 0.0)
    basis = np.zeros((6, *plane.shape))
    basis[0] = plane
    return PsfModel(
        basis=basis, fwhm_px=FWHM, chi2=1.1, n_accepted=200, n_loaded=220, poldeg=2,
        polzero=(150.0, 150.0), polscale=(300.0, 300.0), version="3.24.2", **kwargs,
    )  # fmt: skip


def _frame(stars, *, noise_seed=None, extended=(), shape=SHAPE):
    """``stars``: (x, y, flux) triples; ``extended``: (x, y, flux, fwhm)."""
    signal = np.zeros(shape)
    for x, y, flux, fwhm in [(*s, FWHM) for s in stars] + list(extended):
        stamp, xi, yi = _psf_on_support(x, y, fwhm)
        y0, y1 = max(yi - HALF, 0), min(yi + HALF + 1, shape[0])
        x0, x1 = max(xi - HALF, 0), min(xi + HALF + 1, shape[1])
        signal[y0:y1, x0:x1] += (
            flux * stamp[y0 - yi + HALF : y1 - yi + HALF, x0 - xi + HALF : x1 - xi + HALF]
        )
    expected = signal + SKY
    err = np.sqrt(expected + RON**2)
    sci = expected.copy()
    if noise_seed is not None:
        sci += np.random.default_rng(noise_seed).normal(0.0, err)
    return sci.astype(np.float32), err.astype(np.float32), np.zeros(shape, dtype=np.int32)


def _grid_stars(n=5, seed=1):
    rng = np.random.default_rng(seed)
    centres = np.linspace(40, 260, n)
    return [
        (cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3), 10 ** rng.uniform(4.3, 5.8))
        for cy in centres
        for cx in centres
    ]


def _fit(sci, err, dq, stars, **kwargs):
    x = np.array([s[0] for s in stars])
    y = np.array([s[1] for s in stars])
    kwargs.setdefault("pixel_scale_arcsec", SCALE)
    return fit_psf(sci, err, dq, x, y, _model(), **kwargs)


@pytest.mark.parametrize("register", [False, True])
def test_isolated_stars_recovered_within_one_percent(register):
    stars = _grid_stars()
    result = _fit(*_frame(stars), stars, register=register)
    truth = np.array([s[2] for s in stars])
    np.testing.assert_allclose(result.flux, truth, rtol=0.01)
    np.testing.assert_allclose(result.sky_fit, SKY, rtol=0.02)
    assert (result.flags_psf == 0).all()
    assert (result.nsrc_fit == 1).all()
    assert result.half_size == 8


def test_noisy_fluxes_scatter_as_their_errors():
    stars = _grid_stars(6)
    result = _fit(*_frame(stars, noise_seed=3), stars)
    truth = np.array([s[2] for s in stars])
    pull = (result.flux - truth) / result.flux_err
    assert abs(np.median(pull)) < 0.6
    assert 0.6 < np.std(pull) < 1.6
    assert 0.6 < np.median(result.chi2_stamp) < 1.4


def test_blended_pair_is_deblended():
    stars = [(150.3, 150.6, 2.0e5), (153.4, 151.1, 8.0e4)]
    result = _fit(*_frame(stars), stars)
    np.testing.assert_allclose(result.flux, [2.0e5, 8.0e4], rtol=0.02)
    assert (result.nsrc_fit == 2).all()
    # 3.1 px = 1.7 arcsec: neighbours, not a blend.
    assert (result.flags_psf == 1).all()


def test_neighbour_and_blend_bits():
    stars = [(100.0, 100.0, 1e5), (102.0, 100.0, 1e5), (200.0, 200.0, 1e5), (205.0, 200.0, 1e5)]
    result = _fit(*_frame(stars), stars)
    assert list(result.flags_psf) == [3, 3, 1, 1]


def test_registration_removes_a_position_offset():
    stars = _grid_stars()
    sci, err, dq = _frame(stars)
    shifted = [(x + 0.7, y - 0.6, f) for x, y, f in stars]
    truth = np.array([s[2] for s in stars])
    fixed = _fit(sci, err, dq, shifted, register=False)
    registered = _fit(sci, err, dq, shifted)
    assert np.median(fixed.flux / truth) < 0.98
    np.testing.assert_allclose(registered.flux, truth, rtol=0.01)
    np.testing.assert_allclose(registered.dx, -0.7, atol=0.05)
    np.testing.assert_allclose(registered.dy, 0.6, atol=0.05)
    assert registered.n_registration_stars > 8


def test_edge_saturated_badpixel_and_failed_flags():
    stars = [(10.2, 150.0, 1e5), (100.0, 100.0, 5e5), (200.0, 100.0, 1e5), (150.0, 200.0, 1e5)]
    sci, err, dq = _frame(stars)
    dq[100, 100] |= int(DQ.SATURATED)
    dq[100, 202] |= int(DQ.BAD_COLUMN)
    sources = [*stars, (400.0, 10.0, 0.0), (np.nan, 5.0, 0.0)]
    result = _fit(sci, err, dq, sources)
    assert result.flags_psf[0] == 8
    assert result.flags_psf[1] & 4
    assert result.flags_psf[2] & 16
    assert result.flags_psf[3] == 0
    assert result.flags_psf[4] == 8 | 32 | 128
    assert result.flags_psf[5] == 32 | 128
    assert np.isnan(result.flux[4:]).all()
    mag, magerr = result.magnitudes(25.0)
    assert np.isnan(mag[4])
    assert mag[3] == pytest.approx(25.0 - 2.5 * np.log10(result.flux[3]))
    assert magerr[3] > 0
    assert PSF_BAD_BITS == 252


def test_masked_cosmic_ray_does_not_change_the_flux():
    stars = [(150.4, 149.7, 1e5)]
    sci, err, dq = _frame(stars)
    sci[152, 152] += 5e4
    dq[152, 152] |= int(DQ.COSMIC_RAY)
    result = _fit(sci, err, dq, stars)
    assert result.flux[0] == pytest.approx(1e5, rel=0.01)
    assert result.flags_psf[0] == 0


def test_non_positive_flux_is_flagged():
    sci, err, dq = _frame([])
    stamp, xi, yi = _psf_on_support(150.0, 150.0)
    sci[yi - HALF : yi + HALF + 1, xi - HALF : xi + HALF + 1] -= (2e4 * stamp).astype(np.float32)
    result = _fit(sci, err, dq, [(150.0, 150.0, 0.0)])
    assert result.flux[0] < 0
    assert result.flags_psf[0] == 128


def test_spread_psf_separates_stars_from_an_extended_source():
    stars = _grid_stars(4)
    galaxy = (150.0, 150.0, 3e5, 8.0)
    sci, err, dq = _frame(stars, extended=[galaxy])
    sources = [*stars, galaxy[:3]]
    result = _fit(sci, err, dq, sources)
    positions = np.array([s[:2] for s in sources])
    radius = 3.0 / SCALE
    table = aperture_photometry(sci - SKY, CircularAperture(positions, radius), method="exact")
    mag_aper = -2.5 * np.log10(table["aperture_sum"])
    mag_psf, _ = result.magnitudes(0.0)
    spread = spread_psf(mag_psf, mag_aper, radius, _model(), positions[:, 0], positions[:, 1])
    assert np.abs(spread[:-1]).max() < 0.02
    assert spread[-1] < -0.2


def test_poor_fit_bit_marks_the_outlier():
    stars = _grid_stars(8, seed=5)
    galaxy = (150.0, 135.0, 6e5, 8.0)
    sci, err, dq = _frame(stars, extended=[galaxy], noise_seed=7)
    result = _fit(sci, err, dq, [*stars, galaxy[:3]])
    assert result.flags_psf[-1] & 64
    assert (result.flags_psf[:-1] & 64).astype(bool).mean() < 0.05


def test_stamp_is_unit_sum_and_centred():
    model = _model()
    stamp = model.stamp(100.3, 57.8)
    assert stamp.sum() == pytest.approx(1.0)
    grid = np.arange(-model.half_size, model.half_size + 1)
    assert (stamp.sum(axis=0) @ grid) + 100 == pytest.approx(100.3, abs=0.02)
    assert (stamp.sum(axis=1) @ grid) + 58 == pytest.approx(57.8, abs=0.02)
    assert model.stamp(100.3, 57.8, half_size=6).shape == (13, 13)
    energy = model.encircled_energy(np.float64(4.0), np.array([10.0, 250.0]), np.array([5.0, 9.0]))
    assert energy.shape == (2,)
    assert 0.8 < energy[0] < 1.0


def test_model_varies_with_position():
    narrow, _, _ = _psf_on_support(0.0, 0.0)
    wide, _, _ = _psf_on_support(0.0, 0.0, 1.5 * FWHM)
    basis = np.zeros((3, *narrow.shape))
    basis[0] = narrow
    basis[1] = wide - narrow
    model = PsfModel(
        basis=basis, fwhm_px=FWHM, chi2=1.0, n_accepted=10, n_loaded=10, poldeg=1,
        polzero=(1.0, 1.0), polscale=(100.0, 100.0),
    )  # fmt: skip
    assert model.image(0.0, 0.0).max() > model.image(100.0, 0.0).max()
    assert model.image(100.0, 0.0).sum() == pytest.approx(1.0)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.image(50.0, 0.0), model.image(50.0, 0.0))


def _write_psf_file(path, basis, *, accepted):
    column = fits.Column(
        name="PSF_MASK", format=f"{basis.size}E", dim="(35,35,6)", array=basis[None]
    )
    hdu = fits.BinTableHDU.from_columns([column])
    hdu.header.update(
        {
            "LOADED": 50, "ACCEPTED": accepted, "CHI2": 1.3, "PSF_FWHM": FWHM, "PSF_SAMP": 1.0,
            "POLDEG1": 2, "POLZERO1": 10.0, "POLSCAL1": 20.0, "POLZERO2": 30.0, "POLSCAL2": 40.0,
        }
    )  # fmt: skip
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)


def test_read_psfex_file(tmp_path):
    basis = _model().basis
    _write_psf_file(tmp_path / "good.psf", basis, accepted=45)
    model = PsfModel.read(tmp_path / "good.psf", version="3.24.2")
    assert (model.n_accepted, model.n_loaded, model.poldeg, model.half_size) == (45, 50, 2, 17)
    assert model.polzero == (10.0, 30.0)
    np.testing.assert_allclose(model.basis, basis, atol=1e-7)
    cards = {key: value for key, value, _ in model.header_cards(8)}
    assert cards["PSFSOFT"] == "psfex"
    assert cards["PSFNSTAR"] == 45
    assert cards["PSFHS"] == 8

    _write_psf_file(tmp_path / "empty.psf", basis, accepted=0)
    with pytest.raises(PsfFailedError):
        PsfModel.read(tmp_path / "empty.psf")
    with pytest.raises(PsfFailedError):
        PsfModel.read(tmp_path / "missing.psf")


def test_missing_binary_raises_psf_failed():
    sci, _, dq = _frame([])
    with pytest.raises(PsfFailedError):
        build_psf_model(sci, dq, pixel_scale_arcsec=SCALE, psfex_exe="/no/such/psfex")


def test_no_sources_gives_empty_result():
    result = _fit(*_frame([]), [])
    assert result.flux.size == 0
    assert result.flags_psf.size == 0
