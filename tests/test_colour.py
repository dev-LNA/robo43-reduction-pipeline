"""Tests for robo43.products.colour on small synthetic products (no real frames)."""

from __future__ import annotations

import dataclasses
import json

import matplotlib.image as mpimg
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from robo43.config import load_settings
from robo43.exceptions import ProductError
from robo43.products import colour as colour_mod
from robo43.products.colour import (
    exposure_seconds,
    gaussian_degrade,
    kernel_fwhm,
    lupton_composite,
    make_colour,
    measure_fwhm,
    output_paths,
    prepare_channel,
    write_colour,
)
from tests.fixtures.synthetic_proc import SHAPE, SKY, make_wcs, noisy_frame, star_field, write_proc

STARS = [(20, 20, 2000.0), (60, 30, 1500.0), (40, 60, 3000.0), (75, 65, 1000.0), (30, 45, 2500.0)]
GRID_STARS = [(15.0 + 20 * i, 15.0 + 20 * j, 1500.0) for i in range(4) for j in range(3)]


@pytest.fixture
def settings():
    return load_settings(use_user_config=False, env={})


def _with_colour(settings, **overrides):
    return settings.replace(colour=dataclasses.replace(settings.colour, **overrides))


def _product(tmp_path, name, sci, *, expref=None, ncombine=4, **kw):
    """A coadd-like product: ``EXPREF``/``TEXPTIME``/``NCOMBINE`` instead of ``EXPTIME``."""
    extra = dict(kw.pop("extra", {}))
    if expref is not None:
        extra.update({"EXPREF": expref, "TEXPTIME": expref * ncombine, "NCOMBINE": ncombine})
    return write_proc(tmp_path / f"{name}_coadd.fits", sci, exptime=None, extra=extra, **kw)


def _specs(settings, paths):
    return {
        name: prepare_channel(name, [path], settings, rms_max=0.3)
        for name, path in zip("RGB", paths, strict=True)
    }


def _clean(fwhm=3.0, stars=STARS):
    return SKY + star_field(stars, fwhm=fwhm)


def test_exposure_seconds_precedence():
    assert exposure_seconds(fits.Header({"EXPREF": 30.0, "TEXPTIME": 400.0, "NCOMBINE": 4})) == (
        30.0,
        "EXPREF",
    )
    assert exposure_seconds(fits.Header({"TEXPTIME": 400.0, "NCOMBINE": 4, "EXPTIME": 9.0})) == (
        100.0,
        "TEXPTIME/NCOMBINE",
    )
    assert exposure_seconds(fits.Header({"EXPTIME": 9.0})) == (9.0, "EXPTIME")
    assert exposure_seconds(fits.Header()) == (1.0, "none")
    assert exposure_seconds(fits.Header({"EXPREF": -1.0, "EXPTIME": 9.0}))[1] == "EXPTIME"


def test_channels_are_scaled_by_exposure_time_before_combining(tmp_path, settings):
    exposures = (30.0, 60.0, 120.0)  # the same sky, observed for different times
    paths = [
        _product(tmp_path, n, _clean() * t / 60.0, expref=t)
        for n, t in zip("rgb", exposures, strict=True)
    ]
    result = make_colour(_specs(settings, paths), settings)
    expected = (_clean() / 60.0).astype(np.float32)
    for plane in result.planes:
        np.testing.assert_allclose(plane, expected, rtol=1e-4)
    assert [result.channels[n].exposure_s for n in "RGB"] == list(exposures)
    assert {c.exposure_source for c in result.channels.values()} == {"EXPREF"}
    assert result.channels["B"].texptime == 480.0
    # without scaling the 120 s channel would be four times the 30 s one: the colour is neutral
    r, g, b = (result.rgb[..., i].astype(float) for i in range(3))
    np.testing.assert_allclose(r, g, atol=1)
    np.testing.assert_allclose(g, b, atol=1)


def test_single_frame_and_unscaled_channels(tmp_path, settings):
    frame = write_proc(tmp_path / "g_proc.fits", _clean() * 2.0, exptime=120.0)
    no_scale = _product(tmp_path, "b", _clean() / 60.0, extra={})
    r = _product(tmp_path, "r", _clean(), expref=60.0)
    result = make_colour(_specs(settings, [r, frame, no_scale]), settings)
    assert result.channels["G"].exposure_source == "EXPTIME"
    assert result.channels["B"].exposure_source == "none"
    np.testing.assert_allclose(result.planes[1], result.planes[0], rtol=1e-4)


def test_frame_list_channel_is_coadded_through_the_coadd_module(tmp_path, settings, monkeypatch):
    frames = [
        write_proc(tmp_path / f"r{i}_proc.fits", noisy_frame(i, STARS), rms=0.1 + 0.01 * i)
        for i in range(3)
    ]
    g = _product(tmp_path, "g", _clean() * 2.0, expref=120.0)
    b = _product(tmp_path, "b", _clean() / 2.0, expref=30.0)
    specs = {
        "R": prepare_channel("R", frames, settings, rms_max=0.3),
        "G": prepare_channel("G", [g], settings, rms_max=0.3),
        "B": prepare_channel("B", [b], settings, rms_max=0.3),
    }
    assert specs["R"].kind == "frames"
    assert specs["G"].kind == "product"
    calls = []
    real = colour_mod.coadd_frames

    def spy(*args, **kwargs):
        calls.append(kwargs.get("grid"))
        return real(*args, **kwargs)

    monkeypatch.setattr(colour_mod, "coadd_frames", spy)
    result = make_colour(specs, settings)
    assert len(calls) == 1
    assert calls[0] is not None  # coadded straight onto the common grid
    assert result.channels["R"].ncombine == 3
    assert result.channels["R"].texptime == 180.0
    assert np.median(result.planes[0]) == pytest.approx(np.median(result.planes[1]), rel=0.01)


def test_unusable_frame_channel_is_an_error(tmp_path, settings):
    frames = [
        write_proc(tmp_path / f"r{i}_proc.fits", noisy_frame(i), solved=(i == 0)) for i in range(3)
    ]
    with pytest.raises(ProductError, match="min_frames"):
        prepare_channel("R", frames, settings, rms_max=0.3)
    with pytest.raises(ProductError, match="no input"):
        prepare_channel("R", [], settings, rms_max=0.3)


# ------------------------------------------------------------------ PSF matching


def test_kernel_fwhm_is_the_quadrature_difference():
    assert kernel_fwhm(4.0, 3.0) == pytest.approx(7.0**0.5)
    assert kernel_fwhm(3.0, 3.0) == 0.0
    assert kernel_fwhm(3.0, 4.0) == 0.0


def test_gaussian_degrade_conserves_flux_and_keeps_nan():
    img = star_field([(30.0, 30.0, 1000.0)], shape=(61, 61), fwhm=3.0).astype(np.float32)
    img[0, :5] = np.nan
    out = gaussian_degrade(img, 4.0)
    assert np.isnan(out[0, :5]).all()
    assert np.isfinite(out[1:]).all()
    assert np.nansum(out) == pytest.approx(np.nansum(img), rel=0.02)
    assert np.nanmax(out) < np.nanmax(img)
    np.testing.assert_array_equal(gaussian_degrade(img, 0.0), img)


def test_measure_fwhm_fits_small_cutouts_not_the_whole_image(monkeypatch):
    import photutils.psf

    shapes = []
    real = photutils.psf.fit_fwhm

    def spy(data, **kwargs):
        shapes.append(kwargs.get("fit_shape"))
        return real(data, **kwargs)

    monkeypatch.setattr(photutils.psf, "fit_fwhm", spy)
    img = (SKY + star_field(GRID_STARS, fwhm=3.0)).astype(np.float32)
    img += np.random.default_rng(1).normal(0, 1.0, img.shape).astype(np.float32)
    fwhm = measure_fwhm(img, fit_size=11)
    assert shapes == [(11, 11)]
    assert shapes[0] != img.shape
    assert fwhm == pytest.approx(3.0, rel=0.12)
    assert measure_fwhm(np.full(SHAPE, SKY, dtype=np.float32)) is None  # no stars


def test_psf_matching_equalises_the_fwhm_of_the_channels(tmp_path, settings):
    fwhms = (2.4, 3.4, 4.6)
    paths = []
    for i, (n, fw) in enumerate(zip("rgb", fwhms, strict=True)):
        sci = _clean(fw, GRID_STARS) + np.random.default_rng(i).normal(0, 1.0, SHAPE)
        paths.append(_product(tmp_path, n, sci, expref=60.0))
    specs = _specs(settings, paths)

    plain = make_colour(specs, settings)
    plain_fwhm = [measure_fwhm(p) for p in plain.planes]
    assert max(plain_fwhm) / min(plain_fwhm) > 1.5
    assert plain.params["fwhm_target_px"] is None

    matched = make_colour(specs, _with_colour(settings, match_psf=True))
    after = [measure_fwhm(p) for p in matched.planes]
    assert max(after) / min(after) < 1.08
    assert matched.params["fwhm_target_px"] == pytest.approx(max(plain_fwhm), rel=0.02)
    assert matched.params["psf_matching"] is True
    kernels = [matched.params["channels"][n]["psf_kernel_fwhm_px"] for n in "RGB"]
    assert kernels[2] == 0.0
    assert kernels[0] > kernels[1] > 0.0
    assert not np.allclose(matched.planes[0], plain.planes[0])  # the legacy flag was a no-op


def test_psf_matching_uses_the_catalog_fwhm_when_present(tmp_path, settings):
    from astropy.table import Table

    from robo43.products.catalog import CatalogMetrics, build_catalog_hdu

    clean = _clean(3.0, GRID_STARS)
    r = _product(tmp_path, "r", clean, expref=60.0)
    with fits.open(r) as hdul:
        hdus = fits.HDUList([h.copy() for h in hdul])
    hdus.append(build_catalog_hdu(Table(), CatalogMetrics(fwhm_arc=6.0, fwhm_pix=6.0)))
    hdus.writeto(r, overwrite=True)
    g = _product(tmp_path, "g", clean, expref=60.0)
    b = _product(tmp_path, "b", clean, expref=60.0)
    result = make_colour(_specs(settings, [r, g, b]), _with_colour(settings, match_psf=True))
    assert result.channels["R"].fwhm_source == "catalog"
    assert result.channels["R"].fwhm_px == pytest.approx(6.0)  # 6 arcsec at 1 arcsec/px
    assert result.channels["G"].fwhm_source == "fit"
    assert result.params["fwhm_target_px"] == pytest.approx(6.0)


# ------------------------------------------------------------------ stretch


def test_colour_balance_survives_the_common_normalisation():
    base = star_field(STARS) / 100.0
    r, g, b = (base * f + 1.0 for f in (2.0, 1.0, 1.0))  # a red object
    out = lupton_composite(r, g, b)
    y, x = 60, 40  # the 3000 e star
    assert out.rgb[y, x, 0] > out.rgb[y, x, 1]
    assert out.rgb[y, x, 1] == out.rgb[y, x, 2]


def test_rgb_weights_percentiles_stretch_and_nan():
    rng = np.random.default_rng(6)
    base = (star_field(STARS) / 100.0 + 1.0 + rng.normal(0, 0.05, SHAPE)).astype(np.float32)
    base[5, 5] = np.nan
    only_red = lupton_composite(base, base, base, weights=(1.0, 0.0, 0.0))
    star = only_red.rgb[60, 40]  # the 3000 e star: only the weighted channel is bright
    assert star[0] > 200
    assert star[1] == star[2] < star[0] // 2
    assert (only_red.rgb[5, 5] == 0).all()  # no data is black
    default = lupton_composite(base, base, base)
    softer = lupton_composite(base, base, base, stretch=4.0)
    assert softer.stretch_value == pytest.approx(4.0 * default.stretch_value)
    assert not np.array_equal(softer.rgb, default.rgb)
    narrow = lupton_composite(base, base, base, low_percentile=40.0, high_percentile=95.0)
    assert narrow.low > default.low
    assert default.rgb.dtype == np.uint8
    assert default.rgb.shape == (*SHAPE, 3)
    with pytest.raises(ProductError, match="degenerate"):
        lupton_composite(base * 0, base * 0 + 1, base, low_percentile=10, high_percentile=10)


def test_smoothing_lowers_the_pixel_to_pixel_noise():
    rng = np.random.default_rng(2)
    noise = (100.0 + rng.normal(0, 5.0, SHAPE)).astype(np.float32)
    noise[0, 0] = np.nan
    raw = lupton_composite(noise, noise, noise)
    smooth = lupton_composite(noise, noise, noise, smooth_sigma=2.0)

    def roughness(rgb):
        return float(np.abs(np.diff(rgb[..., 0].astype(float), axis=1)).mean())

    assert roughness(smooth.rgb) < 0.5 * roughness(raw.rgb)


# ------------------------------------------------------------------ cutout and outputs


def test_cutout_selects_the_requested_window(tmp_path, settings):
    paths = [_product(tmp_path, n, _clean(), expref=60.0) for n in "rgb"]
    ra, dec = (float(v) for v in make_wcs().pixel_to_world_values(40.0, 60.0))
    result = make_colour(_specs(settings, paths), settings, cutout=(ra, dec, 30, 20))
    assert result.planes.shape == (3, 20, 30)
    assert result.rgb.shape == (20, 30, 3)
    x, y = (float(v) for v in result.wcs.world_to_pixel_values(ra, dec))
    assert np.unravel_index(np.argmax(result.planes[0]), (20, 30)) == (round(y), round(x))
    assert result.params["cutout"] == [ra, dec, 30.0, 20.0]
    with pytest.raises(ProductError, match="outside"):
        make_colour(_specs(settings, paths), settings, cutout=(ra + 5, dec, 30, 20))


def test_wcs_from_picks_the_grid_channel(tmp_path, settings):
    paths = [
        _product(tmp_path, "r", _clean(), expref=60.0),
        _product(tmp_path, "g", _clean(), expref=60.0),
        _product(tmp_path, "b", _clean(), expref=60.0, wcs=make_wcs(shift=(2.0, 0.0))),
    ]
    specs = _specs(settings, paths)
    from_b = make_colour(specs, settings, wcs_from="b")
    from_g = make_colour(specs, settings, wcs_from="g")
    assert from_b.wcs.wcs.crpix[0] == pytest.approx(from_g.wcs.wcs.crpix[0] + 2.0)
    with pytest.raises(ProductError, match="wcs_from"):
        make_colour(specs, settings, wcs_from="x")


def test_all_three_outputs_are_written_with_parameters_and_clobber_is_honoured(tmp_path, settings):
    paths = [_product(tmp_path, n, _clean(), expref=60.0, obj="Eta Car") for n in "rgb"]
    settings = _with_colour(settings, q=12.0, rgb_weights=(1.0, 0.9, 0.8))
    result = make_colour(_specs(settings, paths), settings)
    assert result.object_name == "Eta Car"
    out = tmp_path / "out"
    written = write_colour(result, out, "Eta Car", for_print=True)
    assert set(written) == {"png", "png_print", "fits", "json"}
    assert {p.name for p in written.values()} == {
        "ETACAR_colour.png",
        "ETACAR_colour_print.png",
        "ETACAR_colour.fits",
        "ETACAR_colour.json",
    }
    assert written == output_paths(out, "Eta Car", for_print=True)

    assert written["png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert mpimg.imread(written["png_print"]).shape[:2] == result.rgb.shape[:2]

    with fits.open(written["fits"]) as hdul:
        cube = hdul[0].data
        header = hdul[0].header
        assert cube.shape == (3, *SHAPE)
        np.testing.assert_array_equal(cube, result.planes)
        assert header["COLQ"] == 12.0
        assert header["RGBWG"] == 0.9
        assert header["CHANNEL1"] == "R"
        assert header["EXPS_B"] == 60.0
        assert header["BUNIT"] == "electron/s"
        wcs = WCS(header, naxis=2)
        np.testing.assert_allclose(
            wcs.pixel_to_world_values(10, 10), make_wcs().pixel_to_world_values(10, 10), atol=1e-9
        )
    payload = json.loads(written["json"].read_text())
    assert payload["colour_settings"]["q"] == 12.0
    assert payload["channels"]["R"]["exposure_source"] == "EXPREF"
    assert payload["outputs"]["fits"] == str(written["fits"])
    assert payload["config_hash"] == settings.config_hash()

    before = {k: p.read_bytes() for k, p in written.items()}
    with pytest.raises(ProductError, match="already exist"):
        write_colour(result, out, "Eta Car", for_print=True)
    assert {k: p.read_bytes() for k, p in written.items()} == before
    write_colour(result, out, "Eta Car", for_print=True, overwrite=True)


def test_colour_section_stays_out_of_the_config_hash(settings):
    changed = _with_colour(settings, q=3.0, match_psf=True)
    assert changed.config_hash() == settings.config_hash()
    assert settings.colour.rgb_weights == (1.0, 1.0, 1.0)
