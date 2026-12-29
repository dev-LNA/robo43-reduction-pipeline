"""OPD Cam1 (BC060): profile, kinetics cubes, header gain, per-configuration masters,
flat level cut and INSTMODE aliases."""

from __future__ import annotations

import csv
import logging

import numpy as np
import pytest
from astropy.io import fits

from robo43.calib.fallback import camera_config_key
from robo43.calib.flat import build_master_flats
from robo43.calib.gain import header_gain_measurements
from robo43.cli.main import main
from robo43.config import load_settings
from robo43.db.ingest import _instmode, master_files
from robo43.db.query import RawFrame
from robo43.instruments.profile import resolve_profile
from robo43.io.fits_io import read_image, read_image_peak
from robo43.io.headers import read_meta
from robo43.logging_setup import ROOT_LOGGER_NAME
from robo43.products.dq import DQ

SHAPE = (64, 64)
#: (OUTPTAMP, PREAMP, GAIN, RDNOISE)
CONV = ("Conventional", "5.1x", 0.7, 5.7)
EM = ("Electron Multiplying", "5.1x", 3.6, 17.2)


@pytest.fixture(autouse=True)
def _reset_logging():
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    saved = list(logger.handlers), logger.level, logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in saved[0]:
            handler.close()
    logger.handlers, logger.level, logger.propagate = saved


@pytest.fixture
def profile():
    return resolve_profile(name="cam1")


@pytest.fixture
def settings():
    return load_settings(use_user_config=False, env={})


def _write(path, data, *, obstype="OBJECT", amp=CONV, filt="F2", exptime=2.0):
    """A raw Cam1-like frame: unsigned 16-bit, single HDU, 2-D or 3-D."""
    hdu = fits.PrimaryHDU(np.asarray(data, dtype=np.uint16))
    outptamp, preamp, gain, rdnoise = amp
    cards = {
        "TELESCOP": "BC060", "INSTRUME": "Cam1", "OBSTYPE": obstype, "OBJECT": obstype,
        "FILTER": filt, "EXPTIME": exptime, "DATE-OBS": "2026-02-13T22:00:00",
        "OUTPTAMP": outptamp, "PREAMP": preamp, "GAIN": gain, "RDNOISE": rdnoise,
        "READMODE": "Image", "HBIN": 1, "VBIN": 1, "PLATESCL": 0.34, "CCDTEMP": -59.1,
    }
    for key, value in cards.items():
        hdu.header[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(path, overwrite=True)
    return path


def test_profile_resolves_from_headers(tmp_path):
    path = _write(tmp_path / "a.fits", np.zeros(SHAPE))
    profile = resolve_profile(header=fits.getheader(path))
    assert profile.name == "cam1"
    assert (profile.gain_keyword, profile.read_noise_keyword) == ("GAIN", "RDNOISE")
    assert profile.saturation_adu == 65535
    assert profile.pixel_scale_arcsec is None
    assert profile.layout.detect_overscan is False
    assert profile.calib.bias_pool and profile.calib.flat_pool
    assert profile.calib.flat_master_roots == ()
    assert profile.calib.split_by_config


def test_amplifiers_have_distinct_camera_configs(tmp_path, profile, settings):
    metas = [
        read_meta(_write(tmp_path / f"{i}.fits", np.zeros(SHAPE), amp=amp), profile,
                  settings=settings)
        for i, amp in enumerate((CONV, EM))
    ]
    assert metas[0].readout_mode == "Conventional/5.1x/5.7"
    assert metas[1].readout_mode == "Electron Multiplying/5.1x/17.2"
    assert camera_config_key(metas[0]) != camera_config_key(metas[1])
    assert metas[0].pixel_scale is None


def test_cube_collapses_to_mean_with_peak(tmp_path, profile, settings):
    cube = np.full((4, 8, 16), 1000)
    cube[2, 3, 5] = 65535
    path = _write(tmp_path / "cube.fits", cube)
    data, header, peak = read_image_peak(path, profile)
    assert data.shape == peak.shape == (8, 16)
    assert data[0, 0] == 1000 and data[3, 5] == pytest.approx((3000 + 65535) / 4)
    assert peak[3, 5] == 65535 and peak[0, 0] == 1000
    assert (header["NAXIS"], header["NCOLLAPS"], header["COLLMETH"]) == (2, 4, "mean")
    assert "NAXIS3" not in header and "BZERO" not in header
    assert np.array_equal(read_image(path, profile)[0], data)
    meta = read_meta(path, profile, settings=settings)
    assert (meta.naxis1, meta.naxis2, meta.exptime) == (16, 8, 2.0)


def test_two_dimensional_frame_is_unchanged(tmp_path, profile):
    path = _write(tmp_path / "flat.fits", np.arange(64).reshape(8, 8))
    data, header, peak = read_image_peak(path, profile)
    assert peak is None and "NCOLLAPS" not in header
    with fits.open(path) as hdul:
        assert np.array_equal(data, np.array(hdul[0].data, dtype=np.float32))


def test_header_gain_per_amplifier(tmp_path, profile, settings):
    metas = [
        read_meta(_write(tmp_path / f"{i}.fits", np.zeros(SHAPE), amp=amp), profile,
                  settings=settings)
        for i, amp in enumerate((CONV, EM))
    ]
    measured = header_gain_measurements(metas, profile)
    for meta, (_o, _p, gain, rdnoise) in zip(metas, (CONV, EM), strict=True):
        found = measured.get(meta.readout_mode, meta.gain_setting, meta.binning)
        assert (found.gain_e_per_adu, found.read_noise_e, found.source) == (
            gain, rdnoise, "header",
        )


def test_profile_without_gain_keywords_gives_nothing():
    assert header_gain_measurements([], resolve_profile(name="t80s")).measurements == {}


def _night(tmp_path, *, planes=4):
    """A night with two amplifier configurations; CONV science is a cube."""
    night = tmp_path / "raw" / "20260213"
    rng = np.random.default_rng(1)

    def noisy(level, shape=SHAPE):
        return np.round(rng.normal(level, 3.0, shape))

    for amp, tag, offset in ((CONV, "conv", 400), (EM, "em", 450)):
        for i in range(3):
            _write(night / f"{tag}_zero{i}.fits", noisy(offset), obstype="ZERO", amp=amp)
            _write(night / f"{tag}_flat{i}.fits", noisy(offset + 30000), obstype="FLAT", amp=amp)
    cube = noisy(500, (planes, *SHAPE))
    cube[1, 10, 10] = 65535
    _write(night / "conv_sci.fits", cube, amp=CONV)
    _write(night / "em_sci.fits", noisy(550), amp=EM)
    return night


def test_reduce_keeps_amplifier_configurations_apart(tmp_path):
    night = _night(tmp_path)
    outdir = tmp_path / "out"
    calibdir = outdir / "calib"
    assert main(["reduce", str(night), "--outdir", str(outdir), "--calibdir", str(calibdir)]) == 0

    subdirs = sorted(p.name for p in calibdir.iterdir())
    assert subdirs == [
        "cfg_Conventional-5.1x-5.7_g0.7_b1_64x64",
        "cfg_Electron-Multiplying-5.1x-17.2_g3.6_b1_64x64",
    ]
    for name, offset in zip(subdirs, (400, 450), strict=True):
        assert np.median(fits.getdata(calibdir / name / "master_bias.fits")) == pytest.approx(
            offset, abs=3
        )
    assert {t for _p, t in master_files(calibdir)} >= {"bias", "flat"}

    with (outdir / "proc_status.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert sorted(r["raw_name"] for r in rows) == ["conv_sci.fits", "em_sci.fits"]
    assert all("flat" in r["steps_applied"] and "gain" in r["steps_applied"] for r in rows)

    with fits.open(outdir / "conv_sci_proc.fits") as hdul:
        header, sci = hdul[0].header, hdul["SCI"].data if "SCI" in hdul else hdul[0].data
        err, dq = hdul["ERR"].data, hdul["DQ"].data
        assert (header["GAINVAL"], header["GAINSRC"]) == (0.7, "header")
        assert header["NCOLLAPS"] == 4
        assert header["CALSUB"] == subdirs[0]
        assert header["RNEFF"] == pytest.approx(5.7 / 2)
        assert header["CRREJ"] is False
        assert not (dq & int(DQ.COSMIC_RAY)).any()
        assert dq[10, 10] & int(DQ.SATURATED)
        assert not dq[20, 20] & int(DQ.SATURATED)
        signal = max(float(sci[20, 20]), 0.0)
        assert err[20, 20] == pytest.approx(np.sqrt((5.7**2 + signal) / 4), rel=0.02)

    with fits.open(outdir / "em_sci_proc.fits") as hdul:
        header = hdul[0].header
        sci = hdul["SCI"].data if "SCI" in hdul else hdul[0].data
        assert (header["GAINVAL"], header["CALSUB"]) == (3.6, subdirs[1])
        assert "NCOLLAPS" not in header
        assert header["CRREJ"] is True
        signal = max(float(sci[20, 20]), 0.0)
        assert hdul["ERR"].data[20, 20] == pytest.approx(np.sqrt(17.2**2 + signal), rel=0.02)


@pytest.mark.parametrize("level", [65535, 415])
def test_flat_cut_rejects_saturated_and_bias_level(tmp_path, profile, settings, level):
    good = [
        _write(tmp_path / f"good{i}.fits", np.full(SHAPE, 30000 + i), obstype="FLAT")
        for i in range(3)
    ]
    bad = _write(tmp_path / "bad.fits", np.full(SHAPE, level), obstype="FLAT")
    metas = [read_meta(p, profile, settings=settings) for p in (*good, bad)]
    master = build_master_flats(
        metas, settings=settings, profile=profile, outdir=tmp_path / "calib"
    )["F2:dome"]
    cards = {name: value for name, value, _comment in master.header_cards}
    assert (cards["FLATNACC"], cards["FLATNREJ"]) == (3, 1)
    assert cards["IMREJ001"] == "bad.fits"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("POLAR", "POLARIMETRY"),
        ("PHOTOPOLARIMETRY", "POLARIMETRY"),
        ("photopolarimetry ", "POLARIMETRY"),
        ("Polarimetry", "POLARIMETRY"),
        ("PHOT", "PHOTOMETRY"),
        (None, "PHOTOMETRY"),
        ("SPECTROSCOPY", "SPECTROSCOPY"),
    ],
)
def test_instmode_aliases(raw, expected, caplog):
    assert _instmode(RawFrame(id=1, raw_path="/x/a.fits", instmode=raw)) == expected
    assert "unknown INSTMODE" not in caplog.text
