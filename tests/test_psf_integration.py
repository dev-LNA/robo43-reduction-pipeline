"""PSF photometry inside ``robo43 photometry`` (docs/CONTRACT_lnapgdb.md §4.3, §5).

The PSFEx model is replaced by an analytic Gaussian one (the fit itself is the real
one), so these tests need no external binary; the last one runs the real chain.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from robo43.cli import photometry as cli_photometry
from robo43.cli.main import main
from robo43.exceptions import ConfigError, ExternalToolError
from robo43.external import SEXTRACTOR_CANDIDATES
from robo43.instruments.profile import resolve_profile
from robo43.photometry import gaia_zp, psf_stage
from robo43.photometry.psfex import PsfFailedError, PsfModel
from robo43.products.dq import DQ_DTYPE
from robo43.products.manifest import METRIC_CARDS
from tests.test_contract_photometry import (
    SCALE,
    STARS,
    _fake_gaia,
    _header,
    _load,
    _reset_logging,  # noqa: F401 -- autouse fixture
    _run,
    _write_proc,
)
from tests.test_psf_binaries import _field

SIGMA = 2.0
TRUE_FLUX = np.array([2.0 * np.pi * SIGMA**2 * amp for _x, _y, amp in STARS])

PSF_COLUMNS = (
    "FLUX_PSF", "FLUXERR_PSF", "MAG_PSF", "MAGERR_PSF", "FLAGS_PSF", "CHI2_CORE",
    "CHI2_STAMP", "NSRC_FIT", "SKY_FIT", "SPREAD_PSF",
)
PSF_CARDS = ("PSFSOFT", "PSFSOFTV", "PSFNSTAR", "PSFFWHM", "PSFCHI2", "PSFHS")
ZPPSF_CARDS = ("ZPPSF", "ZPPSFERR", "ZPPSFN")


def _gaussian_model(*_args, **_kwargs) -> PsfModel:
    yy, xx = np.mgrid[-17:18, -17:18]
    image = np.exp(-0.5 * (xx**2 + yy**2) / SIGMA**2)
    return PsfModel(
        basis=(image / image.sum())[None], fwhm_px=2.355 * SIGMA, chi2=1.1,
        n_accepted=16, n_loaded=16, version="test",
    )


@pytest.fixture
def gaussian_psf(monkeypatch):
    monkeypatch.setattr(cli_photometry, "psf_tools_missing", lambda: None)
    monkeypatch.setattr(psf_stage, "build_psf_model", _gaussian_model)


def _by_star(data) -> np.ndarray:
    """Row index of each of STARS."""
    return np.array(
        [np.argmin(np.hypot(data["X_IMAGE"] - 1 - x, data["Y_IMAGE"] - 1 - y)) for x, y, _ in STARS]
    )


@pytest.mark.usefixtures("gaussian_psf")
def test_psf_columns_and_cards(tmp_path):
    product, cat, row = _run(tmp_path)
    assert row["fail_bits"] == "FEW_SOURCES;ZP_FAILED"
    with fits.open(cat) as hdul:
        primary, data = hdul[0].header, hdul["CATALOG"].data
        units = dict(zip(data.columns.names, data.columns.units, strict=True))
        assert (units["FLUX_PSF"], units["FLUXERR_PSF"]) == ("electron", "electron")
        assert (units["SKY_FIT"], units["SPREAD_PSF"]) == ("electron/pix", "mag")
        index = _by_star(data)
        np.testing.assert_allclose(data["FLUX_PSF"][index], TRUE_FLUX, rtol=0.02)
        np.testing.assert_allclose(
            data["MAG_PSF"], 20.0 - 2.5 * np.log10(data["FLUX_PSF"]), atol=1e-4
        )
        assert np.all(data["FLUXERR_PSF"] > 0)
        assert np.all(data["FLAGS_PSF"] == 0)
        assert np.all(data["NSRC_FIT"] == 1)
        np.testing.assert_allclose(data["SPREAD_PSF"], 0.0, atol=0.03)
        assert np.all(np.isnan(data["MAG_PSF_CAL"]))
        assert (primary["PSFSOFT"], primary["PSFSOFTV"]) == ("psfex", "test")
        assert (primary["PSFNSTAR"], primary["PSFHS"]) == (16, 11)
        assert primary["PSFFWHM"] == pytest.approx(2.355 * SIGMA)
        assert primary["PSFCHI2"] == pytest.approx(1.1)
        assert not any(key in primary for key in ZPPSF_CARDS)
    with fits.open(product) as hdul:
        table = hdul["CATALOG"]
        assert set(PSF_COLUMNS) <= set(table.columns.names)
        units = dict(zip(table.columns.names, table.columns.units, strict=True))
        assert (units["FLUX_PSF"], units["SKY_FIT"]) == ("electron", "electron/pix")
        for key in PSF_CARDS:
            assert key in hdul["SCI"].header
            assert key in table.header


@pytest.mark.usefixtures("gaussian_psf")
def test_aperture_correction_from_the_curve_of_growth(tmp_path):
    _product, cat, _row = _run(tmp_path, "--set", "photometry.apcor_min_stars=1000")
    with fits.open(cat) as hdul:
        primary = hdul[0].header
        assert (primary["APCORMT"], primary["APCORN"], primary["APCOR4"]) == ("psf_cog", 0, 0.0)
        energy = 1.0 - np.exp(-np.array([1.5, 3.0, 4.5, 6.0, 12.0]) ** 2 / (2 * SIGMA**2))
        np.testing.assert_allclose(
            [primary[f"APCOR{i}"] for i in range(1, 6)],
            2.5 * np.log10(energy / energy[3]),
            atol=0.06,
        )
        assert "APCORE1" not in primary


@pytest.mark.usefixtures("gaussian_psf")
def test_psf_failure_keeps_the_aperture_photometry(tmp_path, monkeypatch):
    def _fail(*_args, **_kwargs):
        raise PsfFailedError("synthetic")

    _product, cat, _row = _run(tmp_path)
    with fits.open(cat) as hdul:
        good = hdul["CATALOG"].data.copy()
    monkeypatch.setattr(psf_stage, "build_psf_model", _fail)
    product, cat, row = _run(tmp_path, "--overwrite")
    assert row["status"] == "ok"
    assert row["fail_bits"] == "FEW_SOURCES;ZP_FAILED;PSF_FAILED"
    with fits.open(cat) as hdul:
        primary, data = hdul[0].header, hdul["CATALOG"].data
        assert primary["FAILFLAG"] & (1 << 20)
        np.testing.assert_array_equal(data["FLUX_APER_3"], good["FLUX_APER_3"])
        assert np.all(data["FLAGS_PSF"] == 32)
        assert np.all(data["NSRC_FIT"] == 0)
        assert np.all(data["FLAGS"] & 128 == 0)
        for name in ("FLUX_PSF", "MAG_PSF", "SKY_FIT", "SPREAD_PSF", "MAG_PSF_CAL"):
            assert np.all(np.isnan(data[name]))
        assert primary["PSFSOFT"] == "psfex"
        assert not any(key in primary for key in PSF_CARDS[1:] + ZPPSF_CARDS)
    with fits.open(product) as hdul:
        assert hdul["SCI"].header["FAILFLAG"] & (1 << 20)


@pytest.mark.usefixtures("gaussian_psf")
def test_psf_off_omits_the_mef_columns_and_cards(tmp_path, monkeypatch):
    product, _cat, _row = _run(tmp_path)

    def _never(*_args, **_kwargs):
        raise AssertionError("PSF step ran with photometry.psf=false")

    monkeypatch.setattr(cli_photometry, "measure_psf", _never)
    monkeypatch.setattr(cli_photometry, "psf_tools_missing", _never)
    assert main(["photometry", str(product), "--in-place", "--set", "photometry.psf=false"]) == 0
    with fits.open(product) as hdul:
        assert not set(PSF_COLUMNS) & set(hdul["CATALOG"].columns.names)
        for key in PSF_CARDS:
            assert key not in hdul["SCI"].header
        assert hdul["SCI"].header["FAILFLAG"] & (1 << 20) == 0
    with fits.open(product.parent / "TOO-1_cat.fits") as hdul:
        data = hdul["CATALOG"].data
        assert np.all(np.isnan(data["FLUX_PSF"]))
        assert np.all(data["FLAGS_PSF"] == 32)
        assert "PSFSOFT" not in hdul[0].header


@pytest.mark.usefixtures("gaussian_psf")
def test_psf_zero_point(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gaia_zp, "_default_gaia_cone_query", lambda *a, **_k: _fake_gaia(5.0, *a)
    )
    product, cat, row = _run(tmp_path, "--instrument", "t80s")
    assert row["zpmeth"] == "gaia_phot"
    with fits.open(cat) as hdul:
        primary, data = hdul[0].header, hdul["CATALOG"].data
        assert primary["ZPPSF"] == pytest.approx(25.0, abs=0.02)
        assert primary["ZPPSFN"] >= 10
        # The 6" ZP aperture holds 98.9 % of this PSF, the PSF flux all of it.
        assert primary["ZPPSF"] - primary["ZP"] == pytest.approx(0.012, abs=0.005)
        assert primary["ZPPSFERR"] >= 0
        np.testing.assert_allclose(data["MAG_PSF_CAL"], data["REFMAG"], atol=0.05)
        assert np.all(data["MAGERR_PSF_CAL"] >= data["MAGERR_PSF"])
    with fits.open(product) as hdul:
        assert all(key in hdul["SCI"].header for key in ZPPSF_CARDS)
        assert "MAG_PSF_CAL" in hdul["CATALOG"].columns.names


@pytest.mark.usefixtures("gaussian_psf")
def test_psf_zero_point_skips_bad_psf_flags(tmp_path):
    proc = tmp_path / "f_proc.fits"
    _write_proc(proc)
    out = tmp_path / "out"
    assert main(["photometry", str(proc), "--outdir", str(out), "--instrument", "t80s"]) == 0
    table = Table(fits.getdata(out / proc.name, "CATALOG"))
    header = fits.getheader(out / proc.name, "SCI")

    def calibrate(frame: Table):
        return gaia_zp.calibrate_frame(
            frame, header=header, wcs=WCS(header), settings=_load(),
            profile=resolve_profile(name="t80s"), gain_e_per_adu=None, scale=SCALE,
            filter_name="R", cache_dir=tmp_path / "cache", query_fn=lambda *_a: _fake_gaia(5.0),
        )

    clean, _ = calibrate(table)
    table["FLAGS_PSF"][:4] = 64  # poor fit: excluded
    table["MAG_PSF"][:4] += 1.0
    table["FLAGS_PSF"][4:6] = 1  # neighbour: kept
    gzp, out_table = calibrate(table)
    assert gzp.zp == clean.zp
    assert gzp.zp_psf == pytest.approx(clean.zp_psf, abs=0.005)
    assert gzp.zp_psf_n <= clean.zp_psf_n - 3
    assert "MAG_PSF_CAL" in out_table.colnames
    table["FLAGS_PSF"] = 32
    gzp, out_table = calibrate(table)
    assert gzp.calibrated
    assert (gzp.zp_psf, gzp.zp_psf_n) == (None, 0)
    assert "MAG_PSF_CAL" not in out_table.colnames


def test_missing_binaries_warn_once_and_set_bit_20(tmp_path, monkeypatch):
    def _absent(*_args, **_kwargs):
        raise ExternalToolError("psfex not found")

    warnings: list[str] = []
    monkeypatch.setattr(psf_stage, "find_psfex", _absent)
    for module in (cli_photometry, psf_stage):
        monkeypatch.setattr(module.logger, "warning", lambda msg, *a: warnings.append(msg % a))
    for name in ("a_proc.fits", "b_proc.fits"):
        _write_proc(tmp_path / name)
    out = tmp_path / "out"
    assert main(["photometry", str(tmp_path), "--outdir", str(out)]) == 0
    with (out / "photometry_status.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["status"] for r in rows] == ["ok", "ok"]
    assert all("PSF_FAILED" in r["fail_bits"] for r in rows)
    assert len([w for w in warnings if "PSF" in w]) == 1


@pytest.mark.usefixtures("gaussian_psf")
def test_catalog_csv_keeps_its_aperture_layout(tmp_path):
    product, _cat, row = _run(tmp_path, "--catalog-csv")
    with Path(row["catalog_csv"]).open() as handle:
        names = set(next(csv.reader(handle)))
    assert "FLUX_APER_1" in names
    assert not set(psf_stage.PSF_COLUMNS) & names
    with fits.open(product) as hdul:
        assert "FLUX_PSF" in hdul["CATALOG"].columns.names


def test_per_source_fit_failure_sets_catalogue_flag_128():
    table = Table(
        {"FLAGS": np.array([0, 4, 0], np.int32), "FLAGS_PSF": np.array([32, 32 | 128, 1], np.int32)}
    )
    psf_stage.flag_psf_failures(table)
    assert list(table["FLAGS"]) == [128, 132, 0]


def test_psf_settings_and_manifest_metrics():
    ps = _load().photometry
    assert (ps.psf, ps.psf_max_neighbors) == (True, 30)
    with pytest.raises(ConfigError, match="psf_max_neighbors"):
        _load(**{"photometry.psf_max_neighbors": 0})
    assert set(PSF_CARDS + ZPPSF_CARDS) <= set(METRIC_CARDS)


@pytest.mark.needs_sextractor
@pytest.mark.skipif(
    not shutil.which("psfex") or not any(map(shutil.which, SEXTRACTOR_CANDIDATES)),
    reason="source-extractor and psfex are required",
)
def test_real_chain(tmp_path):
    sci, err, stars = _field()
    header = _header()
    header["ASTRSOLV"] = True
    proc = tmp_path / "f_proc.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(data=sci, header=header),
            fits.ImageHDU(data=err, name="ERR"),
            fits.ImageHDU(data=np.zeros(sci.shape, dtype=DQ_DTYPE), name="DQ"),
        ]
    ).writeto(proc)
    out = tmp_path / "out"
    assert main(["photometry", str(proc), "--outdir", str(out)]) == 0
    with fits.open(out / "f_cat.fits") as hdul:
        primary, data = hdul[0].header, hdul["CATALOG"].data
        assert primary["PSFNSTAR"] > 50
        assert primary["APCORMT"] == "empirical"
        assert primary["APCOR4"] == 0.0
        assert primary["APCOR1"] < primary["APCOR2"] < primary["APCOR3"] < 0.0
        assert primary["APCOR5"] == pytest.approx(0.0, abs=0.01)
        index = [
            np.argmin(np.hypot(data["X_IMAGE"] - 1 - x, data["Y_IMAGE"] - 1 - y))
            for x, y, _ in stars
        ]
        good = data["FLAGS_PSF"][index] == 0
        assert good.sum() > 80
        assert np.median(data["FLUX_PSF"][index][good] / stars[good, 2]) == pytest.approx(
            1.0, abs=0.02
        )
