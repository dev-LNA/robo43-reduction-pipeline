"""The photometry part of docs/CONTRACT_lnapgdb.md (§4.3, §5). No network."""

from __future__ import annotations

import csv
import json
import logging

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from robo43.cli import photometry as cli_photometry
from robo43.cli.main import main
from robo43.config import PhotometrySettings, load_settings
from robo43.exceptions import ConfigError
from robo43.instruments.profile import resolve_profile
from robo43.logging_setup import ROOT_LOGGER_NAME
from robo43.photometry import gaia_zp
from robo43.photometry.psf_stage import PsfStage
from robo43.products.catalog import (
    CatalogMetrics,
    aperture_cards,
    catalog_file_path,
    flux_unit_from_bunit,
    read_catalog,
)
from robo43.products.dq import DQ_DTYPE
from robo43.products.manifest import build_manifest

SHAPE = (300, 300)
SCALE = 0.5
STARS = [
    (x, y, 2000.0 + 150.0 * i)
    for i, (x, y) in enumerate((x, y) for x in (50, 115, 180, 245) for y in (55, 120, 185, 250))
]

_APER = [f"{p}_{i}" for p in ("FLUX_APER", "FLUXERR_APER") for i in range(1, 6)]
_APER += [f"{p}_{i}" for p in ("MAG_APER", "MAGERR_APER") for i in range(1, 6)]
_CAL = [f"{p}_{i}" for p in ("MAG_APER_CAL", "MAGERR_APER_CAL") for i in range(1, 6)]
CONTRACT_COLUMNS = [
    "NUMBER", "X_IMAGE", "Y_IMAGE", "ERRX_IMAGE", "ERRY_IMAGE", "RA_deg", "DEC_deg",
    "RA_ERR_arcsec", "DEC_ERR_arcsec", "FLUX_AUTO", "FLUXERR_AUTO", "MAG_AUTO", "MAGERR_AUTO",
    *_APER,
    "FLUX_PSF", "FLUXERR_PSF", "MAG_PSF", "MAGERR_PSF", "FLAGS_PSF", "CHI2_CORE",
    "CHI2_STAMP", "NSRC_FIT", "SKY_FIT", "SPREAD_PSF",
    "BACKGROUND", "FLUX_MAX", "FWHM_IMAGE", "FWHM", "A_IMAGE", "B_IMAGE", "THETA_IMAGE",
    "ELONGATION", "ELLIPTICITY", "FLUX_RADIUS", "KRON_RADIUS", "ISOAREA_IMAGE", "SNR", "FLAGS",
    "IMAFLAGS_ISO", "NIMAFLAGS_ISO", "MAG_AUTO_CAL", "MAGERR_AUTO_CAL",
    *_CAL,
    "MAG_PSF_CAL", "MAGERR_PSF_CAL",
    "ZPSRC", "ZPSRC_PSF", "BP_RP_ZP",
    "GAIA_SOURCE_ID", "GAIA_SEP_ARCSEC", "REFMAG", "REFMAGERR",
]


@pytest.fixture(autouse=True)
def _reset_logging():
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in handlers:
            handler.close()
    logger.handlers = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def _header() -> fits.Header:
    h = fits.Header()
    h["EXTNAME"] = "SCI"
    h["BUNIT"] = "electron"
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"] = 150.0, -10.0
    h["CRPIX1"], h["CRPIX2"] = SHAPE[1] / 2.0, SHAPE[0] / 2.0
    h["CD1_1"], h["CD1_2"] = -SCALE / 3600.0, 0.0
    h["CD2_1"], h["CD2_2"] = 0.0, SCALE / 3600.0
    h["RADESYS"] = "ICRS"
    return h


def _write_proc(path, *, solved: bool = True, **cards) -> None:
    rng = np.random.default_rng(1)
    sci = rng.normal(100.0, 5.0, size=SHAPE)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    for x, y, amp in STARS:
        sci += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8.0)
    header = _header()
    header["ASTRSOLV"] = solved
    header["RAWFILE"] = "TOO-1.fits"
    header["RAWPATH"] = "/data/raw/" + "very_long_directory_name/" * 4 + "TOO-1.fits"
    header["PRODUUID"] = "11111111-2222-3333-4444-555555555555"
    header["FAILFLAG"] = 16384
    header["DATE-OBS"] = "2025-11-07T01:02:03"
    header["EXPTIME"] = 30.0
    header["AIRMASS"] = 1.2
    header["FILTER"] = "R"
    header["OBJECT"] = "field"
    header["TELESCOP"] = "T80S"
    for key, value in cards.items():
        header[key] = value
    fits.HDUList(
        [
            fits.PrimaryHDU(data=sci.astype(np.float32), header=header),
            fits.ImageHDU(data=np.full(SHAPE, 5.0, dtype=np.float32), name="ERR"),
            fits.ImageHDU(data=np.zeros(SHAPE, dtype=DQ_DTYPE), name="DQ"),
        ]
    ).writeto(path, overwrite=True)


def _run(tmp_path, *extra, **write):
    proc = tmp_path / "TOO-1_proc.fits"
    _write_proc(proc, **write)
    out = tmp_path / "out"
    assert main(["photometry", str(proc), "--outdir", str(out), *extra]) == 0
    with (out / "photometry_status.csv").open() as handle:
        (row,) = list(csv.DictReader(handle))
    return out / proc.name, out / "TOO-1_cat.fits", row


#: Gaia colours of STARS, not a linear function of position (which would be degenerate
#: with the zero-point surface).
BP_RP = np.linspace(0.6, 1.2, len(STARS))[(7 * np.arange(len(STARS))) % len(STARS)]


def _fake_gaia(offset: float, *_args) -> Table:
    """Gaia stars at STARS whose Riello sdss_r is each star's instrumental mag + offset."""
    x = np.array([s[0] for s in STARS], dtype=float)
    y = np.array([s[1] for s in STARS], dtype=float)
    ra, dec = WCS(_header()).all_pix2world(x, y, 0)
    inst = 20.0 - 2.5 * np.log10(np.array([2.0 * np.pi * 4.0 * s[2] for s in STARS]))
    bp_rp = BP_RP
    poly = sum(c * bp_rp**k for k, c in enumerate(gaia_zp.GAIA_TRANSFORMS["sdss_r"].coeffs))
    g = inst + offset + poly
    n = len(STARS)
    return Table(
        {
            "source_id": np.arange(7000, 7000 + n, dtype=np.int64),
            "ra": ra, "dec": dec, "ref_epoch": np.full(n, 2016.0),
            "pmra": np.zeros(n), "pmdec": np.zeros(n),
            "phot_g_mean_mag": g,
            "phot_bp_mean_mag": g + bp_rp / 2.0,
            "phot_rp_mean_mag": g - bp_rp / 2.0,
        }
    )


# -- configuration ---------------------------------------------------------


def _load(**cli):
    return load_settings(cli=cli, env={}, use_user_config=False)


def test_defaults_are_the_contract_values():
    ps = _load().photometry
    assert ps.aperture_diameters_arcsec == (1.5, 3.0, 4.5, 6.0, 12.0)
    assert ps.aperture_radii_arcsec == (0.75, 1.5, 2.25, 3.0, 6.0)
    assert ps.abs_calibration is True
    assert ps.gaia_zp_aperture_arcsec == 6.0
    assert ps.min_sources == 20
    assert PhotometrySettings().aperture_diameters_arcsec == ps.aperture_diameters_arcsec


def test_legacy_radii_are_converted_with_a_warning(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[photometry]\naperture_radii_arcsec = [2.0, 3.0, 4.0]\ngaia_zp_aperture_arcsec = 3.0\n"
    )
    with pytest.warns(DeprecationWarning, match="aperture_radii_arcsec"):
        ps = load_settings(config_file=cfg, env={}, use_user_config=False).photometry
    assert ps.aperture_diameters_arcsec == (4.0, 6.0, 8.0)
    assert ps.gaia_zp_aperture_arcsec == 6.0


def test_legacy_radii_from_the_environment():
    with pytest.warns(DeprecationWarning):
        ps = load_settings(
            env={"ROBO43_PHOTOMETRY_APERTURE_RADII_ARCSEC": "1,2,3"}, use_user_config=False
        ).photometry
    assert ps.aperture_diameters_arcsec == (2.0, 4.0, 6.0)


def test_default_zp_aperture_follows_the_list_but_an_explicit_one_must_be_in_it():
    ps = _load(**{"photometry.aperture_diameters_arcsec": "2,4,8"}).photometry
    assert ps.gaia_zp_aperture_arcsec in (4.0, 8.0)
    with pytest.raises(ConfigError, match="gaia_zp_aperture_arcsec"):
        _load(**{"photometry.gaia_zp_aperture_arcsec": 4.0})


def test_bad_aperture_settings_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="strictly"):
        _load(**{"photometry.aperture_diameters_arcsec": "3,1.5"})
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[photometry]\naperture_radii_arcsec = [1.0]\naperture_diameters_arcsec = [2.0]\n"
    )
    with pytest.raises(ConfigError, match="not both"):
        load_settings(config_file=cfg, env={}, use_user_config=False)


def test_aperture_cards_and_names():
    cards = {k: v for k, v, _ in aperture_cards((1.5, 3.0, 4.5, 6.0, 12.0), 0.5)}
    assert [cards[f"APERD{i}"] for i in range(1, 6)] == [1.5, 3.0, 4.5, 6.0, 12.0]
    assert [cards[f"APERR{i}"] for i in range(1, 6)] == [1.5, 3.0, 4.5, 6.0, 12.0]
    assert flux_unit_from_bunit("adu") == "adu"
    assert flux_unit_from_bunit("electron") == "electron"


def test_catalog_file_path(tmp_path):
    assert catalog_file_path(tmp_path / "a_proc.fits").name == "a_cat.fits"


# -- the catalogue file and the status CSV ---------------------------------


def test_solved_frame_offline_gets_an_uncalibrated_catalogue(tmp_path):
    product, cat, row = _run(tmp_path)
    assert (row["status"], row["zpmeth"], row["photomet"]) == ("ok", "none", "False")
    assert int(row["failflag"]) == (1 << 18) | (1 << 19)
    assert row["fail_bits"] == "FEW_SOURCES;ZP_FAILED"
    assert row["catalog_file"] == str(cat)

    with fits.open(cat) as hdul:
        primary, table = hdul[0].header, hdul["CATALOG"]
        assert hdul[0].data is None
        assert table.columns.names == CONTRACT_COLUMNS
        units = dict(zip(table.columns.names, table.columns.units, strict=True))
        for name in ("FLUX_AUTO", "FLUXERR_APER_5", "BACKGROUND", "FLUX_MAX"):
            assert units[name] == "electron"
        assert units["RA_deg"] == "deg"
        assert units["DEC_ERR_arcsec"] == "arcsec"
        assert primary["RAWFILE"] == "TOO-1.fits"
        assert primary["RAWPATH"].endswith("very_long_directory_name/TOO-1.fits")
        assert primary["PARNUUID"] == "11111111-2222-3333-4444-555555555555"
        assert len(primary["CATUUID"]) == 36
        assert primary["CATUUID"] == row["catalog_uuid"]
        assert "PRODUUID" not in primary
        assert (primary["IMNAXIS1"], primary["IMNAXIS2"]) == (300, 300)
        assert primary["FLUXUNIT"] == "electron"
        for key in ("DATE-OBS", "EXPTIME", "AIRMASS", "FILTER", "OBJECT", "TELESCOP"):
            assert key in primary
        assert [primary[f"APERD{i}"] for i in range(1, 6)] == [1.5, 3.0, 4.5, 6.0, 12.0]
        assert primary["APERR5"] == pytest.approx(12.0)
        assert (primary["ZPMETH"], primary["PHOTOMET"], primary["MAGSYS"]) == (
            "none", False, "INSTRUMENTAL",
        )
        assert "ZP" not in primary
        assert primary["NSOURCES"] == len(STARS)
        assert primary["FAILFLAG"] == 16384 | (1 << 18) | (1 << 19)
        wcs = WCS(primary)
        assert wcs.pixel_to_world_values(10.0, 20.0) == pytest.approx(
            WCS(_header()).pixel_to_world_values(10.0, 20.0)
        )
        data = table.data
        assert len(data) == len(STARS)
        for name in ("MAG_AUTO_CAL", "MAG_APER_CAL_1", "MAGERR_APER_CAL_5", "REFMAG"):
            assert np.all(np.isnan(data[name]))
        assert np.all(data["GAIA_SOURCE_ID"] == -1)
        assert np.all(data["ERRX_IMAGE"] > 0)
        assert np.all(data["ERRY_IMAGE"] < 0.5)
        np.testing.assert_allclose(data["RA_ERR_arcsec"], data["ERRX_IMAGE"] * SCALE, rtol=1e-4)
        np.testing.assert_allclose(data["DEC_ERR_arcsec"], data["ERRY_IMAGE"] * SCALE, rtol=1e-4)
        assert np.all(data["FLUX_APER_5"] > data["FLUX_APER_1"])

    with fits.open(product) as hdul:
        sci = hdul["SCI"].header
        assert sci["FAILFLAG"] == 16384 | (1 << 18) | (1 << 19)
        assert sci["ZPMETH"] == "none"
        assert sci["APERD1"] == 1.5
        # the MEF keeps the vector columns its existing readers use
        assert hdul["CATALOG"].data["FLUX_APER"].shape == (len(STARS), 5)
        assert hdul["CATALOG"].header["APERRAD"] == "0.75,1.5,2.25,3.0,6.0"
        assert hdul["CATALOG"].header["FLUXUNIT"] == "electron"


def test_unsolved_frame_is_skipped_without_a_catalogue_file(tmp_path):
    product, cat, row = _run(tmp_path, solved=False)
    assert not cat.exists()
    assert (row["status"], row["failflag"], row["catalog_file"]) == ("skipped", "0", "")
    with fits.open(product) as hdul:
        assert "CATALOG" in hdul


def test_adu_frame_states_adu_everywhere(tmp_path):
    _product, cat, _row = _run(tmp_path, BUNIT="adu")
    with fits.open(cat) as hdul:
        assert hdul[0].header["FLUXUNIT"] == "adu"
        assert hdul["CATALOG"].columns["FLUX_APER_3"].unit == "adu"


def test_gaia_calibrated_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gaia_zp, "_default_gaia_cone_query", lambda *a, **_k: _fake_gaia(5.0, *a)
    )
    product, cat, row = _run(tmp_path, "--instrument", "t80s", "--catalog-csv")
    assert (row["status"], row["zpmeth"], row["photomet"]) == ("ok", "gaia_phot", "True")
    assert int(row["failflag"]) == 1 << 18
    assert row["catalog_csv"]
    with fits.open(cat) as hdul:
        primary, data = hdul[0].header, hdul["CATALOG"].data
        assert primary["ZP"] == pytest.approx(25.0, abs=0.1)
        assert (primary["ZPCAT"], primary["ZPBAND"], primary["MAGSYS"]) == ("gaia_dr3", "R", "AB")
        assert (primary["ZPNXP"], primary["ZPAPER"], primary["PHOTOMET"]) == (0, 6.0, True)
        assert primary["ZPNSTAR"] >= 10
        assert "ZPCOLB" in primary
        assert "ZPCOLC0" in primary
        radius_px = 3.0 / primary["PIXSCALE"]
        assert primary["LIMMAG5"] == pytest.approx(
            primary["ZP"] - 2.5 * np.log10(5.0 * primary["SKYRMS"] * np.sqrt(np.pi) * radius_px)
        )
        np.testing.assert_allclose(data["MAG_APER_CAL_4"], data["REFMAG"], atol=0.05)
        assert np.all(np.isfinite(data["MAG_AUTO_CAL"]))
        assert np.all(data["GAIA_SOURCE_ID"] >= 7000)
    with fits.open(product) as hdul:
        assert hdul["SCI"].header["ZPABSCAL"] is True
        assert hdul["SCI"].header["ZPMETH"] == "gaia_phot"
        assert "MAG_APER_CAL" in hdul["CATALOG"].columns.names


def test_rerun_drops_the_cards_of_an_earlier_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gaia_zp, "_default_gaia_cone_query", lambda *a, **_k: _fake_gaia(5.0, *a)
    )
    product, _cat, _row = _run(tmp_path, "--instrument", "t80s")
    assert main(
        ["photometry", str(product), "--in-place", "--set", "photometry.abs_calibration=false"]
    ) == 0
    with fits.open(product) as hdul:
        sci = hdul["SCI"].header
        assert sci["ZPMETH"] == "none"
        for key in ("ZP", "ZPABS", "ZPCOLB", "LIMMAG5"):
            assert key not in sci


def test_exception_sets_phot_failed(tmp_path, monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(cli_photometry, "measure_sources", _boom)
    _product, cat, row = _run(tmp_path)
    assert not cat.exists()
    assert (row["status"], row["fail_bits"]) == ("failed", "PHOT_FAILED")
    assert int(row["failflag"]) == 1 << 17


def test_aper_override_moves_the_zp_aperture(tmp_path):
    _product, cat, row = _run(tmp_path, "--aper", "2,4,8")
    assert row["status"] == "ok"
    with fits.open(cat) as hdul:
        assert hdul[0].header["ZPAPER"] in (4.0, 8.0)
        assert "FLUX_APER_3" in hdul["CATALOG"].columns.names
        assert "FLUX_APER_4" not in hdul["CATALOG"].columns.names


# -- aperture correction ----------------------------------------------------

#: Encircled energy of the test stars (Gaussian, sigma 2 px) in the apertures, whose
#: radii in px equal the diameters in arcsec at 0.5 arcsec/px.
_EE = 1.0 - np.exp(-np.array([1.5, 3.0, 4.5, 6.0, 12.0]) ** 2 / 8.0)


def test_aperture_correction_cards_leave_the_columns_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gaia_zp, "_default_gaia_cone_query", lambda *a, **_k: _fake_gaia(5.0, *a)
    )
    product, cat, _row = _run(tmp_path, "--instrument", "t80s", "--set", "photometry.psf=false")
    with fits.open(cat) as hdul:
        primary, data = hdul[0].header, hdul["CATALOG"].data
        assert primary["APCORMT"] == "empirical"
        assert primary["APCORN"] >= 10
        assert primary["APCOR4"] == 0.0
        apcor = np.array([primary[f"APCOR{i}"] for i in range(1, 6)])
        np.testing.assert_allclose(apcor, 2.5 * np.log10(_EE / _EE[3]), atol=0.06)
        assert all(primary[f"APCORE{i}"] >= 0 for i in range(1, 6))
        for i in range(1, 6):
            # the delivered magnitudes carry no correction ...
            np.testing.assert_allclose(
                data[f"MAG_APER_CAL_{i}"] - data[f"MAG_APER_{i}"],
                data["ZPSRC"] - primary["ZPINST"], rtol=0, atol=1e-5,
            )
            # ... which brings every aperture to the reference one
            np.testing.assert_allclose(
                data[f"MAG_APER_CAL_{i}"] + apcor[i - 1], data["MAG_APER_CAL_4"], atol=0.06
            )
    sci = fits.getheader(product, "SCI")
    assert (sci["APCORMT"], sci["APCOR1"]) == ("empirical", apcor[0])
    assert read_catalog(product)[1].apcor == pytest.approx(tuple(apcor))

    (frame,) = json.loads(build_manifest(product.parent).read_text())["frames"]
    assert frame["metrics"]["APCORMT"] == "empirical"
    assert frame["metrics"]["APCOR1"] == pytest.approx(apcor[0])
    assert frame["metrics"]["APCORE1"] is not None
    assert frame["metrics"]["APCORN"] == sci["APCORN"]

    # too few stars and no PSF model: no correction, and the old cards go
    assert main(
        [
            "photometry", str(product), "--in-place", "--set", "photometry.psf=false",
            "--set", "photometry.abs_calibration=false",
            "--set", "photometry.apcor_min_stars=1000",
        ]
    ) == 0
    sci = fits.getheader(product, "SCI")
    assert (sci["APCORMT"], sci["APCORN"]) == ("none", 0)
    assert not [k for k in sci if k.startswith("APCOR") and k not in ("APCORMT", "APCORN")]


# -- per-star reference magnitudes -----------------------------------------


def _xp_frame(ids, *, mag: float = 15.0):
    """The columns gaiaxpy 2.1 really returns: no magnitude error."""
    import pandas as pd

    return pd.DataFrame(
        {
            "source_id": list(ids),
            "Jplus_mag_rJPLUS": [mag] * len(ids),
            "Jplus_flux_rJPLUS": [100.0] * len(ids),
            "Jplus_flux_error_rJPLUS": [1.0] * len(ids),
        }
    )


def test_reference_mags_are_chosen_per_star(tmp_path):
    profile = resolve_profile(name="t80s")
    gaia = _fake_gaia(5.0)
    with_xp = {int(v) for v in gaia["source_id"][:4]}
    mag, err, valid, is_xp, label = gaia_zp.resolve_reference_mags(
        gaia, filter_name="R", profile=profile, cache_dir=tmp_path, cache_key="m",
        xp_generate_fn=lambda ids: _xp_frame([i for i in ids if i in with_xp]),
    )
    assert label == "mixed"
    assert list(is_xp) == [True] * 4 + [False] * (len(STARS) - 4)
    assert np.all(valid)
    assert np.all(mag[:4] == 15.0)
    assert err[0] == pytest.approx(2.5 / np.log(10.0) * 0.01)
    assert err[5] == gaia_zp.GAIA_TRANSFORMS["sdss_r"].rms


def test_xp_cache_only_requests_new_ids(tmp_path):
    asked: list[list[int]] = []

    def generate(ids):
        asked.append(list(ids))
        return _xp_frame([i for i in ids if i != 2])

    for ids in ([1, 2], [1, 2], [1, 2, 3]):
        out = gaia_zp.xp_synthetic_mags(
            ids, "rJPLUS", cache_dir=tmp_path, cache_key="c", generate_fn=generate
        )
    assert asked == [[1, 2], [3]]
    assert sorted(int(v) for v in out["source_id"]) == [1, 2, 3]


@pytest.mark.parametrize(("covered", "method"), [(16, "gaia_xp"), (8, "mixed"), (0, "gaia_phot")])
def test_zpmeth_counts_the_xp_stars(tmp_path, covered, method):
    proc = tmp_path / "f_proc.fits"
    _write_proc(proc)
    out = tmp_path / "out"
    assert main(["photometry", str(proc), "--outdir", str(out), "--instrument", "t80s"]) == 0
    table = Table(fits.getdata(out / proc.name, "CATALOG"))
    header = fits.getheader(out / proc.name, "SCI")
    gaia = _fake_gaia(5.0)
    by_id = dict(zip(gaia["source_id"], np.asarray(gaia["phot_g_mean_mag"]), strict=True))
    bp_rp = BP_RP
    poly = sum(c * bp_rp**k for k, c in enumerate(gaia_zp.GAIA_TRANSFORMS["sdss_r"].coeffs))
    ref = {int(i): by_id[i] - p for i, p in zip(gaia["source_id"], poly, strict=True)}

    def generate(ids):
        import pandas as pd

        if not covered:
            raise ImportError("no XP spectra")
        ids = [i for i in ids if i < 7000 + covered]
        return pd.DataFrame(
            {
                "source_id": ids,
                "Jplus_mag_rJPLUS": [ref[i] for i in ids],
                "Jplus_mag_error_rJPLUS": [0.01] * len(ids),
            }
        )

    gzp, _ = gaia_zp.calibrate_frame(
        table, header=header, wcs=WCS(header), settings=_load(),
        profile=resolve_profile(name="t80s"), gain_e_per_adu=None, scale=SCALE, filter_name="R",
        cache_dir=tmp_path / "cache", query_fn=lambda *_a: gaia,
        xp_generate_fn=generate,
    )
    assert gzp.calibrated
    assert gzp.method == method
    assert (gzp.n_xp == 0) if method == "gaia_phot" else (0 < gzp.n_xp <= gzp.n)


def test_xp_spectra_are_fetched_with_the_archives_current_data_structure(tmp_path, monkeypatch):
    import sys
    import types

    seen: dict = {}

    class _Spectra:
        def to_pandas(self):
            return "spectra"

    def load_data(**kwargs):
        seen.update(kwargs)
        return {"XP_CONTINUOUS_DATAMODEL_GAIA.csv": [_Spectra()]}

    def generate(spectra, **_kwargs):
        seen["generated_from"] = spectra
        return _xp_frame([1, 2])

    archive = types.ModuleType("astroquery.gaia")
    archive.Gaia = types.SimpleNamespace(load_data=load_data)
    xpy = types.ModuleType("gaiaxpy")
    xpy.generate = generate
    xpy.PhotometricSystem = types.SimpleNamespace(JPLUS="jplus")
    monkeypatch.setitem(sys.modules, "astroquery.gaia", archive)
    monkeypatch.setitem(sys.modules, "gaiaxpy", xpy)

    out = gaia_zp.xp_synthetic_mags([1, 2], "rJPLUS", cache_dir=tmp_path, cache_key="d")
    assert seen["data_structure"] == "DATAMODEL_GAIA"
    assert seen["retrieval_type"] == "XP_CONTINUOUS"
    assert seen["ids"] == [1, 2]
    assert seen["generated_from"] == "spectra"
    assert list(out["xp_mag"]) == [15.0, 15.0]


# -- recovering instrumental photometry (contract section 5a) --------------


def _gaia_with_terms(*_args) -> Table:
    """Reference mags with a BP-RP slope and a gradient in x and y; the last two
    stars are missing, so two sources have no Gaia colour."""
    table = _fake_gaia(5.0)
    xs = np.array([s[0] - SHAPE[1] / 2 for s in STARS]) / (SHAPE[1] / 2)
    ys = np.array([s[1] - SHAPE[0] / 2 for s in STARS]) / (SHAPE[0] / 2)
    extra = 0.08 * (BP_RP - 0.9) + 0.03 * xs - 0.02 * ys
    for name in ("phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"):
        table[name] = table[name] + extra
    return table[:-2]


def _fake_psf(_sci, _err, _dq, table, *, ps, **_kwargs) -> PsfStage:
    """PSF columns without SExtractor/PSFEx: the largest aperture's flux, scaled."""
    out = table.copy()
    flux = 1.1 * np.asarray(table["FLUX_APER"], dtype=float)[:, -1]
    out["FLUX_PSF"] = flux.astype(np.float32)
    out["FLUXERR_PSF"] = (0.01 * flux).astype(np.float32)
    out["MAG_PSF"] = (ps.instrumental_zp - 2.5 * np.log10(flux)).astype(np.float32)
    out["MAGERR_PSF"] = np.full(len(out), 0.0109, dtype=np.float32)
    out["FLAGS_PSF"] = np.zeros(len(out), dtype=np.int32)
    return PsfStage(out, {"psf_soft": "psfex"}, False)


def _source_zp(header, data, zp: str, colb: str, colc0: str, surface: str) -> np.ndarray:
    """The per-source zero point from the header alone, as the contract writes it."""
    nx, ny = header["IMNAXIS1"], header["IMNAXIS2"]
    xs = (data["X_IMAGE"] - 1.0 - nx / 2) / (nx / 2)
    ys = (data["Y_IMAGE"] - 1.0 - ny / 2) / (ny / 2)
    terms = [xs, ys, xs**2, xs * ys, ys**2][: {0: 0, 1: 2, 2: 5}[header["ZPSURFO"]]]
    total = header[zp] + sum(header[f"{surface}{i:02d}"] * t for i, t in enumerate(terms))
    colour = data["BP_RP_ZP"].astype(float)
    return total + np.where(np.isfinite(colour), header[colb] * (colour - header[colc0]), 0.0)


@pytest.mark.parametrize("order", [1, 2])
def test_instrumental_photometry_is_recovered_from_the_catalogue_alone(
    tmp_path, monkeypatch, order
):
    monkeypatch.setattr(
        gaia_zp, "_default_gaia_cone_query", lambda *a, **_k: _gaia_with_terms(*a)
    )
    monkeypatch.setattr(cli_photometry, "measure_psf", _fake_psf)
    monkeypatch.setattr(cli_photometry, "psf_tools_missing", lambda: None)
    product, cat, row = _run(
        tmp_path, "--instrument", "t80s", "--zp", "21.5",
        "--set", f"photometry.gaia_zp_surface_order={order}",
    )
    assert (row["status"], row["photomet"]) == ("ok", "True")

    with fits.open(cat) as hdul:
        h, data = hdul[0].header, hdul["CATALOG"].data
        assert (h["ZPINST"], h["ZPCOLNM"], h["ZPSURFO"]) == (21.5, "BP-RP", order)
        n_coef = {1: 2, 2: 5}[order]
        for prefix in ("ZPSF", "ZPPS"):
            assert f"{prefix}{n_coef - 1:02d}" in h
            assert f"{prefix}{n_coef:02d}" not in h
        assert abs(h["ZPCOLB"]) > 0.02
        assert abs(h["ZPPCOLB"]) > 0.02
        assert np.sum(data["GAIA_SOURCE_ID"] == -1) == 2
        np.testing.assert_array_equal(
            np.isnan(data["BP_RP_ZP"]), data["GAIA_SOURCE_ID"] == -1
        )

        aper = _source_zp(h, data, "ZP", "ZPCOLB", "ZPCOLC0", "ZPSF")
        psf = _source_zp(h, data, "ZPPSF", "ZPPCOLB", "ZPPCOLC0", "ZPPS")
        np.testing.assert_allclose(data["ZPSRC"], aper, rtol=0, atol=1e-5)
        np.testing.assert_allclose(data["ZPSRC_PSF"], psf, rtol=0, atol=1e-5)

        kinds = [("AUTO", "", aper, "ZPERR"), ("PSF", "", psf, "ZPPSFERR")]
        kinds += [("APER", f"_{i}", aper, "ZPERR") for i in range(1, 6)]
        for kind, index, zp_source, err_card in kinds:
            flux = data[f"FLUX_{kind}{index}"].astype(float)
            mag, cal = data[f"MAG_{kind}{index}"], data[f"MAG_{kind}_CAL{index}"]
            assert np.all(np.isfinite(cal))
            instrumental = -2.5 * np.log10(flux)
            np.testing.assert_allclose(mag, h["ZPINST"] + instrumental, rtol=0, atol=1e-5)
            np.testing.assert_allclose(cal, zp_source + instrumental, rtol=0, atol=1e-5)
            np.testing.assert_allclose(
                data[f"MAGERR_{kind}_CAL{index}"],
                np.hypot(data[f"MAGERR_{kind}{index}"], h[err_card]),
                rtol=0, atol=1e-5,
            )

    # the MEF product carries the same terms, readable back through CatalogMetrics
    _table, metrics = read_catalog(product)
    assert metrics.zp_inst == 21.5
    assert len(metrics.zp_surf) == len(metrics.zp_psf_surf) == n_coef
    assert fits.getheader(product, "SCI")["ZPPS00"] == metrics.zp_psf_surf[0]

    # a rerun without calibration leaves none of the terms behind
    assert main(
        ["photometry", str(product), "--in-place", "--set", "photometry.abs_calibration=false"]
    ) == 0
    sci = fits.getheader(product, "SCI")
    for key in ("ZPSURFO", "ZPSF00", "ZPPS00", "ZPPCOLB", "ZPPCOLC0", "ZPCOLNM"):
        assert key not in sci
    assert sci["ZPINST"] == 20.0


def test_surface_coefficients_round_trip_through_a_header():
    metrics = CatalogMetrics(
        zp_surfo=2, zp_surf=(0.1, -0.2, 0.3, -0.4, 0.5), zp_psf_surf=(0.01, 0.02)
    )
    assert CatalogMetrics.from_header(metrics.to_header()) == metrics
