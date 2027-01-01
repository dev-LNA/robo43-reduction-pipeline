"""The persistent, sky-tiled Gaia cache (``robo43.photometry.gaia_cache``), offline.

Every query is a fake: a synthetic sky whose ``source_id`` values carry the right
HEALPix tile, as Gaia DR3's do.
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.table import Table

from robo43.config import PhotometrySettings, Settings
from robo43.photometry import gaia_cache as gc
from robo43.photometry import gaia_zp
from tests.test_cli_photometry import _reset_logging  # noqa: F401 -- autouse fixture
from tests.test_gaia_zp import _profile, _sci_header, _settings, _synthetic_catalog

RA0, DEC0 = 100.0, -30.0


def _ids_for(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Gaia-like source ids: the level-8 tile of the position times the tile span, plus a count."""
    pix = np.asarray(gc._healpix().lonlat_to_healpix(ra * u.deg, dec * u.deg), dtype=np.int64)
    return pix * gc._IDS_PER_TILE + np.arange(len(ra), dtype=np.int64) + 1


def _sky(n: int = 400, *, radius: float = 0.5, seed: int = 1) -> Table:
    rng = np.random.default_rng(seed)
    ra = RA0 + rng.uniform(-radius, radius, n) / np.cos(np.radians(DEC0))
    dec = DEC0 + rng.uniform(-radius, radius, n)
    g = rng.uniform(10.0, 18.0, n)
    return Table(
        {
            "source_id": _ids_for(ra, dec),
            "ra": ra,
            "dec": dec,
            "ref_epoch": np.full(n, 2016.0),
            "pmra": np.zeros(n),
            "pmdec": np.zeros(n),
            "phot_g_mean_mag": g,
            "phot_bp_mean_mag": g + 0.3,
            "phot_rp_mean_mag": g - 0.3,
            "ruwe": np.ones(n),
            "phot_bp_rp_excess_factor": np.full(n, 1.1),
            "duplicated_source": np.zeros(n, dtype=bool),
            "has_xp_continuous": g < 17.5,
        }
    )


class FakeTiles:
    """A tile query over a synthetic sky that counts its calls."""

    def __init__(self, sky: Table, fail: set[int] | None = None, *, offline: bool = False) -> None:
        self.sky = sky
        self.fail = fail or set()
        self.offline = offline
        self.calls: list[int] = []

    def __call__(self, pix: int, gmax: float, _timeout: float) -> Table:
        self.calls.append(pix)
        if self.offline or pix in self.fail:
            raise RuntimeError("ABORTED")
        ids = np.asarray(self.sky["source_id"], dtype=np.int64)
        g = np.asarray(self.sky["phot_g_mean_mag"], dtype=float)
        return self.sky[(gc.tile_of(ids) == pix) & (g < gmax)]


def _xp_frame(ids: list[int]) -> pd.DataFrame:
    """The archive's XP DataFrame shape: array columns as ``"(a, b, ...)"`` text."""
    rows = []
    for k, sid in enumerate(ids):
        row = {"source_id": sid}
        for name in gc.XP_SCALAR_COLUMNS:
            row[name] = float(k + 1)
        for name in gc.XP_ARRAY_COLUMNS:
            n = 1485 if name.endswith("correlations") else 55
            row[name] = "(" + ", ".join(f"{sid % 97 + j * 0.5}" for j in range(n)) + ")"
        rows.append(row)
    return pd.DataFrame(rows)


class FakeXp:
    """An XP query that knows spectra for ``have`` only and counts its batches."""

    def __init__(self, have: set[int]) -> None:
        self.have = have
        self.batches: list[list[int]] = []

    def __call__(self, ids: list[int]) -> pd.DataFrame:
        self.batches.append(list(ids))
        found = [s for s in ids if s in self.have]
        if not found:
            raise ValueError("no XP continuous spectra returned for the requested sources")
        return _xp_frame(found)


# -- geometry ----------------------------------------------------------------


def test_tile_of_matches_the_source_id_range():
    lo, hi = gc.tile_id_range(529936)
    assert gc.tile_of(lo) == gc.tile_of(hi - 1) == 529936
    assert gc.tile_of(hi) == 529937


def test_tiles_for_cone_cover_every_star_in_the_cone():
    sky = _sky(2000, radius=0.6)
    tiles = set(gc.tiles_for_cone(RA0, DEC0, 0.4))
    sep = np.hypot((sky["ra"] - RA0) * np.cos(np.radians(DEC0)), sky["dec"] - DEC0)
    inside = np.asarray(sky["source_id"][sep < 0.39], dtype=np.int64)
    assert {int(p) for p in gc.tile_of(inside)} <= tiles


def test_cone_radius_for_area_is_the_half_diagonal():
    assert gc.cone_radius_for_area(2.0) == pytest.approx(1.0)


# -- stars ---------------------------------------------------------------------


def test_stars_fetch_each_tile_once_and_cut_to_the_cone(tmp_path):
    sky = _sky()
    fake = FakeTiles(sky)
    cache = gc.GaiaCache(tmp_path, tile_query=fake)
    stars = cache.stars(RA0, DEC0, 0.3, gmax=17.0)
    n_tiles = len(gc.tiles_for_cone(RA0, DEC0, 0.3))
    assert len(fake.calls) == n_tiles
    assert stars.colnames == list(gc.STAR_COLUMNS)
    assert np.all(np.asarray(stars["phot_g_mean_mag"]) < 17.0)
    sep = np.hypot((stars["ra"] - RA0) * np.cos(np.radians(DEC0)), stars["dec"] - DEC0)
    assert np.all(sep <= 0.3 * 1.001)

    again = gc.GaiaCache(tmp_path, tile_query=FakeTiles(sky, offline=True))
    assert len(again.stars(RA0, DEC0, 0.3, gmax=17.0)) == len(stars)  # no query at all
    assert len(again.stars(RA0, DEC0, 0.3, gmax=16.0)) < len(stars)  # shallower: reused


def test_a_deeper_limit_fetches_the_tile_again(tmp_path):
    sky = _sky()
    gc.GaiaCache(tmp_path, tile_query=FakeTiles(sky)).stars(RA0, DEC0, 0.2, gmax=16.0)
    deeper = FakeTiles(sky)
    stars = gc.GaiaCache(tmp_path, tile_query=deeper).stars(RA0, DEC0, 0.2, gmax=17.5)
    assert deeper.calls
    assert np.asarray(stars["phot_g_mean_mag"]).max() > 16.0


def test_an_empty_tile_is_cached_too(tmp_path):
    empty = FakeTiles(_sky(0))
    gc.GaiaCache(tmp_path, tile_query=empty).stars(RA0, DEC0, 0.1, gmax=17.0)
    second = FakeTiles(_sky(0))
    assert len(gc.GaiaCache(tmp_path, tile_query=second).stars(RA0, DEC0, 0.1, gmax=17.0)) == 0
    assert second.calls == []


def test_a_missing_tile_without_fetch_raises(tmp_path):
    with pytest.raises(LookupError):
        gc.GaiaCache(tmp_path, tile_query=FakeTiles(_sky())).stars(
            RA0, DEC0, 0.1, gmax=17.0, fetch=False
        )


def test_ensure_tiles_reports_a_failed_tile_and_keeps_the_rest(tmp_path):
    tiles = gc.tiles_for_cone(RA0, DEC0, 0.3)
    cache = gc.GaiaCache(tmp_path, tile_query=FakeTiles(_sky(), fail={tiles[0]}))
    report = cache.ensure_tiles(tiles, gmax=17.0)
    assert report.failed == [tiles[0]]
    assert report.fetched == len(tiles) - 1
    assert not cache.star_path(tiles[0]).exists()
    assert cache.ensure_tiles(tiles[1:], gmax=17.0).cached == len(tiles) - 1


# -- XP spectra ------------------------------------------------------------------


def test_xp_lookup_stores_spectra_and_no_spectrum_answers(tmp_path):
    sky = _sky()
    ids = [int(s) for s in sky["source_id"][:5]]
    fake = FakeXp(have=set(ids[:3]))
    cache = gc.GaiaCache(tmp_path, xp_query=fake)
    spectra, answered = cache.xp_lookup(ids, batch=2)
    assert [len(b) for b in fake.batches] == [2, 2, 1]
    assert answered == set(ids)
    assert sorted(spectra["source_id"]) == sorted(ids[:3])
    row = spectra[spectra["source_id"] == ids[0]].iloc[0]
    assert row["bp_coefficients"].shape == (55,)
    assert row["rp_coefficient_correlations"].shape == (1485,)
    assert row["bp_coefficients"][1] == pytest.approx(ids[0] % 97 + 0.5)

    none = FakeXp(have=set())
    spectra2, answered2 = gc.GaiaCache(tmp_path, xp_query=none).xp_lookup(ids)
    assert none.batches == []
    assert answered2 == set(ids)
    assert len(spectra2) == 3


def test_xp_fill_stops_at_its_deadline_and_resumes(tmp_path):
    ids = [int(s) for s in _sky()["source_id"][:4]]
    late = FakeXp(have=set(ids))
    _, answered = gc.GaiaCache(tmp_path, xp_query=late).xp_lookup(
        ids, deadline=time.monotonic() - 1.0
    )
    assert late.batches == []
    assert answered == set()
    resumed = FakeXp(have=set(ids))
    _, answered = gc.GaiaCache(tmp_path, xp_query=resumed).xp_lookup(ids, batch=10)
    assert answered == set(ids)


def test_a_failed_xp_batch_keeps_the_batches_before_it(tmp_path):
    ids = [int(s) for s in _sky()["source_id"][:4]]
    calls = []

    def flaky(chunk):
        calls.append(chunk)
        if len(calls) > 1:
            raise ConnectionResetError("reset by peer")
        return _xp_frame(chunk)

    _, answered = gc.GaiaCache(tmp_path, xp_query=flaky).xp_lookup(ids, batch=2)
    assert answered == set(ids[:2])


def test_xp_candidates_are_brightest_first_and_skip_known(tmp_path):
    sky = _sky()
    tiles = gc.tiles_for_cone(RA0, DEC0, 0.3)
    cache = gc.GaiaCache(tmp_path, tile_query=FakeTiles(sky), xp_query=FakeXp(set()))
    cache.ensure_tiles(tiles, gmax=17.0)
    ids = cache.xp_candidates(tiles, gmax=17.0)
    g = dict(
        zip(np.asarray(sky["source_id"]).tolist(), np.asarray(sky["phot_g_mean_mag"]), strict=True)
    )
    mags = [g[s] for s in ids]
    assert mags == sorted(mags)
    assert all(m < 17.0 for m in mags)
    cache.xp_lookup(ids[:3])
    assert cache.xp_candidates(tiles, gmax=17.0) == ids[3:]


# -- configuration and calibration -------------------------------------------


def test_the_cache_root_is_not_in_pipecfg():
    base = Settings()
    moved = Settings(photometry=PhotometrySettings(gaia_cache_root="/ssdsto1/data/gaia_cache"))
    assert base.config_hash() == moved.config_hash()
    assert "gaia_cache_root" not in moved.hashed_payload()["photometry"]


def _catalog_sky(catalog: Table, *, true_zp: float) -> Table:
    """Gaia stars at the catalogue's positions, G = MAG_AUTO + true_zp, tile-consistent ids."""
    ra = np.asarray(catalog["ALPHA_J2000"], dtype=float)
    dec = np.asarray(catalog["DELTA_J2000"], dtype=float)
    g = np.asarray(catalog["MAG_AUTO"], dtype=float) + true_zp
    n = len(catalog)
    return Table(
        {
            "source_id": _ids_for(ra, dec),
            "ra": ra,
            "dec": dec,
            "ref_epoch": np.full(n, 2016.0),
            "pmra": np.zeros(n),
            "pmdec": np.zeros(n),
            "phot_g_mean_mag": g,
            "phot_bp_mean_mag": g + 0.3,
            "phot_rp_mean_mag": g - 0.3,
            "ruwe": np.ones(n),
            "phot_bp_rp_excess_factor": np.full(n, 1.1),
            "duplicated_source": np.zeros(n, dtype=bool),
        }
    )


def test_calibrate_frame_takes_its_stars_from_the_store(tmp_path):
    profile = _profile(gaia_transform={"R": "sdss_r"})
    settings = _settings(
        zp_min_stars=5, zp_rms_max=0.1, zp_sigma_clip=3.0,
        gaia_zp_refmag_max=100.0, gaia_gmax=100.0,
    )
    catalog = _synthetic_catalog(60, seed=3)
    fake = FakeTiles(_catalog_sky(catalog, true_zp=24.0))
    store = gc.GaiaCache(tmp_path / "cache", tile_query=fake)

    def calibrate(store):
        return gaia_zp.calibrate_frame(
            catalog, header=_sci_header(), wcs=None, settings=settings, profile=profile,
            gain_e_per_adu=None, scale=0.55, filter_name="R", cache_dir=tmp_path / "run",
            store=store,
        )

    gzp, _ = calibrate(store)
    assert gzp.calibrated
    assert gzp.zp == pytest.approx(24.0 + settings.photometry.instrumental_zp, abs=0.05)
    assert fake.calls
    offline = gc.GaiaCache(tmp_path / "cache", tile_query=FakeTiles(Table(), offline=True))
    gzp2, _ = calibrate(offline)
    assert gzp2.zp == pytest.approx(gzp.zp)
    assert not (tmp_path / "run").exists() or not list((tmp_path / "run").glob("gaia_*.fits"))


def test_xp_synthetic_mags_from_the_store_records_only_answered_ids(tmp_path, monkeypatch):
    ids = [int(s) for s in _sky()["source_id"][:3]]
    with_xp, without_xp, unanswered = ids
    store = gc.GaiaCache(tmp_path / "cache", xp_query=FakeXp(have={with_xp}))
    store.xp_lookup([with_xp, without_xp])  # the third is never answered

    def fake_generate(df, **_kw):
        return pd.DataFrame(
            {
                "source_id": df["source_id"],
                "Jplus_mag_rSDSS": np.full(len(df), 15.0),
                "Jplus_flux_rSDSS": np.full(len(df), 1.0),
                "Jplus_flux_error_rSDSS": np.full(len(df), 0.01),
            }
        )

    # conftest blocks the real gaiaxpy (offline tests): a stand-in module.
    fake_gaiaxpy = types.ModuleType("gaiaxpy")
    fake_gaiaxpy.generate = fake_generate
    fake_gaiaxpy.PhotometricSystem = types.SimpleNamespace(JPLUS="JPLUS")
    monkeypatch.setitem(sys.modules, "gaiaxpy", fake_gaiaxpy)
    offline = gc.GaiaCache(tmp_path / "cache", xp_query=FakeXp(have=set()))
    out = gaia_zp.xp_synthetic_mags(
        ids, "rSDSS", cache_dir=tmp_path / "run", cache_key="k", store=offline, timeout_s=0.0
    )
    got = {int(s): m for s, m in zip(out["source_id"], out["xp_mag"], strict=True)}
    assert got[with_xp] == pytest.approx(15.0)
    assert np.isnan(got[without_xp])
    assert unanswered not in got


# -- CLI -----------------------------------------------------------------------


def test_cli_fills_tiles_and_xp_then_finds_everything_cached(tmp_path, monkeypatch, capsys):
    from robo43.cli.main import main

    sky = _sky()
    fake = FakeTiles(sky)
    monkeypatch.setitem(gc._TILE_SERVICES, "esa", fake)
    monkeypatch.setitem(gc._TILE_SERVICES, "vizier", fake)
    xp = FakeXp(have={int(s) for s in sky["source_id"]})
    monkeypatch.setattr(gc, "_default_xp_query", xp)
    root = tmp_path / "gaia"
    argv = [
        "gaiacache", "--root", str(root), "--cone", str(RA0), str(DEC0), "0.2",
        "--set", "photometry.gaia_catalog=esa", "--xp", "--xp-batch", "50",
    ]
    assert main(argv) == 0
    first = capsys.readouterr().out
    n_tiles = len(gc.tiles_for_cone(RA0, DEC0, 0.2))
    assert f"{n_tiles} fetched" in first
    assert "0 still to fetch" in first
    assert len(list(root.rglob("stars/**/*.fits"))) == n_tiles

    fake.calls.clear()
    xp.batches.clear()
    assert main(argv) == 0
    assert f"{n_tiles} cached, 0 fetched" in capsys.readouterr().out
    assert fake.calls == [] and xp.batches == []


def test_cli_without_a_root_is_an_error():
    from robo43.cli.main import main

    assert main(["gaiacache", "--center", "10", "-20"]) != 0
