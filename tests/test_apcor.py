"""The aperture correction (docs/CONTRACT_lnapgdb.md section 5a) on synthetic catalogues."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table, vstack

from robo43.config import load_settings
from robo43.exceptions import ConfigError
from robo43.photometry.apcor import aperture_correction
from robo43.products.catalog import CatalogMetrics, clear_photometry_cards

DIAMETERS = (1.5, 3.0, 4.5, 6.0, 12.0)
SCALE = 0.5
#: Flux of a star in each aperture, relative to the 6 arcsec one.
FRACTIONS = np.array([0.30, 0.60, 0.85, 1.0, 1.08])
EXPECTED = 2.5 * np.log10(FRACTIONS)
#: The contaminants of the selection tests miss much more in the small apertures.
EXTENDED = np.array([0.05, 0.2, 0.5, 1.0, 1.6])


def _table(n: int, *, fractions=FRACTIONS, y0: float = 0.0, seed: int = 1, **columns) -> Table:
    """``n`` isolated point sources; ``columns`` overrides a column with one value."""
    rng = np.random.default_rng(seed)
    total = rng.uniform(1e4, 1e5, n)
    flux = total[:, None] * np.asarray(fractions) * (1 + rng.normal(0, 0.003, (n, 5)))
    table = Table(
        {
            "X_IMAGE": 100.0 * (np.arange(n) % 10 + 1),
            "Y_IMAGE": y0 + 100.0 * (np.arange(n) // 10 + 1),
            "FLAGS": np.zeros(n, np.int32),
            "NIMAFLAGS_ISO": np.zeros(n, np.int32),
            "FLUX_APER": flux,
            "FLUXERR_APER": flux / 500.0,
            "MAG_APER": 20.0 - 2.5 * np.log10(flux),
            "FLUX_AUTO": 1.05 * total,
            "FLUXERR_AUTO": total / 500.0,
            "MAG_AUTO": 20.0 - 2.5 * np.log10(1.05 * total),
            "FLUX_RADIUS": np.full(n, 2.0),
            "SPREAD_PSF": np.zeros(n),
            "GAIA_SOURCE_ID": np.full(n, -1, np.int64),
        }
    )
    for name, value in columns.items():
        table[name] = np.full(table[name].shape, value, table[name].dtype)
    return table


def _correct(table: Table, **kwargs):
    options = {
        "diameters": DIAMETERS, "reference": 6.0, "scale": SCALE, "min_stars": 10, "sigma": 3.0,
    }
    return aperture_correction(table, **{**options, **kwargs})


def test_known_flux_fractions_are_recovered():
    table = _table(40)
    table["MAG_APER"][0] -= np.array([1.0, 0.5, 0.2, 0.0, 0.0])  # one outlier, clipped
    result = _correct(table)
    assert result.method == "empirical"
    assert 30 <= result.n <= 39
    np.testing.assert_allclose(result.values, EXPECTED, atol=0.003)
    assert result.values[3] == 0.0
    assert result.errors[3] == 0.0
    assert all(0 < result.errors[i] < 0.002 for i in (0, 1, 2, 4))
    assert result.values[0] < 0 < result.values[4]


@pytest.mark.parametrize(
    "columns",
    [
        {"FLAGS": 4},
        {"FLAGS": 1},
        {"NIMAFLAGS_ISO": 3},
        {"SPREAD_PSF": -0.5},
        {"FLUXERR_APER": 1e5},
    ],
    ids=["saturated", "neighbour-flag", "bad-pixel", "extended", "low-snr"],
)
def test_contaminants_are_left_out(columns):
    bad = _table(60, fractions=EXTENDED, y0=2000.0, seed=2, **columns)
    result = _correct(vstack([_table(20), bad]))
    assert (result.method, result.n <= 20) == ("empirical", True)
    np.testing.assert_allclose(result.values, EXPECTED, atol=0.003)


def test_stars_with_a_close_detection_are_left_out():
    crowded = _table(30, fractions=EXTENDED, y0=2000.0, seed=2)
    # A faint, flagged detection 10 px (5 arcsec) away: inside the 6 arcsec radius.
    companions = _table(30, y0=2000.0, seed=3, FLAGS=2)
    companions["X_IMAGE"] += 10.0
    result = _correct(vstack([_table(20), crowded, companions]))
    assert result.n <= 20
    np.testing.assert_allclose(result.values, EXPECTED, atol=0.003)


def test_without_spread_psf_the_size_cut_removes_extended_sources():
    galaxies = _table(40, fractions=EXTENDED, y0=2000.0, seed=2, FLUX_RADIUS=6.0)
    table = vstack([_table(20), galaxies])
    table["SPREAD_PSF"] = np.nan
    for frame in (table, table[[c for c in table.colnames if c != "SPREAD_PSF"]]):
        np.testing.assert_allclose(_correct(frame).values, EXPECTED, atol=0.003)


def test_gaia_matches_are_preferred_when_there_are_enough():
    others = _table(60, fractions=EXTENDED, y0=2000.0, seed=2)
    table = vstack([_table(20, GAIA_SOURCE_ID=7), others])
    np.testing.assert_allclose(_correct(table).values, EXPECTED, atol=0.003)
    # too few matches: all point sources count
    assert _correct(table, min_stars=30).n > 30


def test_a_failed_psf_fit_does_not_disqualify():
    assert _correct(_table(20, FLAGS=128)).n >= 15


def test_auto_reference():
    result = _correct(_table(30), reference=0.0)
    np.testing.assert_allclose(
        result.values, 2.5 * np.log10(FRACTIONS / 1.05), atol=0.003
    )
    assert all(v != 0.0 for v in result.values)


def test_too_few_stars_falls_back_to_the_curve_of_growth():
    result = _correct(_table(9), psf_energy=FRACTIONS / 1.1)
    assert (result.method, result.n, result.errors) == ("psf_cog", 0, ())
    np.testing.assert_allclose(result.values, EXPECTED, atol=1e-12)
    # apertures beyond the model are left out ...
    energy = (*(FRACTIONS[:4] / 1.1), np.nan)
    assert len(_correct(_table(9), psf_energy=energy).values) == 4
    # ... and without the reference one there is nothing to refer to
    energy = (*(FRACTIONS[:3] / 1.1), np.nan, np.nan)
    assert _correct(_table(9), psf_energy=energy).method == "none"


@pytest.mark.parametrize(
    "kwargs", [{}, {"reference": 0.0, "psf_energy": FRACTIONS}], ids=["no-psf", "auto"]
)
def test_too_few_stars_without_a_fallback(kwargs):
    result = _correct(_table(9), **kwargs)
    assert (result.method, result.values, result.errors, result.n) == ("none", (), (), 0)


def test_empty_table():
    assert _correct(_table(10)[:0]).method == "none"


def test_cards_round_trip_and_are_cleared():
    metrics = CatalogMetrics(
        apcor=(-0.5, -0.2, -0.1, 0.0, 0.05), apcor_err=(0.01, 0.01, 0.01, 0.0, 0.02),
        apcor_n=25, apcor_meth="empirical",
    )
    header = metrics.to_header()
    assert (header["APCOR1"], header["APCOR5"], header["APCORE5"]) == (-0.5, 0.05, 0.02)
    assert (header["APCORN"], header["APCORMT"]) == (25, "empirical")
    assert "APCOR0" not in header
    assert CatalogMetrics.from_header(header) == metrics
    clear_photometry_cards(header)
    assert not [key for key in header if key.startswith("APCOR")]


def test_min_stars_setting():
    def load(value=None):
        cli = {} if value is None else {"photometry.apcor_min_stars": value}
        return load_settings(cli=cli, env={}, use_user_config=False).photometry

    assert load().apcor_min_stars == 10
    with pytest.raises(ConfigError, match="apcor_min_stars"):
        load(1)
