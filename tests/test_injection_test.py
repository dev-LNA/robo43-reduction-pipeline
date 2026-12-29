"""The injection, placement, matching and completeness logic of scripts/injection_test.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "injection_test.py"
_SPEC = importlib.util.spec_from_file_location("injection_test", _SCRIPT)
it = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(it)


class _Gaussian:
    """Stand-in PSF model: a sampled Gaussian centred at the requested sub-pixel position."""

    def stamp(self, x, y):
        grid = np.arange(-8, 9, dtype=float)
        dx = grid - (x - round(x))
        dy = grid - (y - round(y))
        image = np.exp(-(dx[None, :] ** 2 + dy[:, None] ** 2) / (2 * 1.7**2))
        return image / image.sum()


def test_inject_adds_flux_noise_and_variance_at_the_position():
    sci = np.zeros((64, 64), dtype=np.float32)
    err = np.full((64, 64), 3.0, dtype=np.float32)
    xy = np.array([[30.4, 20.7]])
    out, out_err = it.inject(sci, err, _Gaussian(), xy, [1e5], np.random.default_rng(1))
    assert out.sum() == pytest.approx(1e5, rel=0.01)
    assert (out_err**2 - err**2).sum() == pytest.approx(1e5, rel=1e-3)
    yy, xx = np.indices(out.shape)
    assert (out * xx).sum() / out.sum() == pytest.approx(30.4, abs=0.05)
    assert (out * yy).sum() / out.sum() == pytest.approx(20.7, abs=0.05)
    assert not sci.any()  # the input is left alone


def test_place_positions_keeps_clear_of_sources_fakes_and_bad_pixels():
    bad = np.zeros((300, 300), dtype=bool)
    bad[:, 150:160] = True
    sources = np.array([[50.0, 50.0], [220.0, 220.0]])
    xy = it.place_positions(
        bad.shape, 80, sources, bad, rng=np.random.default_rng(2),
        min_sep_source=20.0, min_sep_fake=12.0, margin=15, bad_radius=5.0,
    )  # fmt: skip
    assert len(xy) == 80
    assert xy.min() >= 15 and xy.max() <= 284
    assert pdist(xy).min() >= 12.0
    assert np.hypot(*(xy[:, None, :] - sources[None]).T).min() >= 20.0
    assert not ((xy[:, 0] > 145.0) & (xy[:, 0] < 164.0)).any()


def test_match_positions_is_one_to_one_nearest_first():
    true = np.array([[10.0, 10.0], [11.0, 10.0], [40.0, 40.0]])
    detected = np.array([[10.9, 10.0], [np.nan, np.nan], [80.0, 80.0]])
    assert list(it.match_positions(true, detected, 1.2)) == [-1, 0, -1]


def test_completeness_helpers():
    assert it.corrected_fraction(0.55, 0.1) == pytest.approx(0.5)
    fit = it.decreasing_fit(np.array([1.0, 0.8, 0.9, 0.2]), np.ones(4))
    assert fit == pytest.approx([1.0, 0.85, 0.85, 0.2])
    mags = np.array([10.0, 10.5, 11.0, 11.5])
    values = np.array([1.0, 0.8, 0.4, 0.1])
    assert it.completeness_level(mags, values, 0.5) == pytest.approx(10.875)
    assert np.isnan(it.completeness_level(mags, values * 0.4, 0.5))


def test_draw_magnitudes_stays_in_range():
    mags = it.draw_magnitudes(5000, 15.0, np.random.default_rng(3))
    low, high = it.BRIGHT_RANGE[0], it.FAINT_RANGE[1]
    assert mags.min() >= 15.0 + low and mags.max() <= 15.0 + high
    faint = np.mean(mags >= 15.0 + it.FAINT_RANGE[0])
    assert faint == pytest.approx(it.FAINT_FRACTION, abs=0.02)


def test_artefact_columns_finds_a_defective_column():
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.uniform(0, 3000, 200), np.full(30, 171.2), [np.nan]])
    columns = it.artefact_columns(x)
    assert 171 in columns and columns.size <= 3
    keep = it.off_columns(np.array([170.0, 171.0, 180.0]), columns)
    assert list(keep) == [False, False, True]
