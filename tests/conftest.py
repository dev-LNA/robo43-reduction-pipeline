"""Shared pytest fixtures for the test suite."""

import sys

import pytest

from robo43.config import load_settings
from robo43.photometry import gaia_zp
from tests.fixtures.make_synthetic import make_synthetic_night


@pytest.fixture(autouse=True)
def _no_gaia_network(monkeypatch):
    """No test reaches a live Gaia service (the calibration is on by default):
    the cone query fails and ``gaiaxpy`` looks not installed."""

    def _offline(*_args, **_kwargs):
        raise ConnectionError("network access is disabled in tests")

    monkeypatch.setattr(gaia_zp, "_default_gaia_cone_query", _offline)
    monkeypatch.setitem(sys.modules, "gaiaxpy", None)


@pytest.fixture
def synthetic_night(tmp_path):
    make_synthetic_night(tmp_path, instrument="robo43", seed=0)
    return tmp_path


@pytest.fixture
def synthetic_night_synth2(tmp_path):
    make_synthetic_night(tmp_path, instrument="synth2", seed=0)
    return tmp_path


@pytest.fixture
def synthetic_night_stripped(tmp_path):
    make_synthetic_night(
        tmp_path, instrument="robo43", seed=0, strip=("gain", "pixel_scale", "filter")
    )
    return tmp_path


@pytest.fixture
def default_settings():
    return load_settings(use_user_config=False, env={})
