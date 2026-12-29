"""The instrument profile's astrometric residual-RMS limit (``[instrument.astrometry]``)."""

from __future__ import annotations

import csv
import logging

import pytest

import robo43.cli.astrometry as cli_astrometry
from robo43.astrometry.solve import _unsolved
from robo43.cli.main import main
from robo43.config import load_settings
from robo43.instruments.profile import resolve_profile
from robo43.logging_setup import ROOT_LOGGER_NAME
from robo43.products.coadd import profile_rms_max, rms_limit
from tests.fixtures.synthetic_proc import noisy_frame, write_proc

KEY = "astrometry.rms_max_arcsec"
T80S_CARDS = {"TELESCOP": "T80S", "INSTRUME": "SPLUSINST"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("ROBO43_CONFIG", raising=False)
    monkeypatch.delenv("ROBO43_ASTROMETRY_RMS_MAX_ARCSEC", raising=False)
    monkeypatch.setattr("robo43.config.USER_CONFIG_PATH", tmp_path / "absent.toml")
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    saved = list(logger.handlers), logger.level, logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in saved[0]:
            handler.close()
    logger.handlers, logger.level, logger.propagate = saved


def _load(**kwargs):
    return load_settings(use_user_config=False, **{"env": {}, **kwargs})


def test_only_t80s_sets_a_limit():
    assert resolve_profile(name="t80s").rms_max_arcsec == 0.6
    for name in ("robo43", "cam1", "generic"):
        assert resolve_profile(name=name).rms_max_arcsec is None


def test_profile_replaces_only_the_built_in_default(tmp_path):
    settings = _load()
    assert settings.astrometry_for(0.6).rms_max_arcsec == 0.6
    assert settings.astrometry_for(None).rms_max_arcsec == 0.3
    config = tmp_path / "c.toml"
    config.write_text("[astrometry]\nrms_max_arcsec = 0.3\n")
    for explicit in (
        _load(cli={KEY: "0.3"}),
        _load(env={"ROBO43_ASTROMETRY_RMS_MAX_ARCSEC": "0.3"}),
        _load(config_file=config),
    ):
        assert explicit.astrometry_for(0.6).rms_max_arcsec == 0.3


def test_profile_limit_leaves_hash_and_dump_alone():
    settings = _load()
    assert "explicit" not in settings.to_dict()
    assert settings.astrometry.rms_max_arcsec == 0.3
    assert settings.config_hash() == _load(cli={KEY: "0.3"}).config_hash()


@pytest.mark.parametrize(
    ("instrument", "extra", "limit"),
    [
        ("t80s", [], 0.6),
        ("robo43", [], 0.3),
        ("t80s", ["--rms-max", "0.3"], 0.3),
        ("t80s", ["--set", f"{KEY}=0.45"], 0.45),
        ("robo43", ["--rms-max", "0.5"], 0.5),
    ],
)
def test_astrometry_cli_uses_the_effective_limit(tmp_path, monkeypatch, instrument, extra, limit):
    seen = []

    def fake_solve(*_args, settings, **_kwargs):
        seen.append(settings.rms_max_arcsec)
        return _unsolved(reason="not solved in this test")

    monkeypatch.setattr(cli_astrometry, "solve_frame", fake_solve)
    proc = write_proc(
        tmp_path / "a_proc.fits", noisy_frame(0), extra={"XPIXSZ": 10.0, "FOCALLEN": 3600.0}
    )
    out = tmp_path / "out"
    command = ["astrometry", str(proc), "--np", "1", "--outdir", str(out)]
    assert main([*command, "--instrument", instrument, *extra]) == 0
    assert seen == [limit]
    with (out / "astrometry_status.csv").open() as handle:
        assert next(csv.DictReader(handle))["error"] == "not solved in this test"


def test_coadd_limit_follows_the_profile(tmp_path):
    proc = write_proc(tmp_path / "a_proc.fits", noisy_frame(0), extra=T80S_CARDS)
    assert profile_rms_max(proc) == 0.6
    assert profile_rms_max(proc, "robo43") is None
    assert profile_rms_max(proc, "no-such-profile") is None
    assert rms_limit(_load(), 0.6) == 0.6
    assert rms_limit(_load()) == 0.3
    assert rms_limit(_load(cli={"coadd.astrom_rms_max_arcsec": "0.5"}), 0.6) == 0.5


def test_coadd_accepts_t80s_frames_above_the_default(tmp_path):
    night = tmp_path / "night"
    night.mkdir()
    for i in range(3):
        write_proc(night / f"a{i}_proc.fits", noisy_frame(i), rms=0.45, extra=T80S_CARDS)
    out = tmp_path / "out"
    assert main(["coadd", str(night), "--outdir", str(out)]) == 0
    with (out / "coadd_status.csv").open() as handle:
        assert [row["used"] for row in csv.DictReader(handle)] == ["True"] * 3
