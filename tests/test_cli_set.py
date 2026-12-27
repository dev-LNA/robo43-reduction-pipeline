"""Tests for ``--set`` routing: settings overrides versus header-field overrides."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest

import robo43.config
from robo43.cli.common import add_common_arguments, settings_from_args, split_set_args
from robo43.exceptions import ConfigError


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("ROBO43_"):
            monkeypatch.delenv(k)
    monkeypatch.setattr(robo43.config, "USER_CONFIG_PATH", tmp_path / "absent.toml")


def _args(*argv):
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    return p.parse_args(list(argv))


def test_split_routes_by_key():
    settings, header = split_set_args(
        ["astrometry.index_dir=/x/idx", "gain=1.48", "photometry.catalog_format=ldac"]
    )
    assert settings == {"astrometry.index_dir": "/x/idx", "photometry.catalog_format": "ldac"}
    assert header == ["gain=1.48"]


def test_split_none_is_empty():
    assert split_set_args(None) == ({}, [])


def test_split_malformed_raises():
    with pytest.raises(ConfigError, match="malformed"):
        split_set_args(["astrometry.index_dir"])


def test_split_unknown_section_raises():
    with pytest.raises(ConfigError, match="unknown settings section"):
        split_set_args(["astrometri.index_dir=/x"])


def test_settings_receive_set():
    settings = settings_from_args(
        _args(
            "--set",
            "astrometry.index_dir=/x/idx",
            "--set",
            "astrometry.rms_max_arcsec=0.7",
            "--set",
            "astrometry.index_scales=4100,4200",
            "--set",
            "gain=1.48",
        )
    )
    assert settings.astrometry.index_dir == Path("/x/idx")
    assert settings.astrometry.rms_max_arcsec == 0.7
    assert settings.astrometry.index_scales == (4100, 4200)


def test_set_beats_environment(monkeypatch):
    monkeypatch.setenv("ROBO43_ASTROMETRY_INDEX_DIR", "/env/idx")
    settings = settings_from_args(_args("--set", "astrometry.index_dir=/x/idx"))
    assert settings.astrometry.index_dir == Path("/x/idx")


def test_dedicated_flag_beats_set():
    settings = settings_from_args(_args("--np", "4", "--set", "runtime.nprocs=2"))
    assert settings.runtime.nprocs == 4


def test_unknown_key_raises():
    with pytest.raises(ConfigError):
        settings_from_args(_args("--set", "astrometry.nope=1"))


def test_set_changes_config_hash():
    base = settings_from_args(_args())
    changed = settings_from_args(_args("--set", "astrometry.rms_max_arcsec=0.7"))
    assert base.config_hash() != changed.config_hash()
