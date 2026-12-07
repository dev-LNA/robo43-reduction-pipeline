"""The ``[colour]`` settings section and the config-hash guarantees of the coadd/colour stages."""

from __future__ import annotations

import dataclasses

import pytest

from robo43.config import (
    COADD_COMBINES,
    SCIENCE_SECTIONS,
    CoaddSettings,
    ColourSettings,
    load_settings,
)
from robo43.exceptions import ConfigError
from robo43.memory import STAGE_BYTES_PER_PIXEL


def _load(**cli):
    return load_settings(use_user_config=False, env={}, cli=cli)


def test_colour_defaults_come_from_the_packaged_toml():
    colour = _load().colour
    assert colour == ColourSettings()
    assert colour.rgb_weights == (1.0, 1.0, 1.0)
    assert colour.low_percentile == 5.0
    assert colour.high_percentile == 99.0
    assert colour.q == 20.0
    assert colour.match_psf is False


def test_colour_is_not_a_science_section_so_pipecfg_hashes_do_not_change():
    assert "colour" not in SCIENCE_SECTIONS
    baseline = _load().config_hash()
    assert _load(**{"colour.q": 5.0, "colour.match_psf": True}).config_hash() == baseline
    # and the coadd section, which IS hashed, gained no field for these stages
    assert tuple(f.name for f in dataclasses.fields(CoaddSettings)) == (
        "scale_by", "sky_subtract", "reject_sigma", "combine", "min_frames",
        "astrom_rms_max_arcsec",
    )  # fmt: skip


def test_colour_settings_from_file_env_and_cli(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[colour]\nrgb_weights = [1.0, 0.8, 0.6]\nq = 9.0\n")
    settings = load_settings(config_file=path, use_user_config=False, env={})
    assert settings.colour.rgb_weights == (1.0, 0.8, 0.6)
    assert settings.colour.q == 9.0
    env = load_settings(use_user_config=False, env={"ROBO43_COLOUR_RGB_WEIGHTS": "2,1,1"})
    assert env.colour.rgb_weights == (2.0, 1.0, 1.0)


@pytest.mark.parametrize(
    "cli",
    [
        {"colour.low_percentile": 99.0, "colour.high_percentile": 50.0},
        {"colour.stretch": 0.0},
        {"colour.q": -1.0},
        {"colour.fwhm_fit_size": 10},
        {"colour.rgb_weights": "1,2"},
        {"coadd.combine": "mode"},
        {"coadd.reject_sigma": 0.0},
        {"coadd.min_frames": 0},
    ],
)
def test_invalid_colour_and_coadd_settings_are_rejected(cli):
    with pytest.raises(ConfigError):
        _load(**cli)


def test_coadd_combine_choices():
    assert set(COADD_COMBINES) == {"weighted_mean", "median"}
    assert _load(**{"coadd.combine": "median"}).coadd.combine == "median"


def test_memory_estimates_exist_for_the_new_stages():
    assert STAGE_BYTES_PER_PIXEL["coadd"] > 0
    assert STAGE_BYTES_PER_PIXEL["colour"] > 0
