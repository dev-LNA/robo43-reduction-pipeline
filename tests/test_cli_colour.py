"""Tests for robo43.cli.colour: parser, and tiny end-to-end runs on synthetic products."""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pytest
from astropy.io import fits

from robo43.cli.main import build_parser, main
from robo43.logging_setup import ROOT_LOGGER_NAME
from tests.fixtures.synthetic_proc import SKY, make_wcs, noisy_frame, star_field, write_proc

GRID_STARS = [(15.0 + 20 * i, 15.0 + 20 * j, 1500.0) for i in range(4) for j in range(3)]


@pytest.fixture(autouse=True)
def _reset_logging():
    """Undo the logging configuration a CLI run installs (mirrors test_cli_photometry)."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    handlers = list(logger.handlers)
    level = logger.level
    propagate = logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in handlers:
            handler.close()
    logger.handlers = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def _products(tmp_path, fwhms=(2.4, 3.4, 4.6), exposures=(60.0, 60.0, 60.0)):
    out = {}
    for i, (name, fw, t) in enumerate(zip("rgb", fwhms, exposures, strict=True)):
        sci = (SKY + star_field(GRID_STARS, fwhm=fw)) * t / 60.0
        sci = sci + np.random.default_rng(i).normal(0.0, 1.0, sci.shape)
        out[name] = write_proc(
            tmp_path / f"{name}_coadd.fits",
            sci,
            exptime=None,
            obj="Eta Car",
            filt=name.upper(),
            extra={"EXPREF": t, "TEXPTIME": 4 * t, "NCOMBINE": 4},
        )
    return out


def test_build_parser_exposes_colour_subcommand():
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    assert "colour" in subparsers_action.choices


def test_colour_help_and_required_channels(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["colour", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--r", "--g", "--b", "--match-psf", "--rgb-weights", "--for-print", "--cutout"):
        assert flag in out
    with pytest.raises(SystemExit) as exc_info:
        main(["colour", "--r", "x.fits"])
    assert exc_info.value.code == 2


def test_colour_end_to_end_writes_png_cube_and_json(tmp_path):
    p = _products(tmp_path, exposures=(30.0, 60.0, 120.0))
    out = tmp_path / "out"
    code = main(
        ["colour", "--r", str(p["r"]), "--g", str(p["g"]), "--b", str(p["b"]),
         "--outdir", str(out), "--match-psf", "--for-print", "--q", "10",
         "--rgb-weights", "1.0", "0.9", "0.8", "--smooth", "0.7", "--stretch", "1.5"]
    )  # fmt: skip
    assert code == 0
    assert {f.name for f in out.iterdir()} == {
        "ETACAR_colour.png",
        "ETACAR_colour_print.png",
        "ETACAR_colour.fits",
        "ETACAR_colour.json",
    }
    with fits.open(out / "ETACAR_colour.fits") as hdul:
        assert hdul[0].data.shape == (3, 80, 96)
        header = hdul[0].header
        assert header["COLQ"] == 10.0
        assert header["COLSTRCH"] == 1.5
        assert header["COLPSF"] is True
        assert header["RGBWB"] == 0.8
        assert header["EXPS_R"] == 30.0
    payload = json.loads((out / "ETACAR_colour.json").read_text())
    assert payload["colour_settings"]["rgb_weights"] == [1.0, 0.9, 0.8]
    assert payload["fwhm_target_px"] > 4.0
    assert payload["channels"]["B"]["texptime"] == 480.0


def test_colour_cutout_verbose_and_dry_run(tmp_path):
    """Legacy bugs 13/14: --cutout died on an undefined logger, --verbose on output_path."""
    p = _products(tmp_path)
    out = tmp_path / "out"
    ra, dec = (float(v) for v in make_wcs().pixel_to_world_values(40.0, 35.0))
    base = ["colour", "--r", str(p["r"]), "--g", str(p["g"]), "--b", str(p["b"])]
    assert main([*base, "--outdir", str(out), "--dry-run"]) == 0
    assert not out.exists() or not list(out.iterdir())
    code = main(
        [*base, "--outdir", str(out), "--cutout", str(ra), str(dec), "30", "20", "--verbose",
         "--name", "cut"]
    )  # fmt: skip
    assert code == 0
    with fits.open(out / "CUT_colour.fits") as hdul:
        assert hdul[0].data.shape == (3, 20, 30)
        assert hdul[0].header["CUTW"] == 30.0


def test_colour_honours_clobber(tmp_path):
    p = _products(tmp_path)
    out = tmp_path / "out"
    args = [
        "colour",
        "--r",
        str(p["r"]),
        "--g",
        str(p["g"]),
        "--b",
        str(p["b"]),
        "--outdir",
        str(out),
    ]
    assert main(args) == 0
    png = out / "ETACAR_colour.png"
    before = png.read_bytes()
    assert main([*args, "--q", "40"]) == 2
    assert png.read_bytes() == before
    assert main([*args, "--q", "40", "--clobber"]) == 0
    assert png.read_bytes() != before


def test_colour_frame_list_channel_is_coadded(tmp_path):
    p = _products(tmp_path)
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(3):
        write_proc(
            frames / f"r{i}_proc.fits",
            noisy_frame(i, GRID_STARS),
            obj="Eta Car",
            filt="R",
            rms=0.1 + 0.01 * i,
        )
    out = tmp_path / "out"
    code = main(
        ["colour", "--r", str(frames), "--g", str(p["g"]), "--b", str(p["b"]), "--outdir", str(out)]
    )
    assert code == 0
    payload = json.loads((out / "ETACAR_colour.json").read_text())
    assert payload["channels"]["R"]["kind"] == "frames"
    assert payload["channels"]["R"]["ncombine"] == 3
    assert payload["channels"]["R"]["texptime"] == 180.0


def test_colour_bad_inputs_are_reported(tmp_path):
    p = _products(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    base = ["--g", str(p["g"]), "--b", str(p["b"]), "--outdir", str(tmp_path / "out")]
    assert main(["colour", "--r", str(empty), *base]) == 2
    bad = tmp_path / "frames"
    bad.mkdir()
    for i in range(2):
        write_proc(bad / f"r{i}_proc.fits", noisy_frame(i), solved=False)
    assert main(["colour", "--r", str(bad), *base]) == 2
