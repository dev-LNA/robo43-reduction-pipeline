"""Tests for robo43.cli.coadd: parser, a tiny end-to-end run, clobber, photometry hand-off."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging

import numpy as np
import pytest
from astropy.io import fits

from robo43.cli.main import build_parser, main
from robo43.logging_setup import ROOT_LOGGER_NAME
from tests.fixtures.synthetic_proc import make_wcs, noisy_frame, write_proc

STARS = [(20, 20, 2000.0), (60, 30, 1500.0), (40, 60, 3000.0), (75, 65, 1000.0), (30, 45, 2500.0)]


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


def _night(tmp_path):
    """4 B frames (three spellings of the filter, one with a bad RMS), 3 R frames (one unsolved),
    a lone frame without OBJECT.  Expect TARGET_B (3 frames, TEXPTIME 180), TARGET_R (2, 120)."""
    d = tmp_path / "night"
    d.mkdir()
    specs = [
        ("b0", "B-Bessel", {"rms": 0.10}),
        ("b1", "B-Bessell", {"rms": 0.15}),
        ("b2", "B", {"rms": 0.20}),
        ("b3", "B", {"rms": 0.90}),
        ("r0", "R", {"rms": 0.12}),
        ("r1", "R", {"rms": 0.18}),
        ("r2", "R", {"rms": 0.15, "solved": False}),
        ("n0", "R", {"rms": 0.15, "obj": None}),
    ]
    for i, (name, filt, kw) in enumerate(specs):
        write_proc(d / f"{name}_proc.fits", noisy_frame(i, STARS), filt=filt, **kw)
    return d


def _rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_parser_exposes_coadd_subcommand():
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    assert "coadd" in subparsers_action.choices


def test_coadd_help(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["coadd", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--reference" in out
    assert "--cutout" in out
    assert "--sky-subtract" in out


def test_coadd_end_to_end_groups_selects_and_writes_all_outputs(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    assert main(["coadd", str(night), "--outdir", str(out)]) == 0

    b = out / "TARGET_B_coadd.fits"
    r = out / "TARGET_R_coadd.fits"
    assert b.exists()
    assert r.exists()
    assert not list(out.glob("UNKNOWN*"))  # a lone frame without OBJECT: tolerated, but too few
    with fits.open(b) as hdul:
        assert [h.name for h in hdul] == ["SCI", "ERR", "DQ", "WEIGHT", "EXPMAP"]
        header = hdul["SCI"].header
        assert header["NCOMBINE"] == 3  # the 0.9" frame is skipped
        assert header["TEXPTIME"] == 180.0
        assert header["COADDREF"] == "b0_proc.fits"  # best RMS
        assert "EXPTIME" not in header
    with fits.open(r) as hdul:
        assert hdul["SCI"].header["NCOMBINE"] == 2  # the unsolved frame is skipped
        assert hdul["SCI"].header["TEXPTIME"] == 120.0

    rows = {row["raw_name"]: row for row in _rows(out / "coadd_status.csv")}
    assert rows["b3_proc.fits"]["used"] == "False"
    assert "above the limit" in rows["b3_proc.fits"]["error"]
    assert "not solved" in rows["r2_proc.fits"]["error"]
    assert rows["b0_proc.fits"]["used"] == "True"
    assert rows["b0_proc.fits"]["reference"] == "True"
    assert rows["b1_proc.fits"]["reference"] == "False"
    assert rows["n0_proc.fits"]["object"] == "unknown"
    assert "min_frames" in rows["n0_proc.fits"]["error"]

    params = json.loads((out / "coadd_params.json").read_text())
    assert params["config_hash"]
    assert params["coadd_settings"]["scale_by"] == "exptime"
    groups = {(g["object"], g["filter"]): g for g in params["groups"]}
    assert groups[("target", "B")]["n_combine"] == 3
    first = groups[("target", "B")]["members"][0]
    assert first["path"].endswith("b0_proc.fits")
    assert first["is_reference"]


def test_coadd_object_and_filter_selection_and_options(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    code = main(
        [
            "coadd",
            str(night),
            "--outdir",
            str(out),
            "--object",
            "TARGET",
            "--filter",
            "b-bessell",
            "--scale-by",
            "none",
            "--max-frames",
            "2",
            "--reject-sigma",
            "5",
        ]
    )
    assert code == 0
    assert [p.name for p in out.glob("*_coadd.fits")] == ["TARGET_B_coadd.fits"]
    with fits.open(out / "TARGET_B_coadd.fits") as hdul:
        header = hdul["SCI"].header
        assert header["NCOMBINE"] == 2
        assert header["COADDSCL"] == "none"
        assert header["COADDSIG"] == 5.0
        assert "EXPREF" not in header
    assert main(["coadd", str(night), "--outdir", str(out), "--object", "nothing-like-this"]) == 2


def test_coadd_reference_option(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    ref = night / "b2_proc.fits"
    assert (
        main(["coadd", str(night), "--outdir", str(out), "--filter", "B", "--reference", str(ref)])
        == 0
    )
    with fits.open(out / "TARGET_B_coadd.fits") as hdul:
        assert hdul["SCI"].header["COADDREF"] == "b2_proc.fits"
    bogus = night / "b3_proc.fits"  # skipped (RMS too high): not a usable reference
    assert (
        main(["coadd", str(night), "--outdir", str(out), "--reference", str(bogus), "--clobber"])
        == 2
    )


def test_coadd_cutout_option(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    ra, dec = (float(v) for v in make_wcs().pixel_to_world_values(40.0, 60.0))
    code = main(
        [
            "coadd",
            str(night),
            "--outdir",
            str(out),
            "--filter",
            "R",
            "--cutout",
            str(ra),
            str(dec),
            "30",
            "20",
        ]
    )
    assert code == 0
    with fits.open(out / "TARGET_R_coadd.fits") as hdul:
        assert hdul["SCI"].data.shape == (20, 30)


def test_coadd_honours_clobber(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    args = ["coadd", str(night), "--outdir", str(out), "--filter", "R"]
    assert main(args) == 0
    product = out / "TARGET_R_coadd.fits"
    before = _sha(product)
    # a second run must neither overwrite the file nor claim success
    assert main([*args, "--scale-by", "none"]) == 1
    assert _sha(product) == before
    rows = _rows(out / "coadd_status.csv")
    assert any("--clobber" in row["error"] for row in rows)
    # ... and --clobber replaces it
    assert main([*args, "--scale-by", "none", "--clobber"]) == 0
    assert _sha(product) != before
    with fits.open(product) as hdul:
        assert "EXPREF" not in hdul["SCI"].header


def test_coadd_dry_run_writes_no_product(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    assert main(["coadd", str(night), "--outdir", str(out), "--dry-run"]) == 0
    assert not list(out.glob("*_coadd.fits"))
    assert (out / "coadd_status.csv").exists()


def test_coadd_runs_groups_in_parallel_workers(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    assert main(["coadd", str(night), "--outdir", str(out), "--np", "2"]) == 0
    assert {p.name for p in out.glob("*_coadd.fits")} == {
        "TARGET_B_coadd.fits",
        "TARGET_R_coadd.fits",
    }


def test_coadd_no_inputs_is_an_error(tmp_path):
    assert main(["coadd", str(tmp_path)]) == 2


def test_coadd_plot_writes_a_quicklook(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    assert main(["coadd", str(night), "--outdir", str(out), "--filter", "R", "--plot"]) == 0
    assert (out / "TARGET_R_coadd.png").stat().st_size > 0


def test_coadd_product_feeds_photometry_and_catalog_records_texptime(tmp_path):
    night = _night(tmp_path)
    out = tmp_path / "out"
    assert main(["coadd", str(night), "--outdir", str(out), "--filter", "B"]) == 0
    product = out / "TARGET_B_coadd.fits"

    phot = tmp_path / "phot"
    assert main(["photometry", str(product), "--outdir", str(phot)]) == 0
    with fits.open(phot / product.name) as hdul:
        names = [h.name for h in hdul]
        assert names == ["SCI", "ERR", "DQ", "WEIGHT", "EXPMAP", "CATALOG", "CATFLAGS"]
        catalog = hdul["CATALOG"]
        assert catalog.header["TEXPTIME"] == 180.0
        assert catalog.header["NCOMBINE"] == 3
        assert "EXPTIME" not in catalog.header
        assert len(catalog.data) >= 3  # the injected stars are detected
        assert np.isfinite(catalog.header["FWHMPIX"])
