"""The robo43 -> lnapgdb output contract (``docs/CONTRACT_lnapgdb.md``), part A.

Identity cards, status rows for every requested frame, versioning, astrometry failure cards,
the night manifest and the manifest-only ``db run``; synthetic frames only.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import robo43
import robo43.cli.reduce as cli_reduce
from robo43.astrometry.wcs_header import mark_unsolved
from robo43.calib.masks import build_mask
from robo43.calib.master import MasterFrame, input_cards
from robo43.cli.astrometry import _failure_code
from robo43.cli.main import main
from robo43.config import CalibSettings
from robo43.io.fits_io import raw_file_name
from robo43.products.catalog import CatalogMetrics, build_catalog_file
from robo43.products.failflag import FAILFLAG_BITS, FailFlag, flag_names, status_from_flags
from robo43.products.manifest import build_manifest
from robo43.products.mef import ReducedProduct
from robo43.products.versioning import content_uuid, read_uuid, superseded_root
from robo43.provenance import sha256_file
from tests.fixtures import db_products as dp
from tests.fixtures import lnadb_stub as stub


@pytest.fixture(autouse=True)
def _reset_logging():
    with stub.restored_logging():
        yield


def _raw(path: Path, *, kind: str = "science", valid: bool = True) -> Path:
    hdu = fits.PrimaryHDU(np.full((64, 64), 1000.0, dtype=np.float32))
    for key, value in (
        ("IMAGETYP", kind.upper()), ("EXPTIME", 10.0), ("FILTER", "R"), ("VALID", valid),
        ("DATE-OBS", "2025-11-08T01:00:00"), ("GAIN", 2.0), ("RDNOISE", 5.0),
        ("XPIXSZ", 3.76), ("FOCALLEN", 1450.0),
    ):
        hdu.header[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(path, overwrite=True)
    return path


def _masters(calibdir: Path) -> None:
    """A bias without ``PRODUUID`` (written before the contract) and a flat with one."""
    calibdir.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.full((64, 64), 100.0, dtype=np.float32)).writeto(
        calibdir / "master_bias.fits", overwrite=True
    )
    MasterFrame(data=np.ones((64, 64), dtype=np.float32)).write(
        calibdir / "master_flat_R_sky.fits", overwrite=True
    )


@pytest.fixture
def night(tmp_path):
    """``(raw dir, night output dir)`` with one good science frame and masters."""
    raw = tmp_path / "raw"
    _raw(raw / "a.fits")
    out = tmp_path / "out" / "20251107"
    _masters(out / "calib")
    return raw, out


def _reduce(raw: Path, out: Path, *extra: str) -> int:
    return main(
        ["reduce", str(raw), "--outdir", str(out), "--calibdir", str(out / "calib"), *extra]
    )


def _rows(out: Path) -> dict[str, dict[str, str]]:
    with (out / "proc_status.csv").open() as handle:
        return {row["rawfile"]: row for row in csv.DictReader(handle)}


def _manifest(path: Path) -> dict:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- flags


def test_failflag_status_and_names():
    assert [f.value for f in FailFlag] == [1 << i for i in (*range(21), *range(24, 32))]
    assert FAILFLAG_BITS["0"] == "HEADER_UNREADABLE" and FAILFLAG_BITS["20"] == "PSF_FAILED"
    assert status_from_flags(0) == "ok"
    assert status_from_flags(FailFlag.CALIB_BORROWED | FailFlag.ASTROM_FAILED) == "ok"
    assert status_from_flags(FailFlag.NO_GAIN) == "degraded"
    assert status_from_flags(FailFlag.NO_BIAS | FailFlag.WRITE_FAILED) == "failed"
    assert flag_names(1 | 64 | 1 << 21 | 1 << 24) == [
        "HEADER_UNREADABLE", "NO_BIAS", "BIT21", "NO_OFFSET",
    ]


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("astrometry.index_dir is not configured", "no_index"),
        ("no astrometry index files cached under /x for candidate scales (5,)", "no_index"),
        ("astrometry.frame_budget_s (60 s) exceeded before every rung was tried", "budget"),
        ("no astrometric match found (all hinted rungs and the blind retry failed)", "no_match"),
        ("no detected star matched an index star within 2.0 arcsec", "no_match"),
        ("matched sources 3 below min_sources=8", "too_few_matches"),
        ('residual rms 0.900" exceeds rms_max_arcsec=0.3', "rms_too_high"),
        ("could not derive a pixel scale from the header or profile", "error"),
    ],
)
def test_astrometry_failure_codes(reason, code):
    assert _failure_code(reason) == code


# --------------------------------------------------------------------------- reduce


def test_reduce_stamps_identity_cards_and_status(night):
    raw, out = night
    assert _reduce(raw, out) == 0
    header = fits.getheader(out / "a_proc.fits")
    bias, flat = out / "calib" / "master_bias.fits", out / "calib" / "master_flat_R_sky.fits"
    assert header["RAWFILE"] == "a.fits"
    assert header["RAWPATH"] == str(raw / "a.fits")
    assert header["BIASSHA"] == sha256_file(bias)
    assert header["BIASUUID"] == content_uuid(sha256_file(bias))
    assert header["FLATUUID"] == read_uuid(flat)
    assert header["DARKUUID"] == header["DARKSHA"] == header["MASKUUID"] == "NONE"
    flags = FailFlag(header["FAILFLAG"])
    assert FailFlag.NO_DARK in flags and FailFlag.NO_MASK in flags
    assert FailFlag.NO_BIAS not in flags and FailFlag.NO_FLAT not in flags
    assert header["PROCSTAT"] == "degraded"
    row = _rows(out)["a.fits"]
    assert (row["status"], int(row["failflag"])) == ("degraded", header["FAILFLAG"])
    assert row["produuid"] == header["PRODUUID"] and row["supersedes"] == ""
    assert row["rawpath"] == str(raw / "a.fits")


@pytest.mark.parametrize(
    ("cards", "mode"),
    [
        ({}, "photometry"),
        ({"INSTMODE": "PHOTOPOLARIMETRY"}, "photometry"),  # the label alone does not count
        ({"INSTMODE": "PHOTOMETRY", "LAMINA": "L2"}, "polarimetry"),  # the waveplate does
    ],
)
def test_product_catalogue_and_manifest_name_the_pipeline(night, cards, mode):
    raw, out = night
    for key, value in cards.items():
        fits.setval(raw / "a.fits", key, value=value)
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    header = fits.getheader(product, "SCI")
    expected = ("robo43", mode, robo43.pipeline_version())
    assert (header["PIPENAME"], header["PIPEMODE"], header["PIPEVER"]) == expected
    assert "PIPETAG" not in header

    header["PIPETAG"] = "deliver/abc1234"
    catalog = build_catalog_file(
        Table(
            {name: np.zeros(1) for name in ("NUMBER", "FLAGS", "IMAFLAGS_ISO", "NIMAFLAGS_ISO")}
        ),
        CatalogMetrics(), sci_header=header, image_shape=(8, 8), diameters=(1.5,), scale=0.5,
        flux_unit="electron",
    )[0].header
    # The catalogue is a photometry product; it names the code of its parent.
    assert catalog["PIPEMODE"] == "photometry"
    for key in ("PIPENAME", "PIPEVER", "PIPETAG", "PIPECFG"):
        assert catalog[key] == header[key]

    entry = _manifest(build_manifest(out))
    metrics = entry["frames"][0]["metrics"]
    assert (metrics["PIPENAME"], metrics["PIPEMODE"], metrics["PIPEVER"]) == expected
    assert metrics["PIPETAG"] is None
    assert entry["pipeline"]["version"] == expected[2] and "module" not in entry["pipeline"]


@pytest.mark.parametrize(
    ("card", "expected"),
    [("26jul13/science_832.fits", "26jul13/science_832.fits"), ("", "a.fits"), (None, "a.fits")],
)
def test_rawfile_is_the_header_filename(night, card, expected):
    raw, out = night
    if card is not None:
        fits.setval(raw / "a.fits", "FILENAME", value=card)
    assert _reduce(raw, out) == 0
    header = fits.getheader(out / "a_proc.fits")
    assert header["RAWFILE"] == expected
    assert header["RAWPATH"] == str(raw / "a.fits")
    assert list(_rows(out)) == [expected]
    assert _manifest(build_manifest(out))["frames"][0]["rawfile"] == expected


def test_master_inputs_keep_basenames_and_list_header_filenames(tmp_path):
    cam1 = _raw(tmp_path / "raw" / "20260713_CAM1_000885.fits", kind="bias")
    fits.setval(cam1, "FILENAME", value="26jul13/bias_885.fits")
    plain = _raw(tmp_path / "raw" / "plain.fits", kind="bias")
    cards = input_cards([SimpleNamespace(path=cam1)], [SimpleNamespace(path=plain)])
    assert cards == [
        ("IMCMB001", "20260713_CAM1_000885.fits", ""),
        ("ORCMB001", "26jul13/bias_885.fits", ""),
        ("IMREJ001", "plain.fits", ""),
    ]
    out = tmp_path / "out" / "20260713"
    (out / "calib").mkdir(parents=True)
    MasterFrame(data=np.ones((64, 64), dtype=np.float32), header_cards=cards).write(
        out / "calib" / "master_bias.fits"
    )
    assert _manifest(build_manifest(out))["masters"][0]["inputs"] == [
        {"rawfile": "26jul13/bias_885.fits", "accepted": True},
        {"rawfile": "plain.fits", "accepted": False},
    ]


def test_raw_file_name_of_an_unreadable_file(tmp_path):
    (tmp_path / "bad.fits").write_text("not FITS")
    assert raw_file_name(tmp_path / "bad.fits") == "bad.fits"


def test_clobber_keeps_the_old_version_and_its_catalogue(night):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    first, first_sha = read_uuid(product), sha256_file(product)
    catalog = fits.PrimaryHDU()
    catalog.header["CATUUID"], catalog.header["PARNUUID"] = "cat-1", first
    catalog.writeto(out / "a_cat.fits")

    assert _reduce(raw, out, "--clobber") == 0
    header = fits.getheader(product)
    assert header["PRODUUID"] != first and header["PRODSUPR"] == first
    assert sha256_file(out / "superseded" / first / "a_proc.fits") == first_sha
    assert not (out / "a_cat.fits").exists()
    assert (out / "superseded" / "cat-1" / "a_cat.fits").is_file()
    assert _rows(out)["a.fits"]["supersedes"] == first

    manifest = _manifest(build_manifest(out))
    old = {entry["uuid"]: entry for entry in manifest["superseded"]}
    assert (old[first]["kind"], old[first]["superseded_by"]) == ("product", header["PRODUUID"])
    assert (old["cat-1"]["kind"], old["cat-1"]["superseded_by"]) == (
        "catalog", header["PRODUUID"],
    )
    assert manifest["frames"][0]["product"]["supersedes"] == first


def test_failed_reprocessing_leaves_the_good_product(night, monkeypatch):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    first, first_sha = read_uuid(product), sha256_file(product)

    def broken(_self, path, **_kwargs):
        Path(path).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(ReducedProduct, "write", broken)
    assert _reduce(raw, out, "--clobber") == 0
    assert sha256_file(product) == first_sha
    assert not (out / "superseded").exists()
    assert not list(out.glob("*.new"))
    row = _rows(out)["a.fits"]
    assert FailFlag.WRITE_FAILED in FailFlag(int(row["failflag"])) and row["status"] == "failed"

    frame = _manifest(build_manifest(out))["frames"][0]
    assert frame["product"] is None and frame["current_product_uuid"] == first
    assert frame["status"] == "failed" and frame["stages"]["reduce"] == "failed"


def test_existing_product_without_clobber_is_write_failed(night):
    raw, out = night
    assert _reduce(raw, out) == 0
    assert _reduce(raw, out) == 0
    assert int(_rows(out)["a.fits"]["failflag"]) & FailFlag.WRITE_FAILED


def test_unreadable_and_invalid_frames_get_a_row(night):
    raw, out = night
    (raw / "junk.fits").write_bytes(b"not a FITS file")
    _raw(raw / "bad.fits", valid=False)
    assert _reduce(raw, out) == 0
    rows = _rows(out)
    assert int(rows["junk.fits"]["failflag"]) == FailFlag.HEADER_UNREADABLE
    assert int(rows["bad.fits"]["failflag"]) == FailFlag.INVALID_INPUT
    assert {rows["junk.fits"]["status"], rows["bad.fits"]["status"]} == {"failed"}
    assert rows["a.fits"]["status"] == "degraded"
    assert rows["junk.fits"].keys() == rows["a.fits"].keys()


def test_unreadable_first_input_does_not_abort_the_run(night):
    raw, out = night
    (raw / "0_junk.fits").write_bytes(b"not a FITS file")
    assert _reduce(raw, out) == 0
    assert (out / "a_proc.fits").is_file()
    assert int(_rows(out)["0_junk.fits"]["failflag"]) == FailFlag.HEADER_UNREADABLE


def test_pixel_read_error_sets_its_bit(night, monkeypatch):
    raw, out = night

    def broken(*_args, **_kwargs):
        raise OSError("truncated")

    monkeypatch.setattr("robo43.io.fits_io.read_image_peak", broken)
    assert _reduce(raw, out, "--no-overscan") == 0
    row = _rows(out)["a.fits"]
    assert int(row["failflag"]) == FailFlag.PIXELS_UNREADABLE and row["product_path"] == ""


def test_other_reduction_errors_set_their_bit(night, monkeypatch):
    raw, out = night

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_reduce, "reduce_frame", broken)
    assert _reduce(raw, out) == 0
    assert int(_rows(out)["a.fits"]["failflag"]) == FailFlag.REDUCTION_EXCEPTION


@pytest.mark.parametrize("target", ["detect_overscan", "CalibrationSet"])
def test_calibration_setup_failure_writes_every_row(night, monkeypatch, target):
    raw, out = night
    _raw(raw / "b.fits")
    _raw(raw / "bad.fits", valid=False)

    def broken(*_args, **_kwargs):
        raise RuntimeError("no calibration")

    if target == "detect_overscan":
        monkeypatch.setattr(cli_reduce, target, broken)
    else:
        monkeypatch.setattr(cli_reduce.CalibrationSet, "load", broken)
    assert _reduce(raw, out) == 2
    rows = _rows(out)
    for name in ("a.fits", "b.fits"):
        assert int(rows[name]["failflag"]) == FailFlag.CALIB_SETUP_FAILED
        assert "no calibration" in rows[name]["error"]
    assert int(rows["bad.fits"]["failflag"]) == FailFlag.INVALID_INPUT


def test_dry_run_writes_no_status_table(night):
    raw, out = night
    (raw / "junk.fits").write_bytes(b"not a FITS file")
    assert _reduce(raw, out, "--dry-run") == 0
    assert not (out / "proc_status.csv").exists()


# --------------------------------------------------------------------------- masters


def test_masters_carry_a_uuid_and_are_kept_when_replaced(tmp_path):
    calibdir = tmp_path / "calib"
    calibdir.mkdir()
    path = calibdir / "master_bias.fits"
    data = np.ones((8, 8), dtype=np.float32)
    MasterFrame(data=data).write(path)
    first = read_uuid(path)
    MasterFrame(data=data * 2).write(path, overwrite=True)
    assert read_uuid(path) != first
    assert fits.getheader(path)["PRODSUPR"] == first
    assert read_uuid(tmp_path / "superseded" / first / "master_bias.fits") == first

    mask = calibdir / "mask.fits"
    build_mask(cold_pixel_mask=np.zeros((8, 8), dtype=bool), settings=CalibSettings()).write(mask)
    old = read_uuid(mask)
    assert old and fits.getheader(mask, "DQ")["PRODUUID"] == old
    build_mask(cold_pixel_mask=np.ones((8, 8), dtype=bool), settings=CalibSettings()).write(
        mask, overwrite=True
    )
    assert fits.getheader(mask)["PRODSUPR"] == old
    assert (tmp_path / "superseded" / old / "mask.fits").is_file()
    assert superseded_root(calibdir / "cfg_x") == superseded_root(calibdir) == tmp_path


# --------------------------------------------------------------------------- astrometry

def test_masters_name_the_pipeline_as_calibration(tmp_path):
    dp.write_masters(tmp_path / "calib", bias_inputs=["b.fits"], flat_inputs=["f.fits"])
    for name, hdu in (
        ("master_bias.fits", 0), ("master_flat_R_sky.fits", 0), ("mask.fits", 0),
        ("mask.fits", "DQ"),
    ):
        header = fits.getheader(tmp_path / "calib" / name, hdu)
        assert (header["PIPENAME"], header["PIPEMODE"]) == ("robo43", "calibration")
        assert header["PIPEVER"] == robo43.pipeline_version() and "PIPETAG" not in header
    for master in _manifest(build_manifest(tmp_path))["masters"]:
        assert master["metrics"]["PIPEMODE"] == "calibration"



def _solve_fails(product: Path, tmp_path: Path, *extra: str) -> int:
    index_dir = str(tmp_path / "no_index")
    return main(["astrometry", str(product), "--index-dir", index_dir, "--in-place", *extra])


def test_unsolved_frame_gets_failure_cards(night, tmp_path):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    before = fits.getheader(product)
    assert _solve_fails(product, tmp_path) == 0
    header = fits.getheader(product)
    assert header["ASTRSOLV"] is False and header["ASTRFAIL"] == "no_index"
    assert header["FAILFLAG"] == before["FAILFLAG"] | FailFlag.ASTROM_FAILED
    assert header["PROCSTAT"] == before["PROCSTAT"]
    assert header["PRODUUID"] == before["PRODUUID"]

    frame = _manifest(build_manifest(out))["frames"][0]
    assert frame["stages"]["astrometry"] == "failed" and frame["status"] == "degraded"
    assert "ASTROM_FAILED" in frame["fail_bits"]
    assert frame["metrics"]["ASTRFAIL"] == "no_index"


def test_failed_resolve_keeps_a_solved_product(night, tmp_path):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    with fits.open(product, mode="update") as hdul:
        hdul[0].header["ASTRSOLV"] = True
    before = sha256_file(product)
    assert _solve_fails(product, tmp_path) == 0
    assert sha256_file(product) == before


def test_mark_unsolved_error_bit():
    header = fits.Header([("FAILFLAG", int(FailFlag.NO_MASK | FailFlag.ASTROM_FAILED))])
    hdul = fits.HDUList([fits.PrimaryHDU(header=header)])
    hdul[0].header["EXTNAME"] = "SCI"
    mark_unsolved(hdul, "error")
    assert hdul[0].header["FAILFLAG"] == FailFlag.NO_MASK | FailFlag.ASTROM_ERROR


# --------------------------------------------------------------------------- manifest


def test_manifest_of_a_reduced_night(night):
    raw, out = night
    _raw(raw / "bad.fits", valid=False)
    assert _reduce(raw, out) == 0
    uid = read_uuid(out / "a_proc.fits")
    catalog = fits.PrimaryHDU()
    for key, value in (("CATUUID", "cat-1"), ("PARNUUID", uid), ("NSOURCES", 7), ("ZP", 22.5)):
        catalog.header[key] = value
    catalog.writeto(out / "a_cat.fits")
    sequence = fits.PrimaryHDU()
    sequence.header["PROCSTAT"], sequence.header["FAILFLAG"] = "failed", 1 << 24
    (out / "polarimetry").mkdir()
    sequence.writeto(out / "polarimetry" / "obj_R_a_pol.fits")

    assert main(["manifest", str(out)]) == 0
    manifest = _manifest(out / "manifest.json")
    assert manifest["schema"] == "robo43-manifest/1" and manifest["complete"] is True
    assert manifest["night"] == "20251107" and manifest["source_schema"] is None
    assert manifest["outdir"] == str(out)
    assert manifest["failflag_bits"] == FAILFLAG_BITS
    assert manifest["pipeline"]["name"] == "robo43" and manifest["pipeline"]["config_hash"]
    assert manifest["run"]["stages"] == ["reduce"]
    assert not list(out.glob(".manifest*"))

    frames = {f["rawfile"]: f for f in manifest["frames"]}
    good, bad = frames["a.fits"], frames["bad.fits"]
    assert good["product"]["uuid"] == good["current_product_uuid"] == uid
    assert good["product"]["sha256"] == sha256_file(out / "a_proc.fits")
    assert good["catalog"] == {
        "path": str(out / "a_cat.fits"), "uuid": "cat-1",
        "sha256": sha256_file(out / "a_cat.fits"), "n_sources": 7,
    }
    assert good["stages"] == {"reduce": "degraded", "astrometry": "skipped", "photometry": "ok"}
    assert good["instmode"] == "PHOTOMETRY"
    assert good["masters"]["dark"] is None and good["masters"]["flat"]
    assert good["metrics"]["ZP"] == 22.5 and good["metrics"]["LIMMAG5"] is None
    assert (bad["status"], bad["product"], bad["fail_bits"]) == (
        "failed", None, ["INVALID_INPUT"],
    )
    masters = {m["cal_type"]: m for m in manifest["masters"]}
    assert masters["flat"]["uuid"] == good["masters"]["flat"]
    assert masters["flat"]["filter"] == "R" and masters["flat"]["flat_kind"] == "sky"
    assert masters["bias"]["uuid"] == good["masters"]["bias"]
    assert masters["bias"]["night"] == "20251107"
    (seq,) = manifest["sequences"]
    assert (seq["status"], seq["failflag"], seq["fail_bits"]) == (
        "failed", 1 << 24, ["NO_OFFSET"],
    )


@pytest.mark.parametrize(
    "arguments",
    [["--source-schema", "cyc"], ["--run-info", '{"source_schema": "cyc", "command": "x"}']],
)
def test_manifest_source_schema(night, arguments):
    raw, out = night
    assert _reduce(raw, out) == 0
    assert main(["manifest", str(out), *arguments]) == 0
    assert _manifest(out / "manifest.json")["source_schema"] == "cyc"


def test_photometry_failure_reaches_the_manifest(night):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    with fits.open(product, mode="update") as hdul:
        hdul[0].header["ASTRSOLV"] = True
    with (out / "photometry_status.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "error"))
        writer.writeheader()
        writer.writerow({"path": str(product), "error": "no sources"})
    frame = _manifest(build_manifest(out))["frames"][0]
    assert frame["stages"]["photometry"] == "failed" and "PHOT_FAILED" in frame["fail_bits"]
    assert frame["error"] == "no sources" and frame["status"] == "degraded"


def test_skipped_photometry_of_an_unsolved_frame(night):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    with fits.open(product, mode="update") as hdul:
        hdul[0].header["ASTRSOLV"] = False
    with (out / "photometry_status.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "status", "failflag", "error"))
        writer.writeheader()
        writer.writerow({"path": str(product), "status": "skipped", "failflag": 0})
    frame = _manifest(build_manifest(out))["frames"][0]
    assert frame["stages"]["photometry"] == "skipped" and frame["catalog"] is None
    assert "PHOT_FAILED" not in frame["fail_bits"]


@pytest.mark.parametrize("table", ["older", "absent"])
def test_measured_but_unsolved_is_never_photometry_ok(night, table):
    raw, out = night
    assert _reduce(raw, out) == 0
    product = out / "a_proc.fits"
    if table == "older":
        with (out / "photometry_status.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("path", "status"))
            writer.writeheader()
            writer.writerow({"path": str(product), "status": "skipped"})
        os.utime(out / "photometry_status.csv", ns=(0, 0))
    with fits.open(product, mode="update") as hdul:
        column = fits.Column(name="FLUX", format="E", array=[1.0])
        hdul.append(fits.BinTableHDU.from_columns([column], name="CATALOG"))
    frame = _manifest(build_manifest(out))["frames"][0]
    assert frame["stages"]["photometry"] == "skipped" and frame["catalog"] is None


# --------------------------------------------------------------------------- db run


class _Stages:
    """Stands in for ``subprocess.run``: stage commands and the loader."""

    def __init__(self, *, reduce_code: int = 0, write: bool = True):
        self.calls: list[list[str]] = []
        self.reduce_code, self.write = reduce_code, write

    def __call__(self, command, **_kwargs):
        if command[0] == "git":  # robo43.git_sha() goes through the same subprocess.run
            return subprocess.CompletedProcess(command, 1, stdout="")
        self.calls.append(command)
        if command[0] == "load-processed":
            return subprocess.CompletedProcess(command, 3)
        if command[3] != "reduce":
            return subprocess.CompletedProcess(command, 0)
        if self.write:
            outdir = Path(command[command.index("--outdir") + 1])
            raw = [a for a in command if a.endswith(".fits.fz")]
            dp.write_night(outdir, raw, config_hash="abc")
        return subprocess.CompletedProcess(command, self.reduce_code)


@pytest.fixture
def lnadb(tmp_path, monkeypatch):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    assert sqlalchemy
    import robo43.cli.db as cli_db

    engine = stub.make_engine()
    engine.paths = [str(tmp_path / "raw" / "20251107" / f"{s}.fits.fz") for s in ("a", "b")]
    for i, path in enumerate(engine.paths, start=1):
        stub.add_raw(engine, i, path)
    monkeypatch.setattr(cli_db, "make_engine", lambda _settings: engine)
    monkeypatch.setattr(engine, "dispose", lambda: None)
    monkeypatch.delenv("ROBO43_CONFIG", raising=False)
    return engine


def _db_run(tmp_path, *extra):
    return main(
        ["db", "run", "--instrume", "SPLUSINST", "--outroot", str(tmp_path / "out"),
         "--schema", "dev", *extra]
    )


def test_db_run_writes_a_manifest_calls_the_loader_and_no_rows(lnadb, tmp_path, monkeypatch):
    import robo43.db.run as db_run

    stages = _Stages()
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    assert _db_run(tmp_path, "--set", "db.loader_command=load-processed --yes") == 0
    path = tmp_path / "out" / "20251107" / "manifest.json"
    assert stages.calls[-1] == ["load-processed", "--yes", str(path)]
    assert [c[3] for c in stages.calls[:-1]] == ["reduce", "astrometry", "photometry"]
    assert set(stub.counts(lnadb).values()) == {0}
    manifest = _manifest(path)
    assert manifest["source_schema"] == "dev"
    assert (manifest["instrume"], manifest["telescop"]) == ("SPLUSINST", "T80S")
    assert manifest["run"]["command"].startswith("robo43 ")
    assert manifest["run"]["started_utc"] and manifest["run"]["finished_utc"]
    assert manifest["pipeline"]["instrument_profile"] == "t80s"
    assert [f["rawfile"] for f in manifest["frames"]] == ["a.fits.fz", "b.fits.fz"]
    assert len(manifest["masters"]) == 3


@pytest.mark.usefixtures("lnadb")
def test_db_run_reports_every_frame_when_reduce_dies(tmp_path, monkeypatch):
    import robo43.db.run as db_run

    stages = _Stages(reduce_code=-9, write=False)
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    night_dir = tmp_path / "out" / "20251107"
    night_dir.mkdir(parents=True)
    (night_dir / "manifest.json").write_text("{}")
    assert _db_run(tmp_path) == 1
    assert [c[3] for c in stages.calls] == ["reduce"]
    manifest = _manifest(night_dir / "manifest.json")
    assert [f["fail_bits"] for f in manifest["frames"]] == [["REDUCTION_EXCEPTION"]] * 2
    assert (night_dir / "manifest.json.prev").is_file()


def test_db_run_leaves_a_frame_that_failed_to_reprocess_alone(lnadb, tmp_path, monkeypatch):
    import robo43.db.run as db_run

    class _OneFails(_Stages):
        def __call__(self, command, **kwargs):
            done = super().__call__(command, **kwargs)
            if command[0] != "git" and command[3] == "reduce":
                outdir = Path(command[command.index("--outdir") + 1])
                rows = [
                    dp.status_row(lnadb.paths[0], outdir / "a_proc.fits"),
                    dp.status_row(lnadb.paths[1], None, "FAILED"),
                ]
                dp.write_status(outdir, rows)
            return done

    stages = _OneFails()
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    assert _db_run(tmp_path) == 0
    for command in stages.calls[1:]:
        assert [Path(a).name for a in command if a.endswith("_proc.fits")] == ["a_proc.fits"]
    frames = _manifest(tmp_path / "out" / "20251107" / "manifest.json")["frames"]
    assert [f["status"] for f in frames] == ["ok", "failed"]
    assert frames[1]["current_product_uuid"] == read_uuid(
        tmp_path / "out" / "20251107" / "b_proc.fits"
    )
