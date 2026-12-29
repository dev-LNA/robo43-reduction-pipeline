"""``robo43 polarimetry`` on synthetic reduced MEFs with injected Q and U."""

from __future__ import annotations

import csv
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from robo43.cli.main import main
from robo43.config import load_settings
from robo43.db.query import RawFrame
from robo43.db.run import _stage_command, parse_stages
from robo43.exceptions import ConfigError
from robo43.logging_setup import ROOT_LOGGER_NAME
from robo43.polarimetry import SequenceFail, read_sequence_product
from robo43.products.dq import DQ_DTYPE

SHAPE = (256, 256)
OFFSET = (41.3, 39.6)
K = 1.08
SKY = 200.0


@pytest.fixture(autouse=True)
def _reset_logging():
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    saved = list(logger.handlers), logger.level, logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in saved[0]:
            handler.close()
    logger.handlers, logger.level, logger.propagate = saved


#: (x, y of the lower beam, total flux, Q, U); the first one is the target.
FIELD = [
    (105.0, 108.0, 4.0e5, 0.040, -0.030),
    (30.0, 40.0, 9.0e4, 0.0, 0.0),
    (170.0, 30.0, 7.0e4, 0.010, 0.005),
    (40.0, 180.0, 5.0e4, -0.008, 0.002),
    (180.0, 165.0, 1.2e5, 0.0, 0.0),
]


def _write_frame(path, number, position, stars, *, obj, when, paired=True):
    rng = np.random.default_rng(number)
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    image = np.full(SHAPE, SKY)
    sigma = 2.2
    shift = rng.uniform(-3, 3, 2)
    psi = np.radians(22.5 * position)
    for x, y, flux, q, u in stars:
        z = q * np.cos(4 * psi) + u * np.sin(4 * psi)
        upper = flux / 2 * (1 + z)
        lower = flux / 2 * (1 - z) / K
        beams = [(x, y, lower), (x + OFFSET[0], y + OFFSET[1], upper)]
        for bx, by, total in beams if paired else beams[:1]:
            r2 = (xx - bx - shift[0]) ** 2 + (yy - by - shift[1]) ** 2
            image += total / (2 * np.pi * sigma**2) * np.exp(-r2 / (2 * sigma**2))
    err = np.sqrt(image + 25.0)
    image = image + rng.normal(0, 1, SHAPE) * err
    header = fits.Header()
    cards = {
        "BUNIT": "electron",
        "TELESCOP": "BC060",
        "INSTRUME": "Cam1",
        "INSTPROF": "cam1",
        "OBSTYPE": "OBJECT",
        "OBJECT": obj,
        "FILTER": "F2",
        "EXPTIME": 2.0,
        "DATE-OBS": when.isoformat(timespec="milliseconds").replace("+00:00", ""),
        "LAMINA": f"L{position:X}",
        "LAM-POS": str(position),
        "OUTPTAMP": "Conventional",
        "PREAMP": "5.1x",
        "GAIN": 0.7,
        "HBIN": 1,
        "VBIN": 1,
    }
    header.update(cards)
    fits.HDUList(
        [
            fits.PrimaryHDU(image.astype(np.float32), header=header),
            fits.ImageHDU(err.astype(np.float32), name="ERR"),
            fits.ImageHDU(np.zeros(SHAPE, DQ_DTYPE), name="DQ"),
        ]
    ).writeto(path)
    with fits.open(path, mode="update") as hdul:
        hdul[0].header["EXTNAME"] = "SCI"


def _write_sequence(directory, stars, *, obj, start, first=0, **kwargs):
    directory.mkdir(parents=True, exist_ok=True)
    begin = datetime(2026, 6, 28, 22, tzinfo=UTC) + timedelta(minutes=start)
    for position in range(8):
        number = first + position
        _write_frame(
            directory / f"20260628_CAM1_{number:06d}_proc.fits",
            number,
            position,
            stars,
            obj=obj,
            when=begin + timedelta(seconds=20 * position),
            **kwargs,
        )


def _status(outdir):
    with (outdir / "polarimetry_status.csv").open() as handle:
        return {row["object"]: row for row in csv.DictReader(handle)}


def test_recovers_injected_polarisation_and_checks_sparse_field(tmp_path):
    night = tmp_path / "20260628"
    _write_sequence(night, FIELD, obj="HD 1", start=0)
    single = [(105.0, 108.0, 3.0e5, -0.02, 0.01)]
    _write_sequence(night, single, obj="HD 2", start=10, first=100)
    outdir = tmp_path / "out"

    assert main(["polarimetry", "--np", "2", "--outdir", str(outdir), str(night)]) == 0

    rows = _status(outdir / "20260628")
    assert not (outdir / "polarimetry_status.csv").exists()
    rich, sparse = rows["HD 1"], rows["HD 2"]
    assert rich["status"] == sparse["status"] == "ok", (rich, sparse)
    assert rich["offset_method"] == "field" and int(rich["n_pairs"]) == 5
    assert sparse["offset_method"].startswith("sparse_checked(hd1_F2_")
    assert float(rich["beam_dx"]) == pytest.approx(OFFSET[0], abs=0.3)
    assert float(rich["beam_dy"]) == pytest.approx(OFFSET[1], abs=0.3)

    path = outdir / "20260628" / "polarimetry" / "hd1_F2_20260628_CAM1_000000_pol.fits"
    assert Path(rich["product"]) == path
    product = read_sequence_product(path)
    assert product.meta["STATUS"] == "OK" and product.meta["FAILFLAG"] == 0
    settings = load_settings(use_user_config=False, env={})
    polcfg = product.meta["POLCFG"]
    assert polcfg == rich["polcfg"] and len(polcfg) == 16 and polcfg != product.meta["PIPECFG"]
    assert product.meta["PIPECFG"] == settings.config_hash()
    assert product.meta["RETARDER"] == "half" and len(product.frames) == 8
    assert len(product.apertures) == 5 * 10
    target = product.sources[product.sources["target"]]
    assert len(target) == 1 and target["id"][0] == product.meta["TARGETID"]
    assert target["q"][0] == pytest.approx(0.040, abs=0.004)
    assert target["u"][0] == pytest.approx(-0.030, abs=0.004)
    assert target["p"][0] == pytest.approx(0.05, abs=0.004)
    assert target["k"][0] == pytest.approx(K, abs=0.01)

    other = read_sequence_product(sparse["product"]).sources
    assert other["q"][0] == pytest.approx(-0.02, abs=0.004)
    assert other["u"][0] == pytest.approx(0.01, abs=0.004)

    # A second run leaves the products alone unless --clobber is given.
    assert main(["polarimetry", "--outdir", str(outdir), str(night)]) == 0
    again = _status(outdir / "20260628")["HD 1"]
    assert again["status"] == "exists" and again["polcfg"] == polcfg

    changed = ["--set", "polarimetry.theta0_deg=12.5", "--clobber"]
    assert main(["polarimetry", *changed, "--outdir", str(outdir), str(night)]) == 0
    redone = read_sequence_product(path).meta
    assert redone["POLCFG"] != polcfg and redone["PIPECFG"] == product.meta["PIPECFG"]


def test_sequence_without_pairs_fails_with_bits(tmp_path):
    night = tmp_path / "20260628"
    _write_sequence(night, FIELD[:1], obj="lonely", start=0, paired=False)

    assert main(["polarimetry", "--outdir", str(night), str(night)]) == 0

    row = _status(night)["lonely"]
    expected = SequenceFail.NO_OFFSET | SequenceFail.TOO_FEW_PAIRS
    assert row["status"] == "failed" and int(row["failflag"]) == expected
    # --outdir is the night directory: no second night level.
    assert Path(row["product"]).parent == night / "polarimetry"
    product = read_sequence_product(row["product"])
    assert product.meta["STATUS"] == "FAILED" and product.meta["FAILFLAG"] == expected
    assert len(product.sources) == 0 and len(product.frames) == 8


def test_settings_defaults_and_validation():
    settings = load_settings(use_user_config=False, env={})
    pol = settings.polarimetry
    assert (pol.min_positions, pol.max_gap_s, pol.retarder_cam1, pol.e_beam) == (
        4, 600.0, "half", "upper",
    )
    assert pol.beam_flux_ratio == (0.5, 2.0) and len(pol.aperture_radii_px) == 10
    changed = load_settings(
        use_user_config=False, env={}, cli={"polarimetry.theta0_deg": "12.5"}
    )
    assert changed.config_hash() == settings.config_hash()
    assert changed.polarimetry_config_hash() != settings.polarimetry_config_hash()
    for bad in ({"polarimetry.e_beam": "left"}, {"polarimetry.sky_annulus_px": "30,20"}):
        with pytest.raises(ConfigError):
            load_settings(use_user_config=False, env={}, cli=bad)


def test_db_run_passes_products_without_in_place(tmp_path):
    assert parse_stages("polarimetry,reduce") == ("reduce", "polarimetry")
    frame = RawFrame(
        id=1, raw_path="/raw/20260628/20260628_CAM1_000001.fits", object="HD 1",
        filter="F2", exptime=2.0, instrume="Cam1", telescop="BC060",
    )
    command = _stage_command(
        "polarimetry", tmp_path, [frame], common=["--instrument", "cam1"],
        rms_max=0.3, existing_only=False,
    )
    assert command[3:] == [
        "polarimetry", "--instrument", "cam1", "--outdir", str(tmp_path),
        str(tmp_path / "20260628_CAM1_000001_proc.fits"),
    ]
