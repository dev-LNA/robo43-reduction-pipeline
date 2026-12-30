"""``robo43 reduce`` leaves suspect and corrupted raw calibration frames out of every master.

Uses the SQLite stub of lnadb (tests/fixtures/lnadb_stub.py) as the database and the synthetic
FITS helpers of tests/test_calib_pool.py.
"""

from __future__ import annotations

import contextlib
import logging
import sys

import pytest
from astropy.io import fits

pytest.importorskip("sqlalchemy")

from sqlalchemy.exc import SQLAlchemyError

import robo43.config
import robo43.db.query
from robo43.calib.problem import ProblemFrames, load_problem_frames
from robo43.cli.main import main
from robo43.config import DatabaseSettings
from tests.fixtures import lnadb_stub as stub
from tests.test_calib_pool import _profile, _settings, _write

_LOGGER = "robo43.calib.problem"
_SKIPPED = "skipped: raw file suspect or corrupted (raw_problem)"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """No database from the developer's environment or configuration file."""
    monkeypatch.delenv("ROBO43_DB_URL", raising=False)
    monkeypatch.delenv("ROBO43_CONFIG", raising=False)
    monkeypatch.setattr(robo43.config, "USER_CONFIG_PATH", tmp_path / "no-config.toml")
    with stub.restored_logging():
        yield


@pytest.fixture
def engine(monkeypatch):
    """A configured database: the stub stands in for every engine robo43 makes."""
    engine = stub.make_engine()
    monkeypatch.setenv("ROBO43_DB_URL", "sqlite://")
    monkeypatch.setattr("robo43.db.session.make_engine", lambda _settings: engine)
    monkeypatch.setattr(engine, "dispose", lambda: None)
    return engine


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self, level: int) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno == level]


@contextlib.contextmanager
def _capture():
    logger = logging.getLogger(_LOGGER)
    handler = _Records()
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def _reduce(tmp_path, monkeypatch, inputs, *extra, profile=None):
    profile = profile or _profile()
    monkeypatch.setattr("robo43.cli.reduce.resolve_profile", lambda **_kw: profile)
    calib_dir, outdir = tmp_path / "calib", tmp_path / "output"
    code = main([
        "reduce", str(inputs),
        "--calibdir", str(calib_dir), "--outdir", str(outdir),
        "--no-overscan", "--loglevel", "INFO",
        "--set", "db.schema_raw=dev", *extra,
    ])
    return code, calib_dir, outdir


def _combined(master) -> set[str]:
    header = fits.getheader(master)
    return {header[key] for key in header if key.startswith("IMCMB")}


def _frames(night, kind, n, **kw):
    return [_write(night / f"{kind}_{i}.fits", frame_type=kind, seed=i, **kw) for i in range(n)]


def test_corrupted_bias_in_the_inputs_is_not_in_the_master(tmp_path, monkeypatch, engine):
    night = tmp_path / "raw" / "20240120"
    bias = _frames(night, "bias", 3)
    science = _write(night / "science.fits", frame_type="science")
    stub.add_problem(engine, str(bias[0]), "corrupted")
    stub.add_problem(engine, str(bias[1]), "cleared")
    stub.add_problem(engine, str(science), "suspect")  # science frames are not filtered here

    with _capture() as log:
        code, calib, outdir = _reduce(tmp_path, monkeypatch, night)

    assert code == 0
    assert _combined(calib / "master_bias.fits") == {bias[1].name, bias[2].name}
    assert (outdir / "science_proc.fits").exists()
    warnings = log.messages(logging.WARNING)
    assert len(warnings) == 1
    assert bias[0].name in warnings[0] and _SKIPPED in warnings[0]
    assert f"1 calibration frame(s) {_SKIPPED}" in log.messages(logging.INFO)


def test_a_night_with_only_bad_bias_borrows_good_ones(tmp_path, monkeypatch, engine):
    night = tmp_path / "raw" / "20240120"
    own = _frames(night, "bias", 1)
    _write(night / "science.fits", frame_type="science")
    earlier = _frames(tmp_path / "raw" / "20240119", "bias", 4)
    stub.add_problem(engine, str(own[0]), "corrupted")
    stub.add_problem(engine, str(earlier[0]), "suspect")

    code, calib, _ = _reduce(tmp_path, monkeypatch, night)

    assert code == 0
    master = calib / "master_bias.fits"
    assert _combined(master) == {p.name for p in earlier[1:]}
    assert fits.getheader(master)["BIASNGT"] == "20240119"


def test_suspect_flat_borrowed_by_the_fallback_is_excluded(tmp_path, monkeypatch, engine):
    night = tmp_path / "raw" / "20240120"
    _frames(night, "bias", 3)
    _write(night / "science.fits", frame_type="science")
    flats = _frames(tmp_path / "raw" / "20240119", "flat", 6, level=20000.0)
    stub.add_problem(engine, str(flats[0]), "suspect")

    code, calib, _ = _reduce(tmp_path, monkeypatch, night)

    assert code == 0
    (master,) = calib.glob("master_flat_R*.fits")
    assert _combined(master) == {p.name for p in flats[1:]}


@pytest.mark.parametrize("from_db", ["false", "true"])
def test_pools_exclude_and_raw_problem_is_read_once(tmp_path, monkeypatch, engine, from_db):
    night = tmp_path / "raw" / "20240120"
    _write(night / "science.fits", frame_type="science")
    other = tmp_path / "raw" / "20240122"
    bias = _frames(other, "bias", 4)
    flats = _frames(other, "flat", 6, level=20000.0)
    stub.add_problem(engine, str(bias[0]), "corrupted")
    stub.add_problem(engine, str(flats[0]), "suspect")
    calls = []
    real = robo43.db.query.problem_paths

    def _counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr("robo43.db.query.problem_paths", _counted)
    monkeypatch.setattr("robo43.db.scanner.problem_paths", _counted)
    profile = _profile(
        bias_pool=True, bias_pool_window_nights=5, bias_pool_target_frames=10,
        flat_pool=True, flat_pool_window_nights=5, flat_pool_target_frames=10,
    )

    with _capture() as log:
        code, calib, _ = _reduce(
            tmp_path, monkeypatch, night, "--set", f"db.calib_pool_from_db={from_db}",
            profile=profile,
        )

    assert code == 0
    assert _combined(calib / "master_bias.fits") == {p.name for p in bias[1:]}
    (master,) = calib.glob("master_flat_R*.fits")
    assert _combined(master) == {p.name for p in flats[1:]}
    assert len(calls) == 1
    if from_db == "false":
        assert len(log.messages(logging.WARNING)) == 2


def test_bias_borrowed_beyond_the_pool_window_is_excluded(tmp_path, monkeypatch, engine):
    night = tmp_path / "raw" / "20240120"
    _write(night / "science.fits", frame_type="science")
    old = _frames(tmp_path / "raw" / "20240110", "bias", 4)
    stub.add_problem(engine, str(old[0]), "corrupted")
    profile = _profile(bias_pool=True, bias_pool_window_nights=2, bias_pool_target_frames=10)

    code, calib, _ = _reduce(tmp_path, monkeypatch, night, profile=profile)

    assert code == 0
    assert _combined(calib / "master_bias.fits") == {p.name for p in old[1:]}


def test_no_database_configured_excludes_nothing(tmp_path, monkeypatch):
    def _never(_settings):
        raise AssertionError("no engine may be made without a database")

    monkeypatch.setattr("robo43.db.session.make_engine", _never)
    night = tmp_path / "raw" / "20240120"
    bias = _frames(night, "bias", 3)
    _write(night / "science.fits", frame_type="science")

    with _capture() as log:
        code, calib, _ = _reduce(tmp_path, monkeypatch, night)

    assert code == 0
    assert _combined(calib / "master_bias.fits") == {p.name for p in bias}
    assert log.messages(logging.INFO) == ["no database configured: raw_problem was not checked"]
    assert log.messages(logging.WARNING) == []


def test_lookup_failure_excludes_nothing(tmp_path, monkeypatch, engine):
    night = tmp_path / "raw" / "20240120"
    bias = _frames(night, "bias", 3)
    _write(night / "science.fits", frame_type="science")
    stub.add_problem(engine, str(bias[0]), "corrupted")

    def _fail(*_args):
        raise SQLAlchemyError("connection lost")

    monkeypatch.setattr("robo43.db.query.problem_paths", _fail)

    with _capture() as log:
        code, calib, _ = _reduce(tmp_path, monkeypatch, night)

    assert code == 0
    assert _combined(calib / "master_bias.fits") == {p.name for p in bias}
    (warning,) = log.messages(logging.WARNING)
    assert "cannot read raw_problem" in warning


def test_without_the_db_extra_nothing_is_checked(monkeypatch):
    monkeypatch.setenv("ROBO43_DB_URL", "sqlite://")
    monkeypatch.setitem(sys.modules, "sqlalchemy.exc", None)
    settings = _settings().replace(db=DatabaseSettings(schema_raw="dev"))

    with _capture() as log:
        problems = load_problem_frames(settings)

    assert problems.raw_paths == frozenset()
    assert log.messages(logging.INFO) == [
        "the [db] extra is not installed: raw_problem was not checked"
    ]


def test_problem_frames_match_the_resolved_path(tmp_path):
    real = tmp_path / "night"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    problems = ProblemFrames({str((real / "a.fits").resolve())})

    assert problems.excludes(tmp_path / "link" / "a.fits")
    assert problems.excludes(real / "a.fits")
    assert not problems.excludes(real / "b.fits")
    assert len(problems.skipped) == 1
