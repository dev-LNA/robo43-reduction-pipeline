"""Tests for robo43.db.scanner: the database-backed calibration NightScanner.

Science frames known to the raw tables (OBSTYPE OBJECT) are skipped without a header read;
everything else is read as the disk scanner reads it, so the pools are identical.  Uses the
SQLite stub of lnadb (tests/fixtures/lnadb_stub.py) and the synthetic FITS helpers of
tests/test_calib_pool.py.
"""

from __future__ import annotations

import contextlib
import logging

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy.exc import SQLAlchemyError

import robo43.cli.db as cli_db
from robo43.calib.pool import NightScanner
from robo43.cli.main import main
from robo43.config import DatabaseSettings
from robo43.db.scanner import DbNightScanner, make_night_scanner
from tests.fixtures import lnadb_stub as stub
from tests.test_calib_pool import _profile, _settings, _write

_LOGGER = "robo43.db.scanner"
_OBSTYPE = {"bias": "ZERO", "flat": "FLAT", "science": "OBJECT"}


@pytest.fixture(autouse=True)
def _reset_logging():
    with stub.restored_logging():
        yield


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def warnings(self) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno == logging.WARNING]


@contextlib.contextmanager
def _capture():
    logger = logging.getLogger(_LOGGER)
    handler = _Warnings()
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def _db_settings(schema_raw: str = "dev", **db):
    return _settings().replace(
        db=DatabaseSettings(schema_raw=schema_raw, **db)
    )


@pytest.fixture
def night(tmp_path):
    """A night directory with 3 bias, 2 flat and 4 science frames."""
    root = tmp_path / "raw" / "20251107"
    files = {
        "bias": [_write(root / f"bias_{i}.fits", frame_type="bias", seed=i) for i in range(3)],
        "flat": [_write(root / f"flat_{i}.fits", frame_type="flat", seed=10 + i) for i in range(2)],
        "science": [
            _write(root / f"sci_{i}.fits", frame_type="science", seed=20 + i) for i in range(4)
        ],
    }
    return root, files


def _register(engine, files, *, kinds=("bias", "flat", "science"), null=()):
    raw_id = 0
    for kind in kinds:
        for path in files[kind]:
            raw_id += 1
            obstype = None if path.name in null else _OBSTYPE[kind]
            stub.add_raw(engine, raw_id, str(path), obstype=obstype, filt="R")


def _names(frames) -> tuple[str, ...]:
    return tuple(m.path.name for m in frames)


def test_db_scanner_matches_disk_scanner_and_skips_science(night):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files)
    settings = _db_settings()

    disk = NightScanner(_profile(), settings)
    disk_frames = disk.calib_frames(root)
    scanner = DbNightScanner(_profile(), settings, engine)
    db_frames = scanner.calib_frames(root)

    assert _names(db_frames) == _names(disk_frames)
    assert len(db_frames) == 5
    assert scanner.skipped_by_db == 4
    assert scanner.unknown_to_db == 0
    assert scanner.headers_read == 5
    assert disk.headers_read == 9


def test_unknown_files_are_read(night):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files, kinds=("science",))
    settings = _db_settings()

    disk_frames = NightScanner(_profile(), settings).calib_frames(root)
    scanner = DbNightScanner(_profile(), settings, engine)
    db_frames = scanner.calib_frames(root)

    assert _names(db_frames) == _names(disk_frames)
    assert len(db_frames) == 5
    assert scanner.unknown_to_db == 5
    assert scanner.skipped_by_db == 4


def test_null_obstype_is_read(night):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files, null=(files["science"][0].name,))
    settings = _db_settings()

    disk_frames = NightScanner(_profile(), settings).calib_frames(root)
    scanner = DbNightScanner(_profile(), settings, engine)
    db_frames = scanner.calib_frames(root)

    assert _names(db_frames) == _names(disk_frames)
    assert all(m.frame_type in ("bias", "flat") for m in db_frames)
    assert scanner.skipped_by_db == 3
    assert scanner.headers_read == 6  # 5 calibration frames + the NULL-OBSTYPE science frame


def test_db_failure_falls_back_to_disk(tmp_path, night):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files)
    # the raw table lives in "nonexistent_schema", so the lookup fails
    settings = _db_settings(schema_raw="nonexistent_schema")
    second = tmp_path / "raw" / "20251108"
    _write(second / "bias_9.fits", frame_type="bias", seed=99)

    disk = NightScanner(_profile(), _db_settings())
    disk_first = disk.calib_frames(root)
    disk_second = disk.calib_frames(second)

    scanner = DbNightScanner(_profile(), settings, engine)
    with _capture() as log:
        db_first = scanner.calib_frames(root)
        db_second = scanner.calib_frames(second)

    assert _names(db_first) == _names(disk_first)
    assert _names(db_second) == _names(disk_second)
    assert scanner._db_failed is True
    assert len(log.warnings()) == 1
    assert "database lookup failed" in log.warnings()[0]
    assert scanner.skipped_by_db == 0
    assert "database lookup FAILED" in scanner.summary()


def test_make_night_scanner(monkeypatch):
    monkeypatch.delenv("ROBO43_DB_URL", raising=False)

    off = make_night_scanner(_profile(), _db_settings())
    assert type(off) is NightScanner

    with _capture() as log:
        no_url = make_night_scanner(_profile(), _db_settings(calib_pool_from_db=True))
    assert type(no_url) is NightScanner
    assert any("cannot open the database" in w for w in log.warnings())

    with _capture() as log:
        bad = make_night_scanner(
            _profile(), _db_settings(url="notadialect://nowhere", calib_pool_from_db=True)
        )
    assert type(bad) is NightScanner
    assert any("cannot open the database" in w for w in log.warnings())


@pytest.fixture
def db_cli(tmp_path, monkeypatch):
    engine = stub.make_engine()
    raw = str(tmp_path / "raw" / "20251107" / "a.fits.fz")
    stub.add_raw(engine, 1, raw)
    monkeypatch.setattr(cli_db, "make_engine", lambda _settings: engine)
    monkeypatch.setattr(engine, "dispose", lambda: None)
    monkeypatch.delenv("ROBO43_CONFIG", raising=False)
    return engine


@pytest.mark.usefixtures("db_cli")
def test_stage_flags_turn_on_db_pooling(tmp_path, capsys):
    code = main([
        "db", "run", "--instrume", "SPLUSINST", "--outroot", str(tmp_path / "out"),
        "--schema", "dev", "--dry-run", "--set", "db.calib_pool_from_db=false",
    ])
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    line = next(item for item in lines if item.startswith("[20251107 reduce]"))
    on = "--set db.calib_pool_from_db=true"
    assert "--set db.schema_raw=dev" in line
    assert on in line
    user_off = "--set db.calib_pool_from_db=false"
    assert line.index(on) < line.index(user_off)
    assert line.index("--set db.schema_raw=dev") < line.index(user_off)


def test_cache_and_summary(night):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files)
    scanner = DbNightScanner(_profile(), _db_settings(), engine)

    first = scanner.calib_frames(root)
    headers = scanner.headers_read
    second = scanner.calib_frames(root)

    assert second is first
    assert scanner.headers_read == headers == 5
    assert scanner.skipped_by_db == 4
    assert scanner.scanned == [root]
    assert "skipped by the database" in scanner.summary()


def test_problem_frames_are_excluded(night, caplog):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files)
    stub.add_problem(engine, str(files["bias"][0]), "corrupted")
    stub.add_problem(engine, str(files["flat"][0]), "suspect")
    stub.add_problem(engine, str(files["bias"][1]), "cleared")
    scanner = DbNightScanner(_profile(), _db_settings(), engine)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        frames = scanner.calib_frames(root)

    names = _names(frames)
    assert files["bias"][0].name not in names
    assert files["flat"][0].name not in names
    assert files["bias"][1].name in names
    assert len(frames) == 3
    assert scanner.excluded_as_problem == 2
    assert "raw file suspect or corrupted (raw_problem)" in caplog.text
    assert "2 raw file(s) skipped as suspect or corrupted" in scanner.summary()


def test_problem_match_by_resolved_path(tmp_path, night):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files)
    link = tmp_path / "linked_night"
    link.symlink_to(root, target_is_directory=True)
    stub.add_problem(engine, str((root / files["bias"][0].name).resolve()), "suspect")
    scanner = DbNightScanner(_profile(), _db_settings(), engine)

    frames = scanner.calib_frames(link)

    assert files["bias"][0].name not in _names(frames)
    assert len(frames) == 4
    assert scanner.excluded_as_problem == 1


def test_no_raw_problem_table_excludes_nothing(night):
    root, files = night
    engine = stub.make_engine(tables=False)
    _register(engine, files)
    settings = _db_settings()

    disk_frames = NightScanner(_profile(), settings).calib_frames(root)
    scanner = DbNightScanner(_profile(), settings, engine)
    db_frames = scanner.calib_frames(root)

    assert _names(db_frames) == _names(disk_frames)
    assert scanner.excluded_as_problem == 0
    assert scanner._db_failed is False


def test_problem_lookup_failure_excludes_nothing(night, monkeypatch, caplog):
    root, files = night
    engine = stub.make_engine()
    _register(engine, files)
    stub.add_problem(engine, str(files["bias"][0]), "corrupted")

    def _fail(*_args, **_kwargs):
        raise SQLAlchemyError("connection lost")

    monkeypatch.setattr("robo43.db.scanner.problem_paths", _fail)
    disk_frames = NightScanner(_profile(), _db_settings()).calib_frames(root)
    scanner = DbNightScanner(_profile(), _db_settings(), engine)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        frames = scanner.calib_frames(root)

    assert _names(frames) == _names(disk_frames)
    assert scanner.excluded_as_problem == 0
    assert "cannot read raw_problem" in caplog.text
    assert scanner._db_failed is True
