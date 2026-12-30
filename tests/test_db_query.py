"""Raw-frame selection on the SQLite stand-in for lnadb."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import text

from robo43.db.query import (
    instrument_table_name,
    night_of,
    parse_night,
    select_raw,
)
from robo43.exceptions import DatabaseError
from tests.fixtures import lnadb_stub as stub

N1 = "/data/T80S/raw/20251107"
N2 = "/data/T80S/raw/20251108"


@pytest.fixture
def engine():
    engine = stub.make_engine()
    stub.add_raw(engine, 1, f"{N1}/a.fits.fz", date_obs="2025-11-08T03:00:00")
    stub.add_raw(engine, 2, f"{N1}/b.fits.fz", date_obs="2025-11-08T01:00:00", filt="G")
    stub.add_raw(engine, 3, f"{N1}/zero.fits.fz", obstype="ZERO")
    stub.add_raw(engine, 4, f"{N2}/c.fits.fz", obj="OTHER", exptime=10.0,
                 date_obs="2025-11-09T01:00:00")
    # The night is the folder of the file, not any eight digits further up the path.
    stub.add_raw(engine, 5, "/data/20251107/raw/20251109/d.fits.fz",
                 date_obs="2025-11-10T01:00:00")
    return engine


def _ids(engine, **kwargs):
    kwargs.setdefault("instrume", "SPLUSINST")
    return [f.id for f in select_raw(engine, stub.db_settings(), **kwargs)]


def test_defaults_to_object_frames_ordered_by_date(engine):
    assert _ids(engine) == [2, 1, 4, 5]
    assert _ids(engine, obstype="ZERO") == [3]


def test_criteria(engine):
    assert _ids(engine, night="2025-11-07") == [2, 1]
    assert _ids(engine, night="20251108") == [4]
    assert _ids(engine, night_range=("20251108", "20251109")) == [4, 5]
    assert _ids(engine, object="MC0087", filter="R") == [1, 5]
    assert _ids(engine, exptime_min=50.0) == [2, 1, 5]
    assert _ids(engine, raw_ids=[4, 1]) == [1, 4]
    assert _ids(engine, night="20251107", limit=1) == [2]
    assert _ids(engine, instrume="splusinst") == []


def test_row_carries_the_child_table_columns(engine):
    frame = select_raw(engine, stub.db_settings(), instrume="SPLUSINST", raw_ids=[2])[0]
    assert (frame.filter, frame.instmode, frame.telescop) == ("G", "PHOTOMETRY", "T80S")
    assert frame.night == "20251107"
    assert _ids(engine, raw_paths=[frame.raw_path, "/nowhere"]) == [2]


def test_unprocessed_keeps_frames_without_a_good_row(engine):
    for raw_id, status, config, current in (
        (1, "reduced", "h1", True), (2, "failed", "h1", True),
        (4, "reduced_degraded", "h2", True), (5, "reduced", "h1", False),
    ):
        stub.execute(
            engine,
            "INSERT INTO dev.processed_table (raw_id, config_hash, proc_status, is_current)"
            " VALUES (:r, :c, :s, :i)",
            r=raw_id, c=config, s=status, i=current,
        )
    assert _ids(engine, unprocessed_config_hash="h1") == [2, 4, 5]
    assert _ids(engine, unprocessed_config_hash="h2") == [2, 1, 5]


def test_missing_lnapgdb_tables_exclude_nothing_with_warnings(caplog):
    engine = stub.make_engine(tables=False)
    stub.add_raw(engine, 1, f"{N1}/a.fits.fz")
    assert _ids(engine, unprocessed_config_hash="h1") == [1]
    assert [r.levelname for r in caplog.records] == ["WARNING", "WARNING"]
    assert "no processed_table" in caplog.text and "no raw_problem" in caplog.text


def test_suspect_and_corrupted_raw_files_are_not_selected(engine, caplog):
    stub.add_problem(engine, f"{N1}/a.fits.fz", "suspect")
    stub.add_problem(engine, f"{N1}/b.fits.fz", "corrupted")
    stub.add_problem(engine, f"{N2}/c.fits.fz", "cleared")
    assert _ids(engine) == [4, 5]
    assert "2 frame(s) skipped" in caplog.text
    # Excluded before --limit, and only when asked for.
    assert _ids(engine, limit=1) == [4]
    assert _ids(engine, exclude_problems=False) == [2, 1, 4, 5]


def _write_manifest(path, uid, night, frames, config="h1"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "manifest_uuid": uid, "night": night, "pipeline": {"config_hash": config},
        "frames": [
            {"rawpath": rawpath, "rawfile": rawfile, "status": status}
            for rawpath, rawfile, status in frames
        ],
    }))


def test_unprocessed_skips_frames_in_unloaded_manifests(engine, tmp_path):
    one, two = tmp_path / "20251107", tmp_path / "20251108"
    _write_manifest(one / "manifest.json", "u1", "20251107", [
        (f"{N1}/a.fits.fz", "a.fits.fz", "degraded"),
        (f"{N1}/b.fits.fz", "b.fits.fz", "failed"),
    ])
    # Matched by rawfile: the raw file has moved since.
    _write_manifest(two / "manifests" / "u2.json", "u2", "20251108",
                    [("/elsewhere/c.fits.fz", "c.fits.fz", "ok")])
    _write_manifest(two / "manifest.json", "u3", "20251108",
                    [("/data/20251107/raw/20251109/d.fits.fz", "d.fits.fz", "ok")], config="h2")
    select = {"unprocessed_config_hash": "h1", "outroot": tmp_path}
    assert _ids(engine, **select) == [2, 5]
    assert _ids(engine, **select, limit=1) == [2]
    assert _ids(engine, unprocessed_config_hash="h1") == [2, 1, 4, 5]

    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE dev.processed_load "
            "(manifest_uuid TEXT, night TEXT, loaded_at TEXT, status TEXT)"
        ))
        conn.execute(text(
            "INSERT INTO dev.processed_load (manifest_uuid, status) "
            "VALUES ('u1', 'loaded'), ('u2', 'failed')"
        ))
    assert _ids(engine, **select) == [2, 1, 5]


def test_names_and_nights():
    assert instrument_table_name("SPLUSINST") == "splusinst"
    assert instrument_table_name("Some Cam", "cam") == "cam"
    with pytest.raises(DatabaseError):
        instrument_table_name("x; drop table y")
    assert parse_night("2025-11-07") == "20251107"
    with pytest.raises(DatabaseError):
        parse_night("20251399")
    assert night_of("/x/y.fits", "2025-11-08T03:00:00") == "20251107"
    assert night_of("/x/y.fits") is None
