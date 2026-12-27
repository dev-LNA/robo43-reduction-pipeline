"""``robo43 db`` end to end on SQLite with the stage subprocesses mocked."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("sqlalchemy")

import robo43.cli.db as cli_db
import robo43.db.run as db_run
from robo43.cli.main import main
from robo43.config import load_settings
from tests.fixtures import db_products as dp
from tests.fixtures import lnadb_stub as stub


@pytest.fixture(autouse=True)
def _reset_logging():
    with stub.restored_logging():
        yield


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = stub.make_engine()
    paths = [str(tmp_path / "raw" / n / f"{stem}.fits.fz")
             for n, stem in (("20251107", "a"), ("20251107", "b"), ("20251108", "c"))]
    for i, path in enumerate(paths, start=1):
        stub.add_raw(engine, i, path)
    monkeypatch.setattr(cli_db, "make_engine", lambda _settings: engine)
    monkeypatch.setattr(engine, "dispose", lambda: None)
    monkeypatch.delenv("ROBO43_CONFIG", raising=False)
    engine.paths = paths
    return engine


class FakeStages:
    """Stands in for ``subprocess.run``: ``reduce`` drops synthetic products."""

    def __init__(self, fail: str | None = None):
        self.calls: list[list[str]] = []
        self.fail = fail

    def __call__(self, command, **_kwargs):
        self.calls.append(command)
        stage = command[3]
        if stage == self.fail:
            return subprocess.CompletedProcess(command, 2)
        if stage == "reduce":
            outdir = Path(command[command.index("--outdir") + 1])
            raw = [a for a in command if a.endswith(".fits.fz")]
            dp.write_night(outdir, raw, config_hash=load_settings().config_hash())
        return subprocess.CompletedProcess(command, 0)


def _db(*args):
    return main(["db", *args, "--schema", "dev"])


def _run(tmp_path, *extra):
    return _db("run", "--instrume", "SPLUSINST", "--outroot", str(tmp_path / "out"), *extra)


@pytest.mark.usefixtures("db")
def test_list_prints_and_writes_csv(tmp_path, capsys):
    assert _db("list", "--instrume", "SPLUSINST", "--night", "2025-11-07") == 0
    assert "2 frame(s) selected" in capsys.readouterr().out
    target = tmp_path / "sel.csv"
    assert _db("list", "--instrume", "SPLUSINST", "--limit", "1", "--csv", str(target)) == 0
    with target.open() as handle:
        assert [r["id"] for r in csv.DictReader(handle)] == ["1"]


def test_run_dry_run_prints_commands_and_writes_nothing(db, tmp_path, capsys, monkeypatch):
    stages = FakeStages()
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    assert _run(tmp_path, "--night", "20251107", "--dry-run", "--np", "3", "--rms-max", "0.5",
                "--set", "K=V") == 0
    out = capsys.readouterr().out
    assert "2 frame(s) selected" in out
    lines = [line for line in out.splitlines() if line.startswith("[20251107 ")]
    assert [line.split()[1] for line in lines] == ["reduce]", "astrometry]", "photometry]"]
    for line in lines:
        assert "-m robo43.cli.main" in line
        assert "--np 3" in line and "--set K=V" in line and "--instrument t80s" in line
    assert "--calibdir" in lines[0] and db.paths[0] in lines[0]
    assert "--in-place --rms-max 0.5" in lines[1] and "a_proc.fits" in lines[1]
    assert stages.calls == []
    assert set(stub.counts(db).values()) == {0}
    assert not (tmp_path / "out").exists()


@pytest.mark.usefixtures("db")
def test_common_flags_before_the_action_are_kept(tmp_path, capsys):
    assert main(["db", "--np", "5", "run", "--instrume", "SPLUSINST", "--outroot",
                 str(tmp_path / "o"), "--schema", "dev", "--dry-run"]) == 0
    assert "--np 5" in capsys.readouterr().out


def test_run_processes_each_night_and_records_it(db, tmp_path, monkeypatch, capsys):
    stages = FakeStages()
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    assert _run(tmp_path) == 0
    assert [c[3] for c in stages.calls] == ["reduce", "astrometry", "photometry"] * 2
    (run,) = stub.rows(db, "processing_run")
    assert (run["status"], run["n_selected"], run["n_ok"], run["n_failed"]) == ("done", 3, 3, 0)
    assert (run["instrument"], run["stages"]) == ("t80s", "reduce,astrometry,photometry")
    assert run["selection"]["instrume"] == "SPLUSINST"
    assert run["finished_at"] is not None
    counts = stub.counts(db)
    assert (counts["calib_master"], counts["processed_table"]) == (6, 3)
    assert counts["processed_photometry"] == 3
    assert (tmp_path / "out" / "20251108" / "logs" / "reduce.log").is_file()
    assert "3 reduced" in capsys.readouterr().out

    # Re-ingesting the whole output root changes nothing but adds its own run row.
    assert _db("ingest", str(tmp_path / "out")) == 0
    assert stub.counts(db) == {**counts, "processing_run": 2}
    assert _db("ingest", str(tmp_path / "out"), "--run-id", str(run["id"])) == 0
    assert stub.counts(db) == {**counts, "processing_run": 2}

    # --unprocessed now selects nothing, and nothing is recorded for it.
    assert _run(tmp_path, "--unprocessed") == 0
    assert stub.counts(db)["processing_run"] == 2


def test_run_refuses_to_reduce_onto_existing_products(db, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(db_run.subprocess, "run", FakeStages())
    assert _run(tmp_path, "--night", "20251107") == 0
    before = stub.counts(db)
    assert _run(tmp_path, "--night", "20251107") == 2
    assert "already exist" in capsys.readouterr().err
    assert stub.counts(db) == before
    assert _run(tmp_path, "--night", "20251107", "--clobber") == 0
    assert stub.counts(db)["processed_table"] == 2


def test_failed_reduce_marks_the_run(db, tmp_path, monkeypatch):
    monkeypatch.setattr(db_run.subprocess, "run", FakeStages(fail="reduce"))
    assert _run(tmp_path, "--night", "20251107") == 1
    (run,) = stub.rows(db, "processing_run")
    assert (run["status"], run["n_ok"], run["n_failed"]) == ("failed", 0, 2)
    assert "reduce exited 2" in run["error"]
    assert stub.counts(db)["processed_table"] == 0


def test_failed_later_stage_still_records_the_products(db, tmp_path, monkeypatch):
    stages = FakeStages(fail="astrometry")
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    assert _run(tmp_path, "--night", "20251107") == 1
    assert [c[3] for c in stages.calls] == ["reduce", "astrometry"]
    assert stub.counts(db)["processed_table"] == 2


def test_interrupted_run_is_marked_failed(db, tmp_path, monkeypatch):
    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(db_run.subprocess, "run", interrupt)
    assert _run(tmp_path, "--night", "20251107") == 130
    (run,) = stub.rows(db, "processing_run")
    assert run["status"] == "failed"
    assert run["error"].startswith("KeyboardInterrupt")


def test_database_errors_are_reported(monkeypatch, capsys):
    engine = stub.make_engine(tables=False)
    monkeypatch.setattr(cli_db, "make_engine", lambda _settings: engine)
    assert _db("list", "--instrume", "SPLUSINST", "--unprocessed") == 2
    assert "error: database error" in capsys.readouterr().err
