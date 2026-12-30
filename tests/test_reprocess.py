"""``db run --reprocess-queue``: lnapgdb's requests as a selection; SQLite stand-in, no stages."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("sqlalchemy")

import robo43.cli.db as cli_db
import robo43.db.run as db_run
from robo43.cli.main import main
from robo43.db.reprocess import select_reprocess
from robo43.exceptions import DatabaseError
from tests.fixtures import db_products as dp
from tests.fixtures import lnadb_stub as stub

N1, N2 = "20251107", "20251108"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.delenv("ROBO43_CONFIG", raising=False)
    with stub.restored_logging():
        yield


class Sky:
    """Raw frames 1-3 of night N1 (3 in filter G) and 4 of night N2, and an outroot."""

    def __init__(self, tmp_path: Path):
        self.engine = stub.make_engine()
        self.out = tmp_path / "out"
        self.paths = {}
        for raw_id, (night, stem) in enumerate(
            ((N1, "a"), (N1, "b"), (N1, "c"), (N2, "d")), start=1
        ):
            path = tmp_path / "raw" / night / f"{stem}.fits.fz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"raw")
            self.paths[stem] = str(path)
            stub.add_raw(self.engine, raw_id, str(path), filt="G" if stem == "c" else "R")

    def manifest(self, night: str = N1, name: str = "manifest.json", **content) -> None:
        path = self.out / night / name
        path.parent.mkdir(parents=True, exist_ok=True)
        base = {"manifest_uuid": name, "created_utc": "2025-11-08T00:00:00Z"}
        path.write_text(json.dumps({**base, **content}))

    def frame(self, stem: str, **masters) -> dict:
        return {
            "rawpath": self.paths[stem], "rawfile": f"{stem}.fits.fz",
            "product": {"uuid": f"p-{stem}"}, "masters": masters,
        }

    def select(self, **criteria):
        return select_reprocess(
            self.engine, stub.db_settings(), instrume="SPLUSINST", root=self.out, **criteria
        )


@pytest.fixture
def sky(tmp_path):
    return Sky(tmp_path)


def _ids(picked):
    return [f.id for f in picked.frames]


def test_frame_requests_select_their_raw_frame(sky, caplog):
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["b"], uuid="p-b")
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["d"], night="2025-11-08")
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["a"], status="done")
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["c"], status="cancelled")
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["c"], instrume="OTHERCAM")
    picked = sky.select()
    assert (_ids(picked), picked.n_pending, picked.n_taken) == ([2, 4], 2, 2)
    assert not picked.sequences and picked.rebuild_masters == ()
    assert _ids(sky.select(night=N2)) == [4]
    assert _ids(sky.select(night_range=(N1, N1))) == [2]
    assert _ids(sky.select(limit=1)) == [2]
    with caplog.at_level("INFO"):
        assert _ids(sky.select(raw_ids=[4])) == [4]
    assert "outside the other selectors" in caplog.text
    assert stub.counts(sky.engine)["processed_reproc"] == 5


def test_requests_without_a_usable_raw_frame_are_skipped_and_logged(sky, caplog):
    stub.add_request(sky.engine, "frame", rawpath="/gone/20251107/x.fits.fz")
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["a"])
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["b"])
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["c"])
    Path(sky.paths["a"]).unlink()
    stub.add_problem(sky.engine, sky.paths["b"], "corrupted")
    stub.add_problem(sky.engine, sky.paths["c"], "cleared")
    picked = sky.select()
    assert (_ids(picked), picked.n_pending, picked.n_taken) == ([3], 4, 1)
    assert "not in the SPLUSINST raw tables" in caplog.text
    assert "raw file missing" in caplog.text
    assert "suspect or corrupted" in caplog.text


def test_a_replaced_version_is_not_processed_again(sky, caplog):
    stub.add_request(sky.engine, "frame", rawpath=sky.paths["a"], uuid="old-a")
    assert _ids(sky.select()) == [1]
    sky.manifest(superseded=[{"uuid": "old-a", "kind": "product"}])
    with caplog.at_level("INFO"):
        assert _ids(sky.select()) == []
    assert "already replaced" in caplog.text


def test_master_requests_select_the_frames_that_name_the_master(sky):
    stub.add_request(sky.engine, "master", uuid="m-flat-r")
    sky.manifest(
        name="manifests/first.json",
        created_utc="2025-11-08T00:00:00Z",
        frames=[sky.frame("a", flat="m-flat-r"), sky.frame("b", flat="m-flat-r")],
    )
    # b has since been reduced with another flat; c never used this one.
    sky.manifest(
        created_utc="2025-11-09T00:00:00Z",
        frames=[sky.frame("b", flat="m-new"), sky.frame("c", flat="m-flat-g")],
    )
    picked = sky.select()
    assert (_ids(picked), picked.rebuild_masters) == ([1], ("m-flat-r",))


def test_master_request_that_no_frame_names(sky, caplog):
    stub.add_request(sky.engine, "master", uuid="m-bias")
    picked = sky.select()
    assert (_ids(picked), picked.rebuild_masters) == ([1, 2, 3], ("m-bias",))
    assert "every OBJECT frame of the night" in caplog.text
    # Once built again the old one is listed as superseded: nothing left to do.
    sky.manifest(frames=[], superseded=[{"uuid": "m-bias", "kind": "master"}])
    picked = sky.select()
    assert (_ids(picked), picked.rebuild_masters) == ([], ())


def test_sequence_requests_select_every_input_or_nothing(sky, caplog):
    stub.add_request(sky.engine, "sequence", uuid="seq-1")
    stub.add_request(sky.engine, "sequence", uuid="seq-unknown")
    sky.manifest(
        sequences=[
            {"uuid": "seq-1", "frames": [{"rawfile": "a.fits.fz"}, {"rawfile": "b.fits.fz"}]}
        ]
    )
    picked = sky.select()
    assert (_ids(picked), picked.sequences, picked.n_taken) == ([1, 2], True, 1)
    assert "no manifest lists sequence seq-unknown" in caplog.text

    assert _ids(sky.select(raw_ids=[1])) == []  # a selector that splits the sequence
    stub.add_problem(sky.engine, sky.paths["b"], "suspect")
    picked = sky.select()
    assert (_ids(picked), picked.sequences) == ([], False)
    assert "not every input frame" in caplog.text


def test_a_missing_queue_is_an_error():
    engine = stub.make_engine(tables=False)
    with pytest.raises(DatabaseError, match="processed_reproc"):
        select_reprocess(engine, stub.db_settings(), instrume="SPLUSINST", root=None)


def test_queued_masters_are_moved_out_of_calib(tmp_path):
    outdir = tmp_path / N1
    dp.write_masters(outdir / "calib", bias_inputs=["b.fits"], flat_inputs=["f.fits"])
    bias = outdir / "calib" / "master_bias.fits"
    uid = db_run.master_uuid(bias)
    db_run._set_aside_masters(outdir, [uid])
    assert not bias.exists() and (outdir / "superseded" / uid / bias.name).is_file()
    assert (outdir / "calib" / "master_flat_R_sky.fits").is_file()


# --------------------------------------------------------------------------- the command line


@pytest.fixture
def cli(sky, monkeypatch):
    monkeypatch.setattr(cli_db, "make_engine", lambda _settings: sky.engine)
    monkeypatch.setattr(sky.engine, "dispose", lambda: None)
    return sky


def _db(sky, action, *extra):
    args = ["db", action, "--instrume", "SPLUSINST", "--schema", "dev", "--reprocess-queue"]
    if action == "run":
        args += ["--outroot", str(sky.out)]
    return main([*args, *extra])


def test_list_shows_what_the_queue_asks_for(cli, capsys):
    stub.add_request(cli.engine, "frame", rawpath=cli.paths["b"])
    assert _db(cli, "list") == 0
    out = capsys.readouterr().out
    assert "reprocess queue: 1 pending request(s), 1 taken" in out and "1 frame(s)" in out


def test_dry_run_hands_the_masters_and_the_polarimetry_stage_on(cli, capsys):
    stub.add_request(cli.engine, "master", uuid="m-bias")
    stub.add_request(cli.engine, "sequence", uuid="seq-1")
    cli.manifest(sequences=[{"uuid": "seq-1", "frames": [{"rawfile": "a.fits.fz"}]}])
    assert _db(cli, "run", "--dry-run") == 0
    lines = capsys.readouterr().out.splitlines()
    stages = [line.split()[1] for line in lines if line.startswith(f"[{N1} ")]
    assert stages == ["reduce]", "astrometry]", "photometry]", "polarimetry]"]
    reduce = next(line for line in lines if line.startswith(f"[{N1} reduce]"))
    assert "delivery.rebuild_masters=m-bias" in reduce and "--clobber" in reduce
    assert not cli.out.joinpath(N1, "logs").exists()


def test_run_reprocesses_over_existing_products_and_writes_no_rows(cli, monkeypatch):
    stub.add_request(cli.engine, "frame", rawpath=cli.paths["a"])

    def stages(command, **_kwargs):
        if command[0] != "git" and command[3] == "reduce":
            outdir = Path(command[command.index("--outdir") + 1])
            dp.write_night(outdir, [cli.paths["a"]], config_hash="h")
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(db_run.subprocess, "run", stages)
    before = stub.counts(cli.engine)
    assert _db(cli, "run") == 0
    assert _db(cli, "run") == 0  # the product exists: the queue implies --clobber
    manifest = json.loads((cli.out / N1 / "manifest.json").read_text())
    assert [f["rawpath"] for f in manifest["frames"]] == [cli.paths["a"]]
    assert stub.counts(cli.engine) == before


@pytest.mark.parametrize(
    ("extra", "message"),
    [(("--unprocessed",), "drop --unprocessed"), (("--stages", "photometry"), "include reduce")],
)
def test_the_queue_needs_a_run_from_raw(cli, capsys, extra, message):
    assert _db(cli, "run", *extra) == 2
    assert message in capsys.readouterr().err
