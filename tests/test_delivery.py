"""Staged delivery (``docs/CONTRACT_lnapgdb.md`` section 6); synthetic frames only.

No test creates or pushes a git tag: ``tag_release`` is replaced, or its git calls are.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

import robo43.products.delivery as delivery
from robo43.calib.master import MasterFrame
from robo43.calib.seal import seal, sealed_form, unseal
from robo43.cli.main import main
from robo43.config import load_settings
from robo43.exceptions import ConfigError, DeliveryError, DeliveryRefused
from robo43.instruments.profile import resolve_profile
from robo43.polarimetry.product import write_sequence_product
from robo43.products.delivery import (
    code_problems,
    compress_product,
    config_snapshot,
    deliver_night,
    guard_stage_paths,
    restore_masters,
    verify_checksums,
    verify_compressed,
)
from robo43.products.manifest import build_manifest
from robo43.products.mef import calibration_cards
from robo43.provenance import sha256_file
from tests.fixtures import db_products as dp
from tests.fixtures import lnadb_stub as stub

DEFAULT_PIPECFG = "01b48d103e163bfe"
NIGHT = "20251107"


@pytest.fixture(autouse=True)
def pins(monkeypatch):
    """The database a delivery asks for released files: a stand-in with none in ``dev``."""
    engine = stub.make_engine()
    monkeypatch.setattr(engine, "dispose", lambda: None)
    monkeypatch.setattr("robo43.db.session.make_engine", lambda _settings: engine)
    return engine


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for name in ("ROBO43_CONFIG", "ROBO43_DELIVERY_ARCHIVE_ROOT"):
        monkeypatch.delenv(name, raising=False)

    def no_git(*args):
        raise AssertionError(f"a test reached git: {args}")

    monkeypatch.setattr(delivery, "_git", no_git)
    with stub.restored_logging():
        yield


class Tags:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, sha: str) -> str:
        self.calls.append(sha)
        return f"deliver/{sha}"


@pytest.fixture
def tags(monkeypatch):
    calls = Tags()
    monkeypatch.setattr(delivery, "tag_release", calls)
    return calls


@pytest.fixture
def frozen(monkeypatch):
    """The code passes the frozen check."""
    monkeypatch.setattr(delivery, "code_problems", lambda _shas=(): [])


def _settings(tmp_path: Path, **extra):
    cli = {
        "db.schema_raw": "dev",
        "delivery.staging_root": str(tmp_path / "staging"),
        "delivery.archive_root": str(tmp_path / "archive"),
        **extra,
    }
    return load_settings(use_user_config=False, env={}, cli=cli)


def _sci(path: Path) -> np.ndarray:
    """Noise with zeros, NaN, an infinity and constant rows (stored losslessly)."""
    data = np.random.default_rng(3).normal(500.0, 20.0, (80, 96)).astype(np.float32)
    data[4] = 0.0
    data[5] = 7.5
    data[10, 10] = np.nan
    data[11, 11] = np.inf
    data[20, :30] = 0.0
    with fits.open(path, mode="update") as hdul:
        hdul[0].data[...] = data
    return data


def _stage(
    tmp_path: Path,
    settings,
    *stems: str,
    catalog: bool = True,
    stamp: bool = True,
    masters: bool = True,
) -> Path:
    """A staging night as ``db run`` leaves it: masters, products, catalogues, manifest."""
    night = settings.delivery.staging_root / "t80s" / NIGHT
    raw = [str(tmp_path / "raw" / NIGHT / f"{stem}.fits.fz") for stem in stems]
    if masters:
        dp.write_masters(night / "calib", bias_inputs=["b1.fits"], flat_inputs=["f1.fits"])
    profile = resolve_profile(name="t80s")
    products = []
    for stem, rawpath in zip(stems, raw, strict=True):
        cards = {"PRODUUID": f"prod-{stem}-{tmp_path.name}", "RAWPATH": rawpath}
        if stamp:
            cards["INSTPSHA"] = profile.sha256
        path = dp.write_product(
            night / f"{stem}_proc.fits",
            config_hash=settings.config_hash(),
            catalog=False,
            **cards,
        )
        _sci(path)
        if catalog:
            _catalog(path, cards["PRODUUID"], f"cat-{stem}")
        products.append(path)
    dp.write_status(night, [dp.status_row(r, p) for r, p in zip(raw, products, strict=True)])
    (night / "photometry_status.csv").write_text("path,status\n")
    build_manifest(night, run_info={"stages": ["reduce", "astrometry", "photometry"]})
    return night


def _catalog(product: Path, parent: str, uid: str, *, zp: bool = True) -> Path:
    path = product.with_name(product.name.removesuffix("_proc.fits") + "_cat.fits")
    primary = fits.PrimaryHDU()
    primary.header["CATUUID"] = uid
    primary.header["PARNUUID"] = parent
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column("NUMBER", "J", array=np.arange(5)),
            fits.Column("MAG_AUTO", "E", array=np.array([1, 2, np.nan, 4, 5])),
        ],
        name="CATALOG",
    )
    table.header["ZPMETH"] = "gaia_phot" if zp else "none"
    if zp:
        table.header["ZP"] = 23.1
    fits.HDUList([primary, table]).writeto(path, overwrite=True, checksum=True)
    return path


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _archive(settings) -> Path:
    return settings.delivery.archive_root / "t80s" / NIGHT


# --------------------------------------------------------------------------- settings


def test_delivery_settings_stay_out_of_pipecfg(tmp_path):
    default = load_settings(use_user_config=False, env={})
    assert default.delivery.archive_root is None and default.delivery.tag
    assert str(default.delivery.staging_root) == "/ssdsto1/data/tmp/robo43-staging"
    assert default.config_hash() == DEFAULT_PIPECFG and default.delivery.stamps
    assert _settings(tmp_path, **{"delivery.tag": False}).config_hash() == DEFAULT_PIPECFG
    off = _settings(tmp_path, **{"delivery.stamps": False})
    assert off.config_hash() == DEFAULT_PIPECFG
    assert off.polarimetry_config_hash() == default.polarimetry_config_hash()
    assert default.polarimetry_config_hash() == "e6f634e3d201a27c"


def test_production_config_turns_delivery_on_and_keeps_pipecfg():
    production = Path(__file__).resolve().parents[1] / "config" / "lna-production.toml"
    settings = load_settings(config_file=production, use_user_config=False, env={})
    assert settings.delivery.archive_root == Path("/mnt/sto01/processed")
    assert delivery.delivery_enabled(settings)
    assert settings.config_hash() == DEFAULT_PIPECFG


@pytest.mark.parametrize(
    "cli",
    [
        {"delivery.archive_root": ""},
        {"delivery.archive_root": "relative/dir"},
        {"delivery.staging_root": "/a", "delivery.archive_root": "/a/b"},
    ],
)
def test_delivery_roots_must_be_separate_absolute_paths(cli):
    with pytest.raises(ConfigError, match="delivery"):
        load_settings(use_user_config=False, env={}, cli=cli)


def test_config_snapshot_reproduces_pipecfg_and_leaves_the_profile_its_rms_limit(tmp_path):
    for extra in ({}, {"photometry.min_sources": 7, "astrometry.rms_max_arcsec": 0.45}):
        settings = _settings(tmp_path, **extra)
        path = tmp_path / "snapshot.toml"
        path.write_text(config_snapshot(settings))
        again = load_settings(config_file=path, use_user_config=False, env={})
        assert again.config_hash() == settings.config_hash()
        assert again.astrometry_for(0.6).rms_max_arcsec == extra.get(
            "astrometry.rms_max_arcsec", 0.6
        )
        assert set(tomllib.loads(path.read_text())) == {
            "astrometry", "calib", "coadd", "photometry", "targets",
        }


# --------------------------------------------------------------------------- compression


def test_compression_is_deterministic_bounded_and_checksummed(tmp_path):
    source = dp.write_product(tmp_path / "a_proc.fits", config_hash="x", HISTORY="kept")
    data = _sci(source)
    first, second = tmp_path / "1.fits.fz", tmp_path / "2.fits.fz"
    compress_product(source, first, {"PRODSUPR": "old"})
    compress_product(source, second, {"PRODSUPR": "old"})
    assert first.read_bytes() == second.read_bytes()
    verify_compressed(source, first)
    assert verify_checksums(first) == 5  # empty primary, SCI, ERR, DQ, CATALOG

    with fits.open(first) as packed, fits.open(source) as original:
        assert packed[0].data is None
        sci = packed["SCI"]
        assert isinstance(sci, fits.CompImageHDU) and sci.header["PRODSUPR"] == "old"
        for key in ("OBJECT", "PIPECFG", "KWSRC1", "BUNIT"):
            if key in original[0].header:
                assert sci.header[key] == original[0].header[key]
        out = sci.data
        assert np.isnan(out[10, 10]) and np.isposinf(out[11, 11])
        assert np.all(out[4] == 0) and np.all(out[5] == 7.5) and np.all(out[20, :30] == 0)
        finite = np.isfinite(data)
        # q = 16: the step is the tile noise / 16.
        assert 0 < np.max(np.abs(out[finite] - data[finite])) < 2 * 20.0 / 16
        assert not np.array_equal(out, data, equal_nan=True)
        assert np.array_equal(packed["DQ"].data, original["DQ"].data)
    with fits.open(first, disable_image_compression=True) as raw:
        assert raw[1].header["ZCMPTYPE"] == "RICE_1"
        assert raw[1].header["ZQUANTIZ"] == "SUBTRACTIVE_DITHER_2"
        assert raw[1].header["ZDITHER0"] > 0
        assert raw[3].header["ZCMPTYPE"] == "RICE_1" and "ZQUANTIZ" not in raw[3].header


def test_verification_catches_changed_pixels_and_corruption(tmp_path):
    source = dp.write_product(tmp_path / "a_proc.fits", config_hash="x")
    _sci(source)
    target = tmp_path / "a.fits.fz"
    compress_product(source, target)
    with fits.open(source, mode="update") as hdul:
        hdul[0].data[30, 30] += 50.0
    with pytest.raises(DeliveryError, match="quantisation step"):
        verify_compressed(source, target)
    content = bytearray(target.read_bytes())
    content[-2000] ^= 0xFF
    content[len(content) // 2] ^= 0xFF
    target.write_bytes(content)
    with pytest.raises(DeliveryError, match="checksum"):
        verify_checksums(target)


# --------------------------------------------------------------------------- delivery


def _assert_untagged(manifest: dict) -> None:
    for frame in manifest["frames"]:
        assert "PIPETAG" not in fits.getheader(frame["product"]["path"], "SCI")
        assert "PIPETAG" not in fits.getheader(frame["catalog"]["path"])
        assert frame["metrics"]["PIPETAG"] is None


@pytest.mark.usefixtures("frozen")
def test_delivery_moves_the_night_and_records_it(tmp_path, tags):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a", "b")
    staged = _json(night / "manifest.json")
    path = deliver_night(night, settings)
    archive = _archive(settings)
    assert path == archive / "manifest.json"
    manifest = _json(path)
    assert manifest["frozen"] is True and manifest["outdir"] == str(archive)
    assert manifest["manifest_uuid"] != staged["manifest_uuid"]
    assert tags.calls == [delivery.robo43.git_sha()]
    assert manifest["delivery"]["tag"] == f"deliver/{tags.calls[0]}"

    for stem, frame in zip("ab", manifest["frames"], strict=True):
        product, catalog = frame["product"], frame["catalog"]
        tag = manifest["delivery"]["tag"]
        assert fits.getheader(product["path"], "SCI")["PIPETAG"] == tag
        assert fits.getheader(catalog["path"])["PIPETAG"] == tag
        assert frame["metrics"]["PIPETAG"] == tag
        assert product["path"] == str(archive / f"{stem}_proc.fits.fz")
        assert catalog["path"] == str(archive / f"{stem}_cat.fits")
        assert product["sha256"] == sha256_file(product["path"])
        assert catalog["sha256"] == sha256_file(catalog["path"])
        assert product["supersedes"] is None
        assert verify_checksums(Path(catalog["path"])) == 2
        assert Path(product["config"]).name == f"{settings.config_hash()}.toml"
        profile = resolve_profile(name="t80s")
        assert Path(product["profile"]).read_bytes() == profile.path.read_bytes()
        assert frame["metrics"]["INSTPSHA"] == profile.sha256
    for master in manifest["masters"]:
        assert "PIPETAG" not in fits.getheader(master["path"], 1)  # sealed, never rewritten
        assert master["path"].startswith(str(archive / "calib"))
        assert master["sha256"] == sha256_file(master["path"])
        assert master["path"].endswith(f".{master['sha256'][:8]}.fits.fz")
        assert verify_checksums(Path(master["path"])) >= 2
    assert len(list((archive / "calib").glob("coldpix_R_sky.*.fits.fz"))) == 1
    assert not list((archive / "calib").glob("*.fits"))

    # Staging keeps only history.
    assert not list(night.rglob("*.fits*")) and not (night / "manifest.json").exists()
    assert (night / "manifests" / f"{staged['manifest_uuid']}.json").is_file()
    assert (night / "photometry_status.csv.prev").is_file()
    assert not list(archive.rglob("*.partial"))


@pytest.mark.usefixtures("frozen", "tags")
def test_rerun_replaces_and_deletes_the_delivered_files(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    first = _json(deliver_night(night, settings))
    old = first["frames"][0]["product"]
    old_bytes = Path(old["path"]).read_bytes()
    snapshots = [Path(old["config"]), Path(old["profile"])]
    before = [p.read_bytes() for p in snapshots]

    night = _stage(tmp_path, settings, "a")
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        hdul[0].header["PRODUUID"] = "prod-new"
    _catalog(night / "a_proc.fits", "prod-new", "cat-new")
    build_manifest(night, run_info={"stages": ["reduce", "photometry"]})
    second = _json(deliver_night(night, settings))

    product = second["frames"][0]["product"]
    assert product["uuid"] == "prod-new" and product["supersedes"] == old["uuid"]
    assert Path(product["path"]).read_bytes() != old_bytes
    assert fits.getheader(product["path"], "SCI")["PRODSUPR"] == old["uuid"]
    # Every replaced version is listed with what it was and what became of its file.
    old_cat = first["frames"][0]["catalog"]
    assert [s for s in second["superseded"] if s["kind"] not in ("master", "stamp")] == [
        {"uuid": entry["uuid"], "kind": kind, "path": entry["path"], "sha256": entry["sha256"],
         "superseded_by": new, "file_state": "deleted"}
        for kind, entry, new in (("product", old, "prod-new"), ("catalog", old_cat, "cat-new"))
    ]
    archive = _archive(settings)
    assert sorted(p.name for p in archive.glob("*.fits*")) == ["a_cat.fits", "a_proc.fits.fz"]
    assert not (archive / "superseded").exists()
    assert [p.read_bytes() for p in snapshots] == before
    assert (archive / "manifests" / f"{first['manifest_uuid']}.json").is_file()

    # A new version without a catalogue (unsolved) deletes the old catalogue.
    night = _stage(tmp_path, settings, "a", catalog=False)
    third = _json(deliver_night(night, settings, force_replace=True))
    gone = [s for s in third["superseded"] if s["kind"] == "catalog"]
    assert [(s["uuid"], s["superseded_by"], s["file_state"]) for s in gone] == [
        ("cat-new", None, "deleted")
    ]
    assert gone[0]["sha256"] == second["frames"][0]["catalog"]["sha256"]
    assert third["frames"][0]["catalog"] is None
    assert not (archive / "a_cat.fits").exists()


def test_sealed_master_is_lossless_deterministic_and_named_by_content(tmp_path):
    data = np.random.default_rng(5).normal(0.0, 3.0, (64, 48)).astype(np.float32)
    data[1, 1], data[2, 2], data[3, 3] = np.nan, np.inf, -0.0
    path = MasterFrame(data=data, variance=data**2, mask=data > 0).write(tmp_path / "mask.fits")
    assert sealed_form(path) == path
    sealed = seal(path)
    assert sealed.name == f"mask.{sha256_file(sealed)[:8]}.fits.fz" and sealed_form(path) == sealed
    assert verify_checksums(sealed) == 4
    # Products name the form that is archived, not the working file.
    cards = {key: value for key, value, _ in calibration_cards(bias=path) if key != "HISTORY"}
    history = [value for key, value, _ in calibration_cards(bias=path) if key == "HISTORY"]
    assert cards["BIASFIL"] == sealed.name
    assert history == [f"BIASFIL sha256={sha256_file(sealed)}"]
    first = sealed.read_bytes()
    sealed.unlink()
    assert seal(path).read_bytes() == first
    back = unseal(sealed, tmp_path / "back.fits")
    with fits.open(path) as a, fits.open(back) as b:
        assert [h.name for h in a] == [h.name for h in b]
        for x, y in zip(a, b, strict=True):
            assert x.data.dtype == y.data.dtype and x.data.tobytes() == y.data.tobytes()
        assert a[0].header["PRODUUID"] == b[0].header["PRODUUID"]
    # A master written again is not paired with the old form.
    MasterFrame(data=data + 1).write(path, overwrite=True)
    assert sealed_form(path) == path


def test_rerun_gets_the_delivered_masters_back(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    calib = night / "calib"
    original = MasterFrame.load(calib / "master_bias.fits").data
    with fits.open(calib / "mask.fits") as hdul:
        mask = [(h.name, np.array(h.data)) for h in hdul if h.data is not None]
    first = _json(deliver_night(night, settings, allow_unfrozen=True))
    delivered = {Path(e["path"]).name: e["sha256"] for e in first["masters"]}
    assert not list(calib.rglob("*.fits*"))

    off = _settings(tmp_path, **{"delivery.reuse_masters": False})
    assert restore_masters(off, calib) == []
    assert restore_masters(settings, tmp_path / "elsewhere" / "calib") == []

    restored = restore_masters(settings, calib)
    # The cold-pixel map is delivered but not listed in the manifest; a rebuilt mask needs it.
    assert len(restored) == len(delivered) + 1 and restored[-1].name == "mask.fits"
    assert (calib / "coldpix_R_sky.fits").is_file()
    assert np.array_equal(MasterFrame.load(calib / "master_bias.fits").data, original)
    with fits.open(calib / "mask.fits") as hdul:  # the DQ image and the CATFLAGS table
        assert [name for name, _ in mask] == [h.name for h in hdul if h.data is not None]
        for name, data in mask:
            assert np.array_equal(hdul[name].data, data)
    for path in restored:
        if not path.name.startswith("coldpix"):
            form = sealed_form(path)
            assert delivered[form.name] == sha256_file(form)
    assert restore_masters(settings, calib) == []  # existing files stay
    # Products reduced now name the archived files, and delivery adds none.
    before = sorted((_archive(settings) / "calib").iterdir())
    night = _stage(tmp_path, settings, "a", masters=False)
    second = _json(deliver_night(night, settings, allow_unfrozen=True))
    assert sorted((_archive(settings) / "calib").iterdir()) == before
    assert {Path(e["path"]).name: e["sha256"] for e in second["masters"]} == delivered


def test_a_replaced_master_is_listed_and_kept(tmp_path):
    settings = _settings(tmp_path)
    first = _json(deliver_night(_stage(tmp_path, settings, "a"), settings, allow_unfrozen=True))
    # Masters built again: the same pixels under a new PRODUUID.
    night = _stage(tmp_path, settings, "a")
    second = _json(deliver_night(night, settings, allow_unfrozen=True))

    def by_name(entries):
        return {Path(e["path"]).name.split(".")[0]: e for e in entries}

    old, new = by_name(first["masters"]), by_name(second["masters"])
    listed = by_name(s for s in second["superseded"] if s["kind"] == "master")
    assert set(listed) == set(old) and listed
    for name, entry in listed.items():
        assert entry == {
            "uuid": old[name]["uuid"], "kind": "master", "path": old[name]["path"],
            "sha256": old[name]["sha256"], "superseded_by": new[name]["uuid"],
            "file_state": "kept",
        }
        assert sha256_file(entry["path"]) == entry["sha256"]


def test_product_cards_must_name_a_delivered_master(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    sealed = seal(night / "calib" / "master_bias.fits")
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        hdul[0].header["BIASSHA"] = sha256_file(night / "calib" / "master_bias.fits")
    build_manifest(night, run_info={"stages": ["photometry"]})
    with pytest.raises(DeliveryError, match="BIASSHA"):
        deliver_night(night, settings, allow_unfrozen=True)
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        hdul[0].header["BIASSHA"] = sha256_file(sealed)
    build_manifest(night, run_info={"stages": ["photometry"]})
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    product = manifest["frames"][0]["product"]["path"]
    named = fits.getheader(product, "SCI")["BIASSHA"]
    assert named == sha256_file(_archive(settings) / "calib" / sealed.name)


def _restage(tmp_path, settings, *, solved=True, zero_point=True, catalog=True, stems=("a",)):
    """A second version of the delivered ``stems``; the flags break the first of them."""
    night = _stage(tmp_path, settings, *stems)
    for number, stem in enumerate(stems):
        product = night / f"{stem}_proc.fits"
        with fits.open(product, mode="update") as hdul:
            hdul[0].header["PRODUUID"] = f"new-{stem}"
            hdul[0].header["ASTRSOLV"] = solved or number > 0
        path = _catalog(product, f"new-{stem}", f"newcat-{stem}", zp=zero_point or number > 0)
        if number == 0 and not catalog:
            path.unlink()
    build_manifest(night, run_info={"stages": ["reduce", "astrometry", "photometry"]})
    return night


@pytest.mark.parametrize(
    ("change", "lost"),
    [
        ({"zero_point": False}, "zero point"),
        ({"solved": False}, "astrometric solution"),
        ({"catalog": False}, "catalogue, zero point"),
    ],
)
def test_a_version_that_lost_calibration_is_not_delivered(tmp_path, change, lost):
    settings = _settings(tmp_path)
    deliver_night(_stage(tmp_path, settings, "a"), settings, allow_unfrozen=True)
    archive = _archive(settings)
    before = {p: p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    night = _restage(tmp_path, settings, **change)
    staged = (night / "manifest.json").read_bytes()
    with pytest.raises(DeliveryRefused, match=f"a_proc.fits loses the {lost}") as caught:
        deliver_night(night, settings, allow_unfrozen=True)
    assert caught.value.manifest is None
    assert {p: p.read_bytes() for p in archive.rglob("*") if p.is_file()} == before
    assert (night / "a_proc.fits").is_file() and (night / "manifest.json").read_bytes() == staged

    manifest = _json(deliver_night(night, settings, allow_unfrozen=True, force_replace=True))
    assert manifest["frames"][0]["product"]["uuid"] == "new-a" and manifest["refused"] == []
    assert not (night / "a_proc.fits").exists()


def test_the_rest_of_the_night_is_delivered_beside_a_refused_frame(tmp_path, capsys):
    settings = _settings(tmp_path)
    deliver_night(_stage(tmp_path, settings, "a", "b"), settings, allow_unfrozen=True)
    archive = _archive(settings)
    old = (archive / "a_proc.fits.fz").read_bytes(), (archive / "a_cat.fits").read_bytes()
    night = _restage(tmp_path, settings, zero_point=False, stems=("a", "b"))
    args = [
        "deliver", str(night), "--allow-unfrozen",
        "--set", f"delivery.staging_root={tmp_path / 'staging'}",
        "--set", f"delivery.archive_root={tmp_path / 'archive'}",
    ]
    assert main(args) != 0
    out = capsys.readouterr()
    assert "a_proc.fits loses the zero point" in out.err and "manifest:" in out.out
    manifest = _json(archive / "manifest.json")
    assert [f["rawfile"] for f in manifest["frames"]] == ["b.fits.fz"]
    assert manifest["refused"][0]["current_product_uuid"] == f"prod-a-{tmp_path.name}"
    assert ((archive / "a_proc.fits.fz").read_bytes(), (archive / "a_cat.fits").read_bytes()) == old
    # What is left can still be delivered on request.
    assert (night / "a_proc.fits").is_file() and not (night / "b_proc.fits").exists()
    assert [f["rawfile"] for f in _json(night / "manifest.json")["frames"]] == ["a.fits.fz"]
    assert main(args) != 0
    assert main([*args, "--force-replace"]) == 0
    assert _json(archive / "manifest.json")["frames"][0]["product"]["uuid"] == "new-a"
    assert not list(night.rglob("*.fits*"))


@pytest.mark.usefixtures("frozen", "tags")
def test_old_files_stay_when_the_new_one_does_not_verify(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    old = _json(deliver_night(_stage(tmp_path, settings, "a"), settings))
    product = Path(old["frames"][0]["product"]["path"])
    content = product.read_bytes()
    night = _stage(tmp_path, settings, "a")

    def broken(*_args):
        raise DeliveryError("no match")

    monkeypatch.setattr(delivery, "verify_compressed", broken)
    with pytest.raises(DeliveryError, match="no match"):
        deliver_night(night, settings)
    assert product.read_bytes() == content
    assert (night / "a_proc.fits").is_file() and (night / "manifest.json").is_file()
    assert not list(_archive(settings).rglob("*.partial"))


@pytest.mark.usefixtures("frozen", "tags")
def test_interrupted_delivery_can_be_repeated(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    old = _json(deliver_night(_stage(tmp_path, settings, "a"), settings))
    old_uuid = old["frames"][0]["product"]["uuid"]
    night = _stage(tmp_path, settings, "a")
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        hdul[0].header["PRODUUID"] = "prod-new"
    _catalog(night / "a_proc.fits", "prod-new", "cat-new")
    build_manifest(night, run_info={"stages": ["photometry"]})

    def crash(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(delivery, "write_manifest", crash)
    with pytest.raises(OSError, match="disk full"):
        deliver_night(night, settings)
    monkeypatch.undo()
    monkeypatch.setattr(delivery, "code_problems", lambda _shas=(): [])
    monkeypatch.setattr(delivery, "tag_release", lambda sha: f"deliver/{sha}")
    manifest = _json(deliver_night(night, settings))
    assert manifest["frames"][0]["product"]["supersedes"] == old_uuid
    # The old files were already renamed over: their sha256 come from the earlier manifest.
    was = old["frames"][0]
    listed = [s for s in manifest["superseded"] if s["kind"] not in ("master", "stamp")]
    assert [(s["uuid"], s["sha256"]) for s in listed] == [
        (entry["uuid"], entry["sha256"]) for entry in (was["product"], was["catalog"])
    ]
    assert listed[0]["uuid"] == old_uuid
    assert [(s["uuid"], s["sha256"]) for s in _stamps_replaced(manifest)] == [
        (old_uuid, was["stamps"][name]["sha256"]) for name in ("thumb", "preview")
    ]


@pytest.mark.usefixtures("frozen", "tags")
def test_snapshot_with_other_content_is_refused(tmp_path):
    settings = _settings(tmp_path)
    path = settings.delivery.archive_root / "configs" / f"{settings.config_hash()}.toml"
    path.parent.mkdir(parents=True)
    path.write_text("# something else\n")
    with pytest.raises(DeliveryError, match="never overwritten"):
        deliver_night(_stage(tmp_path, settings, "a"), settings)
    assert path.read_text() == "# something else\n"
    assert not _archive(settings).exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"PIPECFG": "other"}, "PIPECFG"),
        ({"INSTPSHA": "0" * 64}, "another version"),
        ({"INSTPSHA": None}, "no INSTPSHA"),
    ],
)
@pytest.mark.usefixtures("frozen", "tags")
def test_products_that_cannot_be_reproduced_are_refused(tmp_path, change, message):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        for key, value in change.items():
            if value is None:
                del hdul[0].header[key]
            else:
                hdul[0].header[key] = value
    build_manifest(night, run_info={"stages": ["photometry"]})
    with pytest.raises(DeliveryError, match=message):
        deliver_night(night, settings)
    assert not _archive(settings).exists()


def test_unfrozen_code_is_refused_and_the_override_is_marked(tmp_path, monkeypatch, tags):
    monkeypatch.setattr(delivery, "code_problems", lambda _shas=(): ["uncommitted changes"])
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    with pytest.raises(DeliveryError, match="unfrozen code: uncommitted changes"):
        deliver_night(night, settings)
    assert not settings.delivery.archive_root.exists() and tags.calls == []
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    assert manifest["frozen"] is False and manifest["delivery"]["tag"] is None
    assert tags.calls == []
    _assert_untagged(manifest)


@pytest.mark.usefixtures("frozen")
def test_tagging_can_be_switched_off(tmp_path, tags):
    settings = _settings(tmp_path, **{"delivery.tag": False})
    manifest = _json(deliver_night(_stage(tmp_path, settings, "a"), settings))
    assert manifest["frozen"] is True and tags.calls == []
    _assert_untagged(manifest)


@pytest.mark.usefixtures("frozen")
def test_a_failed_tag_push_delivers_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery.robo43, "git_sha", lambda: "abc1234")
    monkeypatch.setattr(delivery, "_git", _Git(push=(1, "")))
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    with pytest.raises(DeliveryError, match="git push"):
        deliver_night(night, settings)
    assert not _archive(settings).exists()
    assert (night / "a_proc.fits").is_file()
    assert "PIPETAG" not in fits.getheader(night / "a_proc.fits")


@pytest.mark.usefixtures("frozen", "tags")
def test_nothing_is_delivered_before_a_science_stage(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a", catalog=False)
    (night / "photometry_status.csv").unlink()
    with pytest.raises(DeliveryError, match="neither photometry nor polarimetry"):
        deliver_night(night, settings)


@pytest.mark.usefixtures("frozen", "tags")
def test_staged_file_changed_after_the_manifest_is_refused(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    _sci(night / "a_proc.fits")
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        hdul[0].header["OBJECT"] = "changed"
    with pytest.raises(DeliveryError, match="changed since the manifest"):
        deliver_night(night, settings)


@pytest.mark.usefixtures("frozen", "tags")
def test_sequence_product_points_at_the_delivered_inputs(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")

    def write(uid: str, status: str) -> None:
        inputs = [
            {
                "position": i, "psi": 22.5 * i, "used": bool(i % 2), "raw_name": "a",
                "product_path": str(night / "a_proc.fits"), "product_uuid": f"u{i}",
            }
            for i in range(3)
        ]
        write_sequence_product(
            night / "polarimetry" / "obj_r_a_pol.fits",
            meta={
                "PRODUUID": uid, "PROCSTAT": status, "STATUS": status.upper(),
                "PIPECFG": settings.config_hash(), "PIPEGIT": "abc1234",
                "POLCFG": settings.polarimetry_config_hash(), "INSTPROF": "t80s",
            },
            sources=None,
            apertures=None,
            frames=inputs,
            overwrite=True,
        )

    (night / "polarimetry").mkdir()
    write("pol-1", "ok")
    build_manifest(night, run_info={"stages": ["photometry", "polarimetry"]})
    manifest = _json(deliver_night(night, settings))
    archive = _archive(settings)
    (sequence,) = manifest["sequences"]
    assert sequence["path"] == str(archive / "polarimetry" / "obj_r_a_pol.fits")
    assert sequence["sha256"] == sha256_file(sequence["path"])
    assert Path(sequence["polarimetry_config"]).is_file()
    assert verify_checksums(Path(sequence["path"])) == 5
    metrics = sequence["metrics"]
    tag = f"deliver/{delivery.robo43.git_sha()}"
    assert metrics["PIPETAG"] == manifest["delivery"]["tag"] == tag
    assert (metrics["PIPENAME"], metrics["PIPEMODE"]) == ("robo43", "polarimetry")
    assert metrics["INSTPSHA"] == resolve_profile(name="t80s").sha256
    with fits.open(sequence["path"]) as hdul:
        assert hdul[0].header["PIPETAG"] == metrics["PIPETAG"]
        assert hdul[0].header["INSTPSHA"] == resolve_profile(name="t80s").sha256
        table = hdul["POLFRAME"]
        assert list(table.data["product_path"]) == [str(archive / "a_proc.fits.fz")] * 3
        assert list(table.data["used"]) == [False, True, False]
        assert list(table.data["psi"]) == [0.0, 22.5, 45.0]
        assert table.columns["psi"].unit == "deg"

    # A failed attempt never replaces a good sequence product.
    night = _stage(tmp_path, settings, "a")
    (night / "polarimetry").mkdir(exist_ok=True)
    write("pol-2", "failed")
    build_manifest(night, run_info={"stages": ["polarimetry"]})
    second = _json(deliver_night(night, settings))
    (sequence,) = second["sequences"]
    assert sequence["uuid"] is None and sequence["current_uuid"] == "pol-1"
    assert sequence["name"] == "obj_r_a_pol.fits"
    assert set(sequence["metrics"].values()) == {None}
    assert fits.getheader(archive / "polarimetry" / "obj_r_a_pol.fits")["PRODUUID"] == "pol-1"


# --------------------------------------------------------------------------- released files


def _second_version(tmp_path, settings, uid: str = "new", **stage) -> Path:
    """A staged re-run of frame ``a`` under new uuids."""
    night = _stage(tmp_path, settings, "a", **stage)
    with fits.open(night / "a_proc.fits", mode="update") as hdul:
        hdul[0].header["PRODUUID"] = f"prod-{uid}"
    if stage.get("catalog", True):
        _catalog(night / "a_proc.fits", f"prod-{uid}", f"cat-{uid}")
    build_manifest(night, run_info={"stages": ["reduce", "photometry"], "source_schema": "dev"})
    return night


def _first_version(tmp_path, settings) -> dict:
    night = _stage(tmp_path, settings, "a")
    return _json(deliver_night(night, settings, allow_unfrozen=True))["frames"][0]


def _replaced(manifest: dict) -> dict[str, dict]:
    return {
        s["kind"]: s for s in manifest["superseded"] if s["kind"] not in ("master", "stamp")
    }


def _stamps_replaced(manifest: dict) -> list[dict]:
    return [s for s in manifest["superseded"] if s["kind"] == "stamp"]


@pytest.mark.parametrize(
    ("pinned", "moved"),
    [
        (("product", None), {"product"}),
        ((None, "catalog"), {"catalog"}),
        (("product", "catalog"), {"product", "catalog"}),
        (("catalog", None), {"catalog"}),  # any listed uuid means keep, whichever column
    ],
)
def test_released_versions_are_moved_and_the_others_deleted(tmp_path, pins, pinned, moved):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    uids = {kind: first[kind]["uuid"] for kind in ("product", "catalog")}
    stub.pin(pins, *(None if kind is None else uids[kind] for kind in pinned))
    night = _second_version(tmp_path, settings)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))

    assert "warnings" not in manifest
    entries = _replaced(manifest)
    archive = _archive(settings)
    for kind, entry in entries.items():
        was = first[kind]
        assert entry["path"] == was["path"] and entry["sha256"] == was["sha256"]
        kept = archive / "superseded" / was["uuid"] / Path(was["path"]).name
        if kind in moved:
            assert (entry["file_state"], entry["moved_to"]) == ("superseded", str(kept))
            assert sha256_file(kept) == was["sha256"]
        else:
            assert entry["file_state"] == "deleted" and "moved_to" not in entry
            assert not kept.parent.exists()
    # The successors have the old names.
    assert sha256_file(first["product"]["path"]) == manifest["frames"][0]["product"]["sha256"]


def test_a_released_catalogue_without_successor_is_moved(tmp_path, pins):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    old = first["catalog"]
    stub.pin(pins, cat_uuid=old["uuid"])
    night = _second_version(tmp_path, settings, catalog=False)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True, force_replace=True))
    entry = _replaced(manifest)["catalog"]
    assert (entry["superseded_by"], entry["file_state"]) == (None, "superseded")
    assert sha256_file(entry["moved_to"]) == old["sha256"]
    assert not Path(old["path"]).exists()


@pytest.mark.parametrize("problem", ["no url", "no view", "wrong schema", "broken"])
def test_nothing_is_deleted_when_the_releases_cannot_be_read(
    tmp_path, pins, monkeypatch, caplog, problem
):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    night = _second_version(tmp_path, settings)
    if problem == "no url":
        monkeypatch.undo()  # the real make_engine, with no database configured
        monkeypatch.delenv("ROBO43_DB_URL", raising=False)
    elif problem == "no view":
        stub.execute(pins, "DROP TABLE dev.processed_pinned")
    elif problem == "wrong schema":
        staged = _json(night / "manifest.json")
        staged["source_schema"] = "nowhere"
        (night / "manifest.json").write_text(json.dumps(staged))
    else:
        def broken(_settings):
            raise RuntimeError("connection refused")

        monkeypatch.setattr("robo43.db.session.make_engine", broken)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))

    (warning,) = manifest["warnings"]
    assert "processed_pinned could not be read" in warning and "nothing is deleted" in warning
    assert "processed_pinned could not be read" in caplog.text
    for kind, entry in _replaced(manifest).items():
        assert entry["file_state"] == "superseded"
        assert sha256_file(entry["moved_to"]) == first[kind]["sha256"]


def test_a_first_delivery_needs_no_database(tmp_path, monkeypatch):
    def none(_settings):
        raise AssertionError("asked for releases with nothing to replace")

    monkeypatch.setattr("robo43.db.session.make_engine", none)
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    assert "warnings" not in _json(deliver_night(night, settings, allow_unfrozen=True))


def test_a_released_version_survives_an_interrupted_delivery(tmp_path, pins, monkeypatch):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    stub.pin(pins, first["product"]["uuid"], first["catalog"]["uuid"])
    night = _second_version(tmp_path, settings)
    write = delivery.write_manifest

    def crash(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(delivery, "write_manifest", crash)
    with pytest.raises(OSError, match="disk full"):
        deliver_night(night, settings, allow_unfrozen=True)
    monkeypatch.setattr(delivery, "write_manifest", write)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    for kind, entry in _replaced(manifest).items():
        assert entry["file_state"] == "superseded"
        assert sha256_file(entry["moved_to"]) == first[kind]["sha256"]


def test_a_copy_that_does_not_verify_replaces_nothing(tmp_path, pins):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    stub.pin(pins, first["product"]["uuid"])
    night = _second_version(tmp_path, settings)
    kept = _archive(settings) / "superseded" / first["product"]["uuid"] / "a_proc.fits.fz"
    kept.parent.mkdir(parents=True)
    kept.write_text("something else")
    with pytest.raises(DeliveryError, match="nothing in the archive was replaced"):
        deliver_night(night, settings, allow_unfrozen=True)
    assert sha256_file(first["product"]["path"]) == first["product"]["sha256"]
    assert sha256_file(first["catalog"]["path"]) == first["catalog"]["sha256"]
    assert kept.read_text() == "something else"


def test_copy_is_used_where_hard_links_are_not_supported(tmp_path, pins, monkeypatch):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    stub.pin(pins, first["product"]["uuid"])

    def no_link(*_args):
        raise OSError("not supported")

    monkeypatch.setattr(delivery.os, "link", no_link)
    night = _second_version(tmp_path, settings)
    entry = _replaced(_json(deliver_night(night, settings, allow_unfrozen=True)))["product"]
    assert sha256_file(entry["moved_to"]) == first["product"]["sha256"]
    assert not list(_archive(settings).rglob("*.partial"))


def test_a_damaged_delivered_file_can_be_replaced(tmp_path):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    Path(first["product"]["path"]).write_bytes(b"damaged")
    Path(first["catalog"]["path"]).write_bytes(b"damaged")
    night = _second_version(tmp_path, settings)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    product = manifest["frames"][0]["product"]
    assert product["supersedes"] == first["product"]["uuid"]
    verify_checksums(Path(product["path"]))
    assert _replaced(manifest)["product"]["file_state"] == "deleted"


@pytest.mark.parametrize("released", [True, False])
def test_a_released_sequence_product_is_moved(tmp_path, pins, released):
    settings = _settings(tmp_path)

    def stage(uid: str) -> Path:
        night = _stage(tmp_path, settings, "a")
        (night / "polarimetry").mkdir(exist_ok=True)
        write_sequence_product(
            night / "polarimetry" / "obj_r_a_pol.fits",
            meta={
                "PRODUUID": uid, "PROCSTAT": "ok", "STATUS": "OK", "INSTPROF": "t80s",
                "PIPECFG": settings.config_hash(), "PIPEGIT": "abc1234",
                "POLCFG": settings.polarimetry_config_hash(),
            },
            sources=None,
            apertures=None,
            frames=[{
                "position": 0, "psi": 0.0, "used": True, "raw_name": "a",
                "product_path": str(night / "a_proc.fits"), "product_uuid": "u0",
            }],
            overwrite=True,
        )
        build_manifest(night, run_info={"stages": ["polarimetry"], "source_schema": "dev"})
        return night

    first = _json(deliver_night(stage("pol-1"), settings, allow_unfrozen=True))["sequences"][0]
    if released:
        stub.pin(pins, "pol-1")  # a sequence is listed as produuid, without a catalogue
    manifest = _json(deliver_night(stage("pol-2"), settings, allow_unfrozen=True))
    (entry,) = [s for s in manifest["superseded"] if s["kind"] == "sequence"]
    assert entry["path"] == first["path"] and entry["sha256"] == first["sha256"]
    kept = _archive(settings) / "superseded" / "pol-1" / "obj_r_a_pol.fits"
    if released:
        assert (entry["file_state"], entry["moved_to"]) == ("superseded", str(kept))
        assert sha256_file(kept) == first["sha256"]
    else:
        assert entry["file_state"] == "deleted" and not kept.exists()


def test_masters_queued_for_reprocessing_are_not_restored(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    bias = next(m for m in manifest["masters"] if m["cal_type"] == "bias")
    again = _settings(tmp_path, **{"delivery.rebuild_masters": bias["uuid"]})
    assert again.config_hash() == DEFAULT_PIPECFG
    names = {p.name for p in restore_masters(again, night / "calib")}
    assert "master_bias.fits" not in names and "master_flat_R_sky.fits" in names
    assert not (night / "calib" / "master_bias.fits").exists()


def test_reduce_works_in_staging_and_stamps_the_profile_sha(tmp_path):
    raw = tmp_path / "raw" / NIGHT / "a.fits"
    raw.parent.mkdir(parents=True)
    hdu = fits.PrimaryHDU(np.full((64, 64), 1000.0, dtype=np.float32))
    for key, value in (
        ("IMAGETYP", "SCIENCE"), ("EXPTIME", 10.0), ("FILTER", "R"), ("GAIN", 2.0),
        ("DATE-OBS", "2025-11-08T01:00:00"), ("RDNOISE", 5.0),
    ):
        hdu.header[key] = value
    hdu.writeto(raw)
    assert main(
        ["reduce", str(raw), "--instrument", "generic",
         "--set", f"delivery.staging_root={tmp_path / 'staging'}",
         "--set", f"delivery.archive_root={tmp_path / 'archive'}"]
    ) == 0
    night = tmp_path / "staging" / "generic" / NIGHT
    header = fits.getheader(night / "a_proc.fits")
    assert header["INSTPSHA"] == resolve_profile(name="generic").sha256
    assert (night / "proc_status.csv").is_file() and not (tmp_path / "archive").exists()


# --------------------------------------------------------------------------- stamps


def _assert_stamps(archive: Path, frame: dict, stem: str = "a") -> None:
    """Both stamps of ``frame`` are beside its product and as the manifest says."""
    record = frame["stamps"]
    assert set(record) == {"thumb", "preview", "stretch", "orientation"}
    for name in ("thumb", "preview"):
        entry = record[name]
        assert entry["path"] == str(archive / f"{stem}_proc_{name}.png")
        assert entry["sha256"] == sha256_file(entry["path"])
        with Image.open(entry["path"]) as image:
            assert image.size == (entry["width"], entry["height"]) == (96, 80)
            assert image.text["PRODUUID"] == frame["product"]["uuid"]


@pytest.mark.usefixtures("frozen", "tags")
def test_delivery_writes_stamps_beside_each_product(tmp_path):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a", "b")
    raw = str(tmp_path / "raw" / NIGHT / "c.fits.fz")
    rows = [dp.status_row(str(tmp_path / "raw" / NIGHT / f"{s}.fits.fz"), night / f"{s}_proc.fits")
            for s in "ab"]
    dp.write_status(night, [*rows, dp.status_row(raw, None, "reduction_error")])
    build_manifest(night, run_info={"stages": ["reduce", "photometry"]})
    assert [f["stamps"] for f in _json(night / "manifest.json")["frames"]] == [None] * 3

    manifest = _json(deliver_night(night, settings))
    archive = _archive(settings)
    assert "warnings" not in manifest
    *delivered, failed = manifest["frames"]
    assert failed["product"] is None and failed["stamps"] is None
    for stem, frame in zip("ab", delivered, strict=True):
        _assert_stamps(archive, frame, stem)
        assert frame["stamps"]["orientation"] == "north-up"
        with Image.open(frame["stamps"]["thumb"]["path"]) as image:
            assert image.text["PIPETAG"] == manifest["delivery"]["tag"]
    assert len(list(archive.glob("*.png"))) == 4 and not list(archive.rglob("*.partial"))
    # Masters and catalogues have none.
    assert not list((archive / "calib").glob("*.png"))


def test_stamps_can_be_switched_off(tmp_path):
    settings = _settings(tmp_path, **{"delivery.stamps": False})
    night = _stage(tmp_path, settings, "a")
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    assert manifest["frames"][0]["stamps"] is None and "warnings" not in manifest
    assert not list(_archive(settings).rglob("*.png"))


@pytest.mark.parametrize("failing", ["render", "second file"])
def test_a_stamp_failure_does_not_stop_the_delivery(tmp_path, monkeypatch, caplog, failing):
    settings = _settings(tmp_path)
    night = _stage(tmp_path, settings, "a")
    if failing == "render":
        def broken(_product):
            raise MemoryError("too large")

        monkeypatch.setattr(delivery, "write_stamps", broken)
    else:
        save = Image.Image.save

        def full(self, path, **kwargs):
            if "preview" in str(path):
                raise OSError("disk full")
            save(self, path, **kwargs)

        monkeypatch.setattr(Image.Image, "save", full)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    frame = manifest["frames"][0]
    assert frame["stamps"] is None and Path(frame["product"]["path"]).is_file()
    (warning,) = manifest["warnings"]
    assert warning.startswith("no stamps for a_proc.fits.fz: ")
    assert "no stamps for a_proc.fits.fz" in caplog.text
    archive = _archive(settings)
    assert not list(archive.rglob("*.png")) and not list(archive.rglob("*.partial"))
    assert not list(night.glob("*_proc.fits"))  # delivered, staging cleaned


@pytest.mark.parametrize("released", [True, False])
def test_stamps_of_a_replaced_product_go_with_it(tmp_path, pins, released):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    uid = first["product"]["uuid"]
    if released:
        stub.pin(pins, uid)
    night = _second_version(tmp_path, settings)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    archive = _archive(settings)
    _assert_stamps(archive, manifest["frames"][0])
    listed = _stamps_replaced(manifest)
    assert len(listed) == 2
    for name, entry in zip(("thumb", "preview"), listed, strict=True):
        was = first["stamps"][name]
        kept = archive / "superseded" / uid / Path(was["path"]).name
        expected = {
            "uuid": uid, "kind": "stamp", "path": was["path"], "sha256": was["sha256"],
            "superseded_by": "prod-new", "file_state": "deleted",
        }
        if released:
            expected.update(file_state="superseded", moved_to=str(kept))
            assert sha256_file(kept) == was["sha256"]
        else:
            assert not kept.exists()
        assert entry == expected


@pytest.mark.parametrize("how", ["switched off", "failure"])
def test_old_stamps_do_not_stay_beside_a_new_product(tmp_path, pins, monkeypatch, how):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    stub.pin(pins, first["product"]["uuid"])
    night = _second_version(tmp_path, settings)
    if how == "switched off":
        settings = _settings(tmp_path, **{"delivery.stamps": False})
    else:
        def broken(_product):
            raise ValueError("no")

        monkeypatch.setattr(delivery, "write_stamps", broken)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    assert manifest["frames"][0]["stamps"] is None
    assert not list(_archive(settings).glob("*.png"))
    for entry in _stamps_replaced(manifest):
        assert entry["file_state"] == "superseded"
        assert sha256_file(entry["moved_to"]) == entry["sha256"]
    assert len(_stamps_replaced(manifest)) == 2


def test_a_damaged_released_stamp_is_kept_with_its_product(tmp_path, pins):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    uid = first["product"]["uuid"]
    stub.pin(pins, uid)
    thumb = Path(first["stamps"]["thumb"]["path"])
    thumb.write_bytes(b"damaged")
    night = _second_version(tmp_path, settings)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    entry = _stamps_replaced(manifest)[0]
    kept = _archive(settings) / "superseded" / uid / thumb.name
    assert (entry["file_state"], entry["moved_to"]) == ("superseded", str(kept))
    assert kept.read_bytes() == b"damaged"
    assert "warnings" not in manifest


def test_released_stamps_survive_an_interrupted_delivery(tmp_path, pins, monkeypatch):
    settings = _settings(tmp_path)
    first = _first_version(tmp_path, settings)
    stub.pin(pins, first["product"]["uuid"])
    night = _second_version(tmp_path, settings)
    make = delivery._make_stamps

    def crash(*_args):
        raise KeyboardInterrupt

    # After the new product has its name, before its stamps replace the old ones.
    monkeypatch.setattr(delivery, "_make_stamps", crash)
    with pytest.raises(KeyboardInterrupt):
        deliver_night(night, settings, allow_unfrozen=True)
    monkeypatch.setattr(delivery, "_make_stamps", make)
    manifest = _json(deliver_night(night, settings, allow_unfrozen=True))
    _assert_stamps(_archive(settings), manifest["frames"][0])
    listed = _stamps_replaced(manifest)
    assert [s["sha256"] for s in listed] == [
        first["stamps"][name]["sha256"] for name in ("thumb", "preview")
    ]
    for entry in listed:
        assert sha256_file(entry["moved_to"]) == entry["sha256"]


# --------------------------------------------------------------------------- git and guards


class _Git:
    def __init__(self, **replies):
        self.calls: list[tuple[str, ...]] = []
        self.replies = replies

    def __call__(self, *args):
        self.calls.append(args)
        code, out = self.replies.get(args[0].replace("-", "_"), (0, ""))
        return subprocess.CompletedProcess(args, code, stdout=out, stderr="nope")


@pytest.mark.parametrize(
    ("replies", "shas", "problem"),
    [
        ({"branch": (0, "  origin/main\n")}, ("abc1234",), None),
        ({"branch": (0, "  origin/main\n"), "status": (0, " M src/x.py\n")}, (), "uncommitted"),
        ({"branch": (0, "")}, (), "on no branch of origin"),
        ({"branch": (0, "  fork/main\n")}, (), "on no branch of origin"),
        ({"branch": (0, "  origin/main\n")}, ("fff0000",), "re-run from raw"),
        ({"branch": (0, "  origin/main\n")}, (None,), "no PIPEGIT"),
    ],
)
def test_frozen_check(monkeypatch, replies, shas, problem):
    monkeypatch.setattr(delivery, "_git", _Git(**replies))
    monkeypatch.setattr(delivery.robo43, "git_sha", lambda: "abc1234")
    problems = code_problems(shas)
    assert (problems == []) if problem is None else (problem in "; ".join(problems))
    # The same command decides the ``.dirty`` of PIPEVER.
    assert delivery._git.calls[0] == delivery.robo43.CODE_STATUS_ARGS


def test_tag_release_creates_an_absent_tag_and_pushes_it(monkeypatch):
    git = _Git(rev_parse=(1, ""))
    monkeypatch.setattr(delivery, "_git", git)
    assert delivery.tag_release("abc1234") == "deliver/abc1234"
    assert [c[0] for c in git.calls] == ["rev-parse", "tag", "push"]
    assert git.calls[1][:3] == ("tag", "-a", "deliver/abc1234")
    git = _Git()
    monkeypatch.setattr(delivery, "_git", git)
    delivery.tag_release("abc1234")
    assert [c[0] for c in git.calls] == ["rev-parse", "push"]
    monkeypatch.setattr(delivery, "_git", _Git(push=(1, "")))
    with pytest.raises(DeliveryError, match="nope"):
        delivery.tag_release("abc1234")


def test_stage_guard(tmp_path):
    settings = _settings(tmp_path)
    staged = settings.delivery.staging_root / "t80s" / NIGHT / "a_proc.fits"
    delivered = _archive(settings) / "a_proc.fits.fz"
    guard_stage_paths(settings, reads=[staged, tmp_path / "x"], in_place=[staged])
    for kwargs in ({"reads": [delivered]}, {"in_place": [delivered]}, {"in_place": [tmp_path]}):
        with pytest.raises(ConfigError):
            guard_stage_paths(settings, **kwargs)
    off = load_settings(use_user_config=False, env={})
    guard_stage_paths(off, reads=[delivered], in_place=[tmp_path])


@pytest.mark.parametrize("command", [["astrometry", "--in-place"], ["photometry"], ["manifest"]])
def test_stage_commands_refuse_delivered_files(tmp_path, capsys, command):
    archive = tmp_path / "archive" / "t80s" / NIGHT
    archive.mkdir(parents=True)
    product = dp.write_product(archive / "a_proc.fits", config_hash="x")
    target = archive if command == ["manifest"] else product
    assert main(
        [*command, str(target), "--set", f"delivery.archive_root={tmp_path / 'archive'}"]
    ) == 2
    assert "delivery.archive_root" in capsys.readouterr().err


# --------------------------------------------------------------------------- db run


class _Stages:
    """Stands in for the stage subprocesses: ``reduce`` drops staged products."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, command, **_kwargs):
        if command[0] == "git":
            return subprocess.CompletedProcess(command, 1, stdout="")
        self.calls.append(command)
        if command[0] == "load-processed" or command[3] != "reduce":
            if command[0] != "load-processed" and command[3] == "photometry":
                night = Path(command[-1]).parent
                (night / "photometry_status.csv").write_text("path,status\n")
            return subprocess.CompletedProcess(command, 0)
        outdir = Path(command[command.index("--outdir") + 1])
        config = load_settings().config_hash()
        raw = [a for a in command if a.endswith(".fits.fz")]
        products = dp.write_night(outdir, raw, config_hash=config)
        sha = resolve_profile(name="t80s").sha256
        for path in products:
            with fits.open(path, mode="update") as hdul:
                hdul[0].header["INSTPSHA"] = sha
                hdul[0].header["PRODUUID"] = f"{path.stem}-{len(self.calls)}"
        return subprocess.CompletedProcess(command, 0)


@pytest.fixture
def lnadb(tmp_path, monkeypatch):
    pytest.importorskip("sqlalchemy")
    import robo43.cli.db as cli_db
    import robo43.db.run as db_run

    engine = stub.make_engine()
    stub.add_raw(engine, 1, str(tmp_path / "raw" / NIGHT / "a.fits.fz"))
    monkeypatch.setattr(cli_db, "make_engine", lambda _settings: engine)
    monkeypatch.setattr(engine, "dispose", lambda: None)
    stages = _Stages()
    monkeypatch.setattr(db_run.subprocess, "run", stages)
    return stages


def _db_run(tmp_path, *extra, archive: bool = True):
    args = ["db", "run", "--instrume", "SPLUSINST", "--schema", "dev"]
    args += ["--set", f"delivery.staging_root={tmp_path / 'staging'}"]
    if archive:
        args += ["--set", f"delivery.archive_root={tmp_path / 'archive'}"]
        args += ["--set", "delivery.tag=false"]
    return main([*args, *extra])


def test_db_run_delivers_after_photometry(tmp_path, lnadb, capsys):
    assert _db_run(tmp_path, "--allow-unfrozen", "--set", "db.loader_command=load-processed") == 0
    archive = tmp_path / "archive" / "t80s" / NIGHT
    assert lnadb.calls[-1] == ["load-processed", str(archive / "manifest.json")]
    assert str(tmp_path / "staging" / "t80s" / NIGHT) in lnadb.calls[0]
    frame = _json(archive / "manifest.json")["frames"][0]
    assert frame["product"]["path"] == str(archive / "a_proc.fits.fz")
    assert str(archive / "manifest.json") in capsys.readouterr().out

    # --unprocessed sees the delivered manifest.
    assert _db_run(tmp_path, "--unprocessed", "--dry-run") == 0
    assert "0 frame(s) selected" in capsys.readouterr().out
    # Replacing a delivered frame needs --clobber; a later stage alone cannot.
    assert _db_run(tmp_path, "--allow-unfrozen") == 2
    assert "already delivered" in capsys.readouterr().err
    assert _db_run(tmp_path, "--allow-unfrozen", "--stages", "photometry", "--clobber") == 2
    assert "include reduce" in capsys.readouterr().err
    assert _db_run(tmp_path, "--allow-unfrozen", "--clobber") == 0
    manifest = _json(archive / "manifest.json")
    assert manifest["frames"][0]["product"]["supersedes"] == "a_proc-1"


def test_db_run_reprocesses_a_queued_delivered_frame_once(tmp_path, lnadb, capsys):
    import robo43.cli.db as cli_db

    raw = tmp_path / "raw" / NIGHT / "a.fits.fz"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"raw")
    assert _db_run(tmp_path, "--allow-unfrozen") == 0
    archive = tmp_path / "archive" / "t80s" / NIGHT
    first = _json(archive / "manifest.json")["frames"][0]["product"]
    stub.add_request(cli_db.make_engine(None), "frame", rawpath=str(raw), uuid=first["uuid"])
    assert _db_run(tmp_path, "--allow-unfrozen", "--reprocess-queue") == 0
    product = _json(archive / "manifest.json")["frames"][0]["product"]
    assert product["supersedes"] == first["uuid"] != product["uuid"]
    n_calls = len(lnadb.calls)
    capsys.readouterr()
    # Still pending until lnapgdb loads the manifest, but not processed a second time.
    assert _db_run(tmp_path, "--allow-unfrozen", "--reprocess-queue") == 0
    assert "1 pending request(s), 0 taken" in capsys.readouterr().out
    assert len(lnadb.calls) == n_calls


def test_db_run_refuses_unfrozen_code_before_processing(tmp_path, lnadb, capsys, monkeypatch):
    import robo43.cli.db as cli_db

    monkeypatch.setattr(cli_db, "code_problems", lambda: ["uncommitted changes"])
    assert _db_run(tmp_path) == 2
    assert "unfrozen" in capsys.readouterr().err and lnadb.calls == []


def test_db_run_leaves_an_unfinished_night_in_staging(tmp_path, lnadb):
    assert _db_run(tmp_path, "--stages", "reduce", "--allow-unfrozen",
                   "--set", "db.loader_command=load-processed") == 0
    assert not (tmp_path / "archive").exists()
    assert (tmp_path / "staging" / "t80s" / NIGHT / "a_proc.fits").is_file()
    assert [c[0] for c in lnadb.calls if c[0] == "load-processed"] == []

    # robo43 deliver finishes it once photometry has run.
    night = tmp_path / "staging" / "t80s" / NIGHT
    (night / "photometry_status.csv").write_text("path,status\n")
    assert main(
        ["deliver", NIGHT, "--allow-unfrozen",
         "--set", f"delivery.staging_root={tmp_path / 'staging'}",
         "--set", f"delivery.archive_root={tmp_path / 'archive'}"]
    ) == 0
    assert (tmp_path / "archive" / "t80s" / NIGHT / "a_proc.fits.fz").is_file()


def test_db_run_outroot_rules(tmp_path, lnadb, capsys):
    assert _db_run(tmp_path, "--outroot", str(tmp_path / "out")) == 2
    assert "drop --outroot" in capsys.readouterr().err
    assert _db_run(tmp_path, "--rms-max", "0.5") == 2
    assert "rms_max_arcsec" in capsys.readouterr().err
    assert _db_run(tmp_path, archive=False) == 2
    assert "--outroot is required" in capsys.readouterr().err
    assert lnadb.calls == []

    # Without archive_root nothing is staged, compressed or moved.
    assert _db_run(tmp_path, "--outroot", str(tmp_path / "out"), archive=False) == 0
    night = tmp_path / "out" / NIGHT
    manifest = _json(night / "manifest.json")
    assert manifest["frames"][0]["product"]["path"] == str(night / "a_proc.fits")
    assert "frozen" not in manifest and (night / "a_proc.fits").is_file()
    assert not (tmp_path / "archive").exists() and not (tmp_path / "staging").exists()
