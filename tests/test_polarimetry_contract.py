"""The polarimetry product and its manifest entry (``docs/CONTRACT_lnapgdb.md`` 2.3, 3, 5b).

Invertibility from the file alone, flux units, input provenance, versioning and failed attempts,
on the synthetic frames of :mod:`tests.test_cli_polarimetry`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import robo43.db.run as db_run
import robo43.polarimetry.stage as stage
from robo43.cli.main import main
from robo43.config import load_settings
from robo43.db.query import RawFrame
from robo43.polarimetry import SequenceFail, SourceFlag, read_sequence_product
from robo43.products.failflag import FailFlag
from robo43.products.manifest import build_manifest
from robo43.provenance import sha256_file
from tests.fixtures import lnadb_stub
from tests.test_cli_polarimetry import FIELD, _status, _write_frame


@pytest.fixture(autouse=True)
def _reset_logging():
    with lnadb_stub.restored_logging():
        yield


def _sequence(night, positions=range(8), *, obj="HD 1", first=0, stars=FIELD, **kwargs):
    night.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, position in enumerate(positions):
        number = first + index
        path = night / f"20260628_CAM1_{number:06d}_proc.fits"
        when = datetime(2026, 6, 28, 22, tzinfo=UTC) + timedelta(seconds=20 * number)
        _write_frame(path, number, position, stars, obj=obj, when=when, **kwargs)
        paths.append(path)
    return paths


def _run(night, *sets, clobber=False):
    arguments = ["polarimetry", "--np", "1", "--outdir", str(night)]
    for item in sets:
        arguments += ["--set", f"polarimetry.{item}"]
    if clobber:
        arguments.append("--clobber")
    assert main([*arguments, str(night)]) == 0
    return _status(night)


# --------------------------------------------------------------------------- invertibility


def _design(retarder, psi_deg):
    r = np.radians(psi_deg)
    if retarder == "quarter":
        c, s = np.cos(2 * r), np.sin(2 * r)
        return np.column_stack([c**2, s * c, -s])
    return np.column_stack([np.cos(4 * r), np.sin(4 * r)])


def _check_row(product, row):
    """Recompute one POLAPER row from POLPOS and the header (contract section 5b)."""
    meta = product.meta
    table = product.positions
    pos = table[(table["id"] == row["id"]) & (table["aper_px"] == row["aper_px"])]
    fe, se, fo, so = (np.array(pos[c], float) for c in ("flux_e", "err_e", "flux_o", "err_o"))
    good = np.isfinite(fe + se + fo + so) & (fe > 0) & (fo > 0)
    k = row["k"]
    z = (fe - k * fo) / (fe + k * fo)
    np.testing.assert_allclose(pos["z"][good], z[good], rtol=0, atol=1e-12)
    assert np.isnan(pos["z"][~good]).all()

    fe, se, fo, so, z = (a[good] for a in (fe, se, fo, so, z))
    design = _design(meta["RETARDER"], np.array(pos["psi"])[good])
    pinv = np.linalg.pinv(design)
    params = pinv @ z
    n_par = design.shape[1]

    # k itself follows from the positions flagged in_k
    members = np.array(pos["in_k"])[good]
    raw = np.log(fe[members].sum() / fo[members].sum())
    log_k = raw
    for _ in range(100):
        trial = np.exp(log_k)
        model = design @ (pinv @ ((fe - trial * fo) / (fe + trial * fo)))
        weight = (fe / trial + fo)[members]
        mean = weight @ model[members] / weight.sum()
        log_k = raw - np.log((1 + mean) / (1 - mean))
    assert np.exp(log_k) == pytest.approx(k, rel=2e-6)

    residual = z - design @ params
    var_z = (2 * k / (fe + k * fo) ** 2) ** 2 * ((fo * se) ** 2 + (fe * so) ** 2)
    cov_photon = (pinv * var_z) @ pinv.T
    dof = good.sum() - n_par - bool(row["flags"] & SourceFlag.INCOMPLETE_CYCLE)
    cov = residual @ residual / dof * (pinv @ pinv.T) if dof > 0 else cov_photon
    sigma = np.sqrt(np.diag(cov))

    q, u = params[0] - meta["QINST"], params[1] - meta["UINST"]
    p = np.hypot(q, u)
    total_q = np.hypot(sigma[0], meta.get("QINSTERR", 0.0))
    total_u = np.hypot(sigma[1], meta.get("UINSTERR", 0.0))
    p_err = np.hypot(q * total_q, u * total_u) / p
    theta = (meta["THETA0"] + meta["POLSIGN"] * np.degrees(np.arctan2(u, q)) / 2) % 180
    expected = {
        "q": q,
        "u": u,
        "sigma_q": sigma[0],
        "sigma_u": sigma[1],
        "p": p,
        "p_err": p_err,
        "p_debiased": np.sqrt(p**2 - p_err**2) if p > p_err else 0.0,
        "theta": theta,
        "theta_err": 28.65 * p_err / p if p > p_err else 51.96,
        "sigma_photon": np.sqrt((cov_photon[0, 0] + cov_photon[1, 1]) / 2),
        "n_pos": good.sum(),
        "flux_e": fe.mean(),
        "flux_o": fo.mean(),
    }
    if meta["RETARDER"] == "quarter":
        expected["v"], expected["sigma_v"] = params[2], sigma[2]
    for name, value in expected.items():
        assert row[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name
    return np.hypot(params[0] * sigma[0], params[1] * sigma[1]) / np.hypot(*params[:2])


INSTRUMENTAL = ("q_inst=0.012", "u_inst=-0.007", "theta0_deg=37.5", "theta_sign=-1")


@pytest.mark.parametrize(
    ("positions", "retarder", "extra", "n_in_k"),
    [
        (range(8), "half", (), 8),
        (range(6), "half", ("q_inst_err=0.002", "u_inst_err=0.003"), 4),
        ((0, 1, 2, 4), "half", (), 4),  # no complete cycle
        (range(8), "quarter", ("q_inst_err=0.001",), 8),
    ],
)
def test_stokes_values_are_recomputed_from_the_file(tmp_path, positions, retarder, extra, n_in_k):
    night = tmp_path / "20260628"
    _sequence(night, positions)
    rows = _run(night, *INSTRUMENTAL, f"retarder_cam1={retarder}", *extra)
    product = read_sequence_product(rows["HD 1"]["product"])
    n_pairs, n_frames = len(product.sources), len(positions)
    assert len(product.positions) == len(product.apertures) * n_frames == n_pairs * 10 * n_frames
    assert product.positions["frame"].max() == n_frames - 1
    assert list(product.positions["position"][:n_frames]) == list(positions)
    assert np.isfinite(product.positions["sky_e"]).all()

    raw_vector = []
    for row in product.apertures:
        pos = product.positions
        one = pos[(pos["id"] == row["id"]) & (pos["aper_px"] == row["aper_px"])]
        assert one["in_k"].sum() == n_in_k
        raw_vector.append(_check_row(product, row))
    # p_err follows the corrected vector; along the measured one it would differ wherever
    # sigma_q != sigma_u (they are equal by symmetry for two complete half-wave cycles)
    if tuple(positions) != tuple(range(8)):
        assert not np.allclose(product.apertures["p_err"], raw_vector, rtol=1e-3)
    # every POLSRC row is one of the POLAPER rows
    for source in product.sources:
        same = product.apertures[
            (product.apertures["id"] == source["id"])
            & (product.apertures["aper_px"] == source["aper_px"])
        ]
        assert len(same) == 1 and same["p_err"][0] == source["p_err"]


def test_calibration_cards_and_config_hash(tmp_path):
    night = tmp_path / "20260628"
    _sequence(night)
    meta = read_sequence_product(_run(night)["HD 1"]["product"]).meta
    assert (meta["QINST"], meta["UINST"], meta["THETA0"], meta["POLSIGN"]) == (0.0, 0.0, 0.0, 1)
    assert meta["QUREF"] == meta["TH0REF"] == "default"
    assert not {"QINSTERR", "UINSTERR", "TH0ERR"} & set(meta)

    rows = _run(
        night, "theta0_deg=3", "theta0_err_deg=0.4", "qu_ref=HD 176425 2026-07-17", clobber=True
    )
    meta = read_sequence_product(rows["HD 1"]["product"]).meta
    assert (meta["TH0ERR"], meta["TH0REF"], meta["QUREF"]) == (
        0.4, "config", "HD 176425 2026-07-17",
    )

    # the new keys leave POLCFG of a default configuration as it was
    settings = load_settings(use_user_config=False, env={})
    section = dict(settings.to_dict()["polarimetry"])
    for key in ("q_inst_err", "u_inst_err", "theta0_err_deg", "qu_ref", "theta0_ref"):
        del section[key]
    blob = json.dumps(
        {"PIPECFG": settings.config_hash(), "polarimetry": section}, sort_keys=True, default=str
    )
    assert settings.polarimetry_config_hash() == hashlib.sha256(blob.encode()).hexdigest()[:16]
    changed = load_settings(use_user_config=False, env={}, cli={"polarimetry.q_inst_err": "0.1"})
    assert changed.polarimetry_config_hash() != settings.polarimetry_config_hash()


# --------------------------------------------------------------------------- units, provenance


def test_adu_inputs_are_labelled_adu(tmp_path):
    night = tmp_path / "20260628"
    for path in _sequence(night):
        fits.setval(path, "BUNIT", value="adu", extname="SCI")
    product = read_sequence_product(_run(night)["HD 1"]["product"])
    assert product.meta["FLUXUNIT"] == "adu" and product.meta["STATUS"] == "OK"
    for table in (product.sources, product.apertures, product.positions):
        assert table["flux_e"].unit.to_string() == "adu"
    assert product.positions["sky_o"].unit.to_string() == "adu / pix"


def test_mixed_units_fail_the_sequence(tmp_path):
    night = tmp_path / "20260628"
    fits.setval(_sequence(night)[3], "BUNIT", value="adu", extname="SCI")
    row = _run(night)["HD 1"]
    assert row["status"] == "failed" and "mixed flux units" in row["reason"]
    assert int(row["failflag"]) == SequenceFail.PHOTOMETRY_FAILED == FailFlag.PHOTOMETRY_FAILED
    product = read_sequence_product(row["product"])
    assert "FLUXUNIT" not in product.meta and len(product.sources) == 0
    assert len(product.frames) == 8


def test_input_provenance_and_identity_cards(tmp_path):
    night = tmp_path / "20260628"
    for i, path in enumerate(_sequence(night)):
        for key, value in (
            ("RAWFILE", f"26jun28/hd1_{i}.fits"), ("PRODUUID", f"proc-{i}"), ("INSTPVER", "1"),
        ):
            fits.setval(path, key, value=value, extname="SCI")
    row = _run(night)["HD 1"]
    product = read_sequence_product(row["product"])
    frames = product.frames
    assert list(frames["rawfile"]) == [f"26jun28/hd1_{i}.fits" for i in range(8)]
    assert list(frames["product_uuid"]) == [f"proc-{i}" for i in range(8)]
    assert list(frames["exptime"]) == [2.0] * 8 and frames["exptime"].unit.to_string() == "s"
    meta = product.meta
    assert meta["PRODUUID"] == row["uuid"] and len(row["uuid"]) == 36
    assert (meta["PROCSTAT"], meta["FAILFLAG"], meta["FLUXUNIT"]) == ("ok", 0, "electron")
    assert (meta["INSTPROF"], meta["INSTPVER"], meta["TELESCOP"]) == ("cam1", "1", "BC060")
    assert meta["PIPEDATE"] and meta["PIPECFG"] and meta["POLCFG"] and "PRODSUPR" not in meta
    assert (meta["PIPENAME"], meta["PIPEMODE"]) == ("robo43", "polarimetry")
    assert "CHECKSUM" in fits.getheader(row["product"])


# --------------------------------------------------------------------------- manifest, versions


def test_manifest_lists_sequences_failures_and_versions(tmp_path, monkeypatch):
    night = tmp_path / "20260628"
    for path in _sequence(night):
        fits.setval(path, "PRODUUID", value=f"id-{path.name}", extname="SCI")
    _sequence(night, obj="lonely", first=100, stars=FIELD[:1], paired=False)
    rows = _run(night)

    entries = {e["object"]: e for e in _manifest(night)["sequences"]}
    good, bad = entries["HD 1"], entries["lonely"]
    path = Path(rows["HD 1"]["product"])
    first = rows["HD 1"]["uuid"]
    assert good["uuid"] == good["current_uuid"] == first and good["name"] == path.name
    assert good["path"] == str(path) and good["sha256"] == sha256_file(path)
    assert (good["instrume"], good["filter"], good["channel"], good["retarder"]) == (
        "cam1", "F2", None, "half",
    )
    assert good["positions"] == list(range(8)) and good["n_frames"] == 8
    assert good["frames"][2] == {
        "rawfile": "20260628_CAM1_000002.fits",
        "product_uuid": "id-20260628_CAM1_000002_proc.fits",
        "position": 2,
        "psi_deg": 45.0,
    }
    assert good["n_pairs"] == 5 and good["beam_dx"] == pytest.approx(41.3, abs=0.3)
    assert good["beam_scatter"] >= 0 and good["theta0_deg"] == 0.0
    assert (good["status"], good["failflag"], good["fail_bits"]) == ("ok", 0, [])
    expected = FailFlag.NO_OFFSET | FailFlag.TOO_FEW_PAIRS
    assert (bad["status"], bad["failflag"], bad["fail_bits"]) == (
        "failed", expected, ["NO_OFFSET", "TOO_FEW_PAIRS"],
    )
    assert bad["uuid"] and bad["n_pairs"] == 0 and len(bad["frames"]) == 8

    # a reprocessing keeps the previous version
    second = _run(night, clobber=True)["HD 1"]["uuid"]
    assert second != first and fits.getheader(path)["PRODSUPR"] == first
    assert (night / "superseded" / first / path.name).is_file()
    old = {e["uuid"]: e for e in _manifest(night)["superseded"]}
    assert (old[first]["kind"], old[first]["superseded_by"]) == ("sequence", second)

    # a failed reprocessing leaves the good product and is reported
    sha = sha256_file(path)

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(stage, "measure_beams", broken)
    row = _run(night, clobber=True)["HD 1"]
    assert (row["status"], row["uuid"]) == ("failed", "")
    assert "existing good product kept" in row["reason"]
    assert sha256_file(path) == sha and not (night / "superseded" / second).exists()
    entry = {e["object"]: e for e in _manifest(night)["sequences"]}["HD 1"]
    assert (entry["uuid"], entry["path"], entry["current_uuid"]) == (None, None, second)
    assert entry["name"] == path.name
    assert (entry["status"], entry["fail_bits"]) == ("failed", ["PHOTOMETRY_FAILED"])
    assert (entry["instrume"], entry["retarder"], entry["n_frames"]) == ("cam1", "half", 8)


def test_outroot_run_reports_failed_attempts_in_the_night_manifest(tmp_path, monkeypatch):
    inputs, outroot = tmp_path / "in", tmp_path / "out"
    _sequence(inputs)
    later = datetime(2026, 6, 29, 22, tzinfo=UTC)
    for position in range(8):
        path = inputs / f"20260629_CAM1_{position:06d}_proc.fits"
        when = later + timedelta(seconds=20 * position)
        _write_frame(path, position, position, FIELD, obj="HD 2", when=when)
    arguments = ["polarimetry", "--np", "1", "--outdir", str(outroot), str(inputs)]
    assert main(arguments) == 0

    # one status table per night, next to that night's products
    first, second = outroot / "20260628", outroot / "20260629"
    assert list(_status(first)) == ["HD 1"] and list(_status(second)) == ["HD 2"]
    assert not (outroot / "polarimetry_status.csv").exists()
    uid = _status(first)["HD 1"]["uuid"]

    def broken(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(stage, "measure_beams", broken)
    assert main([*arguments, "--clobber"]) == 0
    (entry,) = _manifest(first)["sequences"]
    assert (entry["uuid"], entry["current_uuid"], entry["status"]) == (None, uid, "failed")


def test_unwritable_sequence_is_still_listed(tmp_path, monkeypatch):
    night = tmp_path / "20260628"
    _sequence(night)

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(stage, "write_sequence_product", broken)
    row = _run(night)["HD 1"]
    assert int(row["failflag"]) == FailFlag.WRITE_FAILED and row["uuid"] == ""
    (entry,) = _manifest(night)["sequences"]
    assert (entry["uuid"], entry["current_uuid"], entry["status"]) == (None, None, "failed")
    assert entry["fail_bits"] == ["WRITE_FAILED"] and entry["object"] == "HD 1"
    assert entry["name"] == Path(row["product"]).name == "hd1_F2_20260628_CAM1_000000_pol.fits"


def _manifest(night):
    return json.loads(build_manifest(night).read_text())


def test_db_run_polarimetry_stage_sets_aside_its_status_table(tmp_path, monkeypatch):
    night = tmp_path / "20260628"
    night.mkdir()
    (night / "a_proc.fits").touch()
    (night / "polarimetry_status.csv").write_text("product\n")
    commands = []
    monkeypatch.setattr(db_run, "_run_stage", lambda command, _log: commands.append(command) or 0)
    frame = RawFrame(
        id=1, raw_path="/raw/a.fits", object="HD 1", filter="F2", exptime=2.0,
        instrume="Cam1", telescop="BC060",
    )
    errors = db_run._process_night(
        night, [frame], stages=("polarimetry",), common=[], rms_max=None
    )
    assert not errors and commands[0][3] == "polarimetry"
    assert (night / "polarimetry_status.csv.prev").is_file()
