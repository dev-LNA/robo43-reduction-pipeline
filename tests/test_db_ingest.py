"""Ingest of synthetic masters and products into the SQLite stand-in for lnadb."""

from __future__ import annotations

import pytest

pytest.importorskip("sqlalchemy")

from astropy.io import fits
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from robo43.db.ingest import ingest_outdir
from robo43.db.run import finish_run, start_run
from tests.fixtures import db_products as dp
from tests.fixtures import lnadb_stub as stub

SCIENCE = ("sci1.fits.fz", "sci2.fits.fz")
BIAS = ("zero1.fits.fz", "zero2.fits.fz")
FLAT = ("flat1.fits.fz", "flat2.fits.fz")
BAD_FLAT = "flat3.fits.fz"


class Night:
    def __init__(self, tmp_path):
        self.engine = stub.make_engine()
        self.settings = stub.db_settings()
        raw = tmp_path / "raw" / "20251107"
        self.science = [str(raw / n) for n in SCIENCE]
        self.bias = [str(raw / n) for n in BIAS]
        self.flat = [str(raw / n) for n in FLAT]
        self.bad = str(raw / BAD_FLAT)
        for i, path in enumerate(self.science, start=1):
            stub.add_raw(self.engine, i, path)
        for i, path in enumerate(self.bias, start=11):
            stub.add_raw(self.engine, i, path, obstype="ZERO")
        # FILENAME without the compression suffix, and one frame stored under another name.
        stub.add_raw(self.engine, 21, self.flat[0], obstype="FLAT", filename="flat1.fits")
        stub.add_raw(self.engine, 22, self.flat[1], obstype="FLAT", filename="renamed")
        self.out = tmp_path / "out" / "20251107"

    def write(self, config_hash="h1"):
        return dp.write_night(
            self.out, self.science, config_hash=config_hash, bias_inputs=self.bias,
            flat_inputs=self.flat, rejected=[self.bad],
        )

    def ingest(self, **kwargs):
        return ingest_outdir(self.engine, self.settings, self.out, **kwargs)

    def delete(self, statement):
        with self.engine.begin() as conn:
            conn.execute(text(statement))


@pytest.fixture
def night(tmp_path):
    return Night(tmp_path)


def _frame(night, raw_id, config_hash="h1"):
    return next(
        r for r in stub.rows(night.engine, "processed_table")
        if r["raw_id"] == raw_id and r["config_hash"] == config_hash
    )


def test_masters_and_inputs(night):
    night.write()
    assert night.ingest().n_masters == 3
    masters = {m["cal_type"]: m for m in stub.rows(night.engine, "calib_master")}
    assert set(masters) == {"bias", "flat", "mask"}
    flat, bias = masters["flat"], masters["bias"]
    assert (flat["filter"], flat["flat_kind"], flat["instrume"]) == ("R", "twilight", "SPLUSINST")
    assert (flat["n_combine"], flat["n_rejected"], flat["n_cold"]) == (2, 1, 7)
    assert flat["frac_cold"] == pytest.approx(0.001)
    assert flat["night"].strftime("%Y%m%d") == "20251107"
    assert flat["product_path"] == str(night.out / "calib" / "master_flat_R_sky.fits")
    assert len(flat["checksum_sha256"]) == 64
    assert bias["gain_e_adu"] is None  # header 'NONE'
    assert bias["source_nights"] == "20251106,20251107"
    assert bias["calib_fallback"] is True
    assert masters["mask"]["frac_cold"] == 0.0

    inputs = {r["filename"]: r for r in stub.rows(night.engine, "calib_master_input")}
    assert {n: r["raw_id"] for n, r in inputs.items()} == {
        "zero1.fits.fz": 11, "zero2.fits.fz": 12,
        "flat1.fits.fz": 21,  # FILENAME without .fz
        "flat2.fits.fz": 22,  # found by raw_path
        "flat3.fits.fz": None,  # not in the database: kept by name
    }
    assert [n for n, r in inputs.items() if not r["accepted"]] == ["flat3.fits.fz"]


def test_frame_rows_hold_what_the_pipeline_made(night):
    products = night.write()
    summary = night.ingest()
    assert (summary.n_ok, summary.n_failed, summary.n_skipped) == (2, 0, 0)
    row = _frame(night, 1)
    masters = {m["cal_type"]: m["id"] for m in stub.rows(night.engine, "calib_master")}
    assert row["instmode"] == "PHOTOMETRY"
    assert row["filename"] == "sci1_proc.fits"
    assert row["product_path"] == str(products[0])
    assert (row["bias_id"], row["flat_id"], row["mask_id"], row["dark_id"]) == (
        masters["bias"], masters["flat"], masters["mask"], None,
    )
    assert (row["pipeline_version"], row["git_sha"]) == ("9.9", "abc1234")
    assert (row["gain_e_adu"], row["med_final"]) == (pytest.approx(0.93), 479.0)
    assert (row["cr_npix"], row["cr_method"], row["bunit"]) == (12, "astroscrappy", "electron")
    assert row["kw_sources"] == ["gain_setting=header:PG5_2", "binning=profile"]
    assert row["is_current"] is True
    assert row["date_proc"].year == 2025

    phot = stub.rows(night.engine, "processed_photometry")[0]
    cat = fits.getheader(products[0], "CATALOG")
    assert (phot["zp"], phot["fwhm_arcsec"]) == (cat["ZP"], cat["FWHMARC"])
    assert (phot["n_sources"], phot["aper_radii"]) == (cat["NSOURCES"], cat["APERRAD"])
    assert phot["cat_soft"] == "source-extractor 2.28"
    assert phot["astrom_solver"] == "astrometry 4.3"
    assert phot["wcs_solved"] is True
    assert phot["ra_center_deg"] == pytest.approx(150.0, abs=1e-6)
    assert phot["dec_center_deg"] == pytest.approx(-10.0, abs=1e-6)
    assert phot["wcs"]["CTYPE1"] == "RA---TAN"
    assert phot["is_photometric"] is True


def test_unsolved_frame_has_no_footprint(night):
    night.write()
    path = night.out / "sci1_proc.fits"
    dp.write_product(path, config_hash="h1", catalog=False, ASTRSOLV=False)
    night.ingest()
    phot = {r["id"]: r for r in stub.rows(night.engine, "processed_photometry")}
    row = phot[_frame(night, 1)["id"]]
    assert row["wcs_solved"] is False
    assert (row["ra_center_deg"], row["wcs"], row["zp"]) == (None, None, None)
    with night.engine.connect() as conn:  # SQL NULL, not the JSON document 'null'
        query = text("SELECT count(*) FROM dev.processed_photometry WHERE wcs IS NULL")
        assert conn.execute(query).scalar() == 1


def test_reingest_changes_no_row_count_and_keeps_the_run(night):
    night.write()
    first = start_run(night.engine, night.settings, instrument="t80s", stages=["reduce"],
                      selection={}, n_selected=2, outdir=night.out)
    summary = night.ingest(run_id=first)
    finish_run(night.engine, night.settings, first, status="done", n_selected=2,
               summary=summary, wall_s=1.0)
    before = stub.counts(night.engine)
    night.ingest()
    assert stub.counts(night.engine) == before
    assert {r["run_id"] for r in stub.rows(night.engine, "processed_table")} == {first}
    assert {r["run_id"] for r in stub.rows(night.engine, "calib_master")} == {first}


def test_new_config_adds_a_version(night):
    night.write("h1")
    night.ingest()
    night.write("h2")  # same output paths, new configuration
    night.ingest()
    old, new = _frame(night, 1, "h1"), _frame(night, 1, "h2")
    assert (old["is_current"], new["is_current"]) == (False, True)
    assert old["product_path"] is None  # its file was overwritten
    assert new["product_path"].endswith("sci1_proc.fits")
    assert stub.counts(night.engine)["processed_table"] == 4
    assert stub.counts(night.engine)["processed_photometry"] == 4


def test_failed_frame_gets_a_row_without_a_product(night):
    night.write()
    dp.write_status(night.out, [
        dp.status_row(night.science[0], night.out / "sci1_proc.fits"),
        dp.status_row(night.science[1], None, "FAILED"),
        dp.status_row("/not/in/the/database.fits", None, "reduction_error"),
    ])
    summary = night.ingest()
    assert (summary.n_ok, summary.n_failed, summary.n_skipped) == (1, 1, 1)
    failed = _frame(night, 2)  # takes the configuration of its neighbour
    assert (failed["proc_status"], failed["proc_code"], failed["error"]) == ("FAILED", 4, "boom")
    assert (failed["product_path"], failed["flat_id"]) == (None, None)
    assert stub.counts(night.engine)["processed_photometry"] == 1


def test_other_mode_goes_to_its_table(night):
    night.write()
    night.delete('UPDATE dev.splusinst SET "INSTMODE" = \'POLARIMETRY\' WHERE id = 1')
    night.ingest()
    counts = stub.counts(night.engine)
    assert (counts["processed_polarimetry"], counts["processed_photometry"]) == (1, 1)


def test_delete_rules(night):
    night.write()
    night.ingest()
    with pytest.raises(IntegrityError):
        night.delete("DELETE FROM dev.calib_master WHERE cal_type = 'flat'")

    night.delete("DELETE FROM dev.primary_table WHERE id = 1")
    assert [r["raw_id"] for r in stub.rows(night.engine, "processed_table")] == [2]
    assert stub.counts(night.engine)["processed_photometry"] == 1

    night.delete("DELETE FROM dev.primary_table WHERE id = 11")
    inputs = {r["filename"]: r["raw_id"] for r in stub.rows(night.engine, "calib_master_input")}
    assert inputs["zero1.fits.fz"] is None
    assert inputs["zero2.fits.fz"] == 12

    night.delete("DELETE FROM dev.processed_table")
    assert stub.counts(night.engine)["processed_photometry"] == 0
    night.delete("DELETE FROM dev.calib_master")
    assert stub.counts(night.engine)["calib_master_input"] == 0


def test_deleting_a_run_only_nulls_run_id(night):
    night.write()
    run_id = start_run(night.engine, night.settings, instrument="t80s", stages=["ingest"],
                       selection={}, n_selected=2, outdir=night.out)
    night.ingest(run_id=run_id)
    night.delete("DELETE FROM dev.processing_run")
    assert stub.counts(night.engine)["processed_table"] == 2
    assert {r["run_id"] for r in stub.rows(night.engine, "processed_table")} == {None}
    assert {r["run_id"] for r in stub.rows(night.engine, "calib_master")} == {None}
