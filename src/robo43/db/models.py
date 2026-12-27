"""Tables of the processed-data model (``docs/PLAN_db_driven_processing.md`` section 2).

SQLAlchemy Core tables, built by :func:`build_metadata` so both schema names are parameters.
The raw side belongs to lnadb: ``primary_table`` appears here only as a minimal ``(id)`` stub
so the foreign keys can point at it, and :func:`create_tables` never creates it.  Nothing is
ever dropped or altered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import (
    JSON,
    REAL,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    UniqueConstraint,
    func,
    text,
    true,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from robo43.config import Settings

__all__ = [
    "CAL_TYPES",
    "INSTMODES",
    "MODE_TABLES",
    "PROC_STATUSES",
    "RAW_PARENT",
    "RUN_STATUSES",
    "TABLE_NAMES",
    "build_metadata",
    "create_tables",
    "ddl_statements",
    "reduced_tables",
]

#: The lnadb joined-inheritance parent of every raw frame.
RAW_PARENT = "primary_table"

#: Every table robo43 owns, parents first.
TABLE_NAMES: tuple[str, ...] = (
    "processing_run",
    "calib_master",
    "calib_master_input",
    "processed_table",
    "processed_photometry",
    "processed_polarimetry",
    "processed_spectroscopy",
)

#: observing mode (raw ``INSTMODE``) -> mode table.
MODE_TABLES: dict[str, str] = {
    "PHOTOMETRY": "processed_photometry",
    "POLARIMETRY": "processed_polarimetry",
    "SPECTROSCOPY": "processed_spectroscopy",
}
INSTMODES: tuple[str, ...] = tuple(MODE_TABLES)

#: ``proc_status.csv`` values; ``FAILED`` is what ``robo43 reduce`` writes when the worker
#: raised or the product could not be written.
PROC_STATUSES: tuple[str, ...] = ("reduced", "reduced_degraded", "reduction_error", "FAILED")
CAL_TYPES: tuple[str, ...] = ("bias", "dark", "flat", "mask")
RUN_STATUSES: tuple[str, ...] = ("running", "done", "failed")

_NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s",
    "pk": "pk_%(table_name)s",
}


def _big() -> BigInteger:
    # SQLite auto-increments only an INTEGER PRIMARY KEY.
    return BigInteger().with_variant(Integer(), "sqlite")


def _json() -> JSON:
    # none_as_null: a missing value is SQL NULL, not the JSON document 'null'.
    jsonb = postgresql.JSONB(none_as_null=True)
    return JSON(none_as_null=True).with_variant(jsonb, "postgresql")


def _identity() -> Column:
    return Column("id", _big(), Identity(), primary_key=True)


def _in_list(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    return f"{column} IN ({quoted})"


def _timestamp(name: str, **kwargs: object) -> Column:
    return Column(name, DateTime(timezone=True), **kwargs)


def _reals(*names: str) -> list[Column]:
    return [Column(name, REAL) for name in names]


def _ints(*names: str) -> list[Column]:
    return [Column(name, Integer) for name in names]


def _texts(*names: str) -> list[Column]:
    return [Column(name, Text) for name in names]


def _provenance(*, nullable: bool = False) -> list[Column]:
    return [
        Column("pipeline_version", Text, nullable=nullable),
        Column("git_sha", Text),
        Column("config_hash", Text, nullable=nullable),
    ]


def build_metadata(schema_reduced: str = "reduced", schema_raw: str = "raw") -> MetaData:
    """All processed-data tables (plus the raw parent stub) in the given schemas."""
    md = MetaData(naming_convention=_NAMING)
    out = schema_reduced or None

    raw = Table(
        RAW_PARENT, md, Column("id", Integer, primary_key=True), schema=schema_raw or None
    )

    run = Table(
        "processing_run",
        md,
        _identity(),
        Column("pipeline", Text, nullable=False, default="robo43", server_default="robo43"),
        *_provenance(),
        Column("instrument", Text, nullable=False),
        Column("stages", Text, nullable=False),
        Column("selection", _json(), nullable=False),
        Column("n_selected", Integer, nullable=False),
        *_ints("n_ok", "n_degraded", "n_failed"),
        Column("outdir", Text, nullable=False),
        Column("host", Text),
        Column("status", Text, nullable=False),
        _timestamp("started_at", nullable=False),
        _timestamp("finished_at"),
        Column("wall_s", REAL),
        Column("error", Text),
        CheckConstraint(_in_list("status", RUN_STATUSES), name="status"),
        schema=out,
    )

    master = Table(
        "calib_master",
        md,
        _identity(),
        Column("run_id", _big(), ForeignKey(run.c.id, ondelete="SET NULL")),
        Column("instrume", Text, nullable=False),
        Column("cal_type", Text, nullable=False),
        *_texts("filter", "flat_kind"),
        Column("exptime", REAL),
        Column("readout", Text),
        Column("night", Date, nullable=False),
        Column("product_path", Text, nullable=False),
        Column("checksum_sha256", Text, nullable=False),
        *_ints("n_combine", "n_rejected"),
        Column("comb_method", Text),
        Column("rej_frac", REAL),
        *_ints("nused_min", "nused_max"),
        *_reals("oscan_level", "gain_e_adu", "read_noise_e", "gain_scatter"),
        Column("n_cold", Integer),
        Column("frac_cold", REAL),
        Column("calib_fallback", Boolean),
        Column("reused", Boolean),
        Column("source_nights", Text),
        *_provenance(),
        _timestamp("created_at", nullable=False, server_default=func.now()),
        CheckConstraint(_in_list("cal_type", CAL_TYPES), name="cal_type"),
        UniqueConstraint("product_path"),
        schema=out,
    )

    Table(
        "calib_master_input",
        md,
        Column("master_id", _big(), ForeignKey(master.c.id, ondelete="CASCADE"), nullable=False),
        Column("filename", Text, nullable=False),
        Column("raw_id", Integer, ForeignKey(raw.c.id, ondelete="SET NULL"), index=True),
        Column("accepted", Boolean, nullable=False),
        PrimaryKeyConstraint("master_id", "filename"),
        schema=out,
    )

    frame = Table(
        "processed_table",
        md,
        _identity(),
        Column("raw_id", Integer, ForeignKey(raw.c.id, ondelete="CASCADE"), nullable=False),
        Column("instmode", Text, nullable=False),
        Column("run_id", _big(), ForeignKey(run.c.id, ondelete="SET NULL")),
        *_texts("filename", "product_path", "checksum_sha256"),
        Column("is_current", Boolean, nullable=False, default=True, server_default=true()),
        Column("proc_status", Text, nullable=False),
        Column("proc_code", Integer),
        *_texts("steps_applied", "steps_skipped", "error"),
        *[
            Column(name, _big(), ForeignKey(master.c.id, ondelete="RESTRICT"))
            for name in ("bias_id", "dark_id", "flat_id", "mask_id")
        ],
        *_provenance(),
        *_texts("instprof", "instpver"),
        _timestamp("date_proc"),
        _timestamp("date_insert", nullable=False, server_default=func.now()),
        Column("duration_s", REAL),
        Column("bunit", Text),
        Column("gain_e_adu", REAL),
        Column("gain_src", Text),
        Column("read_noise_e", REAL),
        *_reals("med_raw", "oscan_level", "med_bias", "med_dark", "med_flat", "med_final"),
        *_texts("trim_region", "dark_method"),
        Column("calib_fallback", Boolean),
        Column("cr_npix", Integer),
        Column("cr_frac", REAL),
        Column("cr_method", Text),
        Column("kw_sources", _json()),
        CheckConstraint(_in_list("instmode", INSTMODES), name="instmode"),
        CheckConstraint(_in_list("proc_status", PROC_STATUSES), name="proc_status"),
        UniqueConstraint("product_path"),
        UniqueConstraint("raw_id", "config_hash", name="uq_processed_table_raw_config"),
        schema=out,
    )
    Index(
        "uq_processed_table_current",
        frame.c.raw_id,
        unique=True,
        postgresql_where=text("is_current"),
        sqlite_where=text("is_current"),
    )

    def mode_id() -> Column:
        return Column(
            "id",
            _big(),
            ForeignKey(frame.c.id, ondelete="CASCADE"),
            primary_key=True,
            autoincrement=False,
        )

    photometry = Table(
        "processed_photometry",
        md,
        mode_id(),
        # astrometry
        Column("wcs_solved", Boolean),
        Column("astrom_rms_arcsec", REAL),
        *_ints("astrom_nsrc", "astrom_nmatch"),
        *_reals("astrom_logodds", "pixscale_arcsec"),
        Column("astrom_sip_order", Integer),
        *_texts("astrom_index", "astrom_rung"),
        Column("astrom_blind", Boolean),
        Column("astrom_solver", Text),
        # footprint
        Column("ra_center_deg", Double),
        Column("dec_center_deg", Double),
        Column("wcs", _json()),
        # detection
        *_ints("n_sources", "n_stars", "n_clean", "n_reject", "n_satur", "n_badpix"),
        Column("det_thresh", REAL),
        Column("cat_soft", Text),
        # image quality, sky, depth
        *_reals("fwhm_pix", "fwhm_arcsec", "ellipticity", "theta"),
        *_reals("sky_level", "sky_rms"),
        Column("sky_unit", Text),
        *_reals("lim_mag3", "lim_mag5", "snr_lim"),
        # zero point
        *_reals("zp", "zp_err", "zp_rms"),
        Column("zp_nstar", Integer),
        *_texts("zp_cat", "zp_band", "magsys"),
        Column("is_photometric", Boolean),
        # apertures
        *_texts("aper_radii", "aper_unit"),
        schema=out,
    )
    Index(
        "ix_processed_photometry_center",
        photometry.c.dec_center_deg,
        photometry.c.ra_center_deg,
    )

    # Stubs until a pipeline fills them.
    Table("processed_polarimetry", md, mode_id(), schema=out)
    Table("processed_spectroscopy", md, mode_id(), schema=out)
    return md


def reduced_tables(md: MetaData) -> dict[str, Table]:
    """``name -> Table`` for the tables robo43 owns (the raw stub is left out)."""
    by_name = {t.name: t for t in md.tables.values()}
    return {name: by_name[name] for name in TABLE_NAMES}


def ddl_statements(schema_reduced: str, schema_raw: str) -> list[str]:
    """The PostgreSQL ``CREATE TABLE`` / ``CREATE INDEX`` statements, in creation order."""
    dialect = postgresql.dialect()
    statements: list[str] = []
    for table in reduced_tables(build_metadata(schema_reduced, schema_raw)).values():
        statements.append(str(CreateTable(table).compile(dialect=dialect)).strip())
        for index in sorted(table.indexes, key=lambda i: str(i.name)):
            statements.append(str(CreateIndex(index).compile(dialect=dialect)).strip())
    return statements


def create_tables(
    engine: Engine | None, settings: Settings, *, dry_run: bool = False
) -> list[str]:
    """Create the missing robo43 tables (``checkfirst``: idempotent, never drops or alters).

    With ``dry_run`` nothing is touched (``engine`` may be ``None``) and the PostgreSQL DDL is
    returned; otherwise the names of the tables that are now present are returned.  The schemas
    themselves must already exist.
    """
    schema_reduced, schema_raw = settings.db.schema_reduced, settings.db.schema_raw
    if dry_run:
        return ddl_statements(schema_reduced, schema_raw)
    md = build_metadata(schema_reduced, schema_raw)
    tables = list(reduced_tables(md).values())
    md.create_all(engine, tables=tables, checkfirst=True)
    return [t.fullname for t in tables]
