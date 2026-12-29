"""Write what the pipeline made into the processed-data tables.

Everything comes from files that already exist: the masters in ``OUT/calib``,
``OUT/proc_status.csv`` and the headers of the products it names.  No metric is recomputed, so a
file and its row cannot disagree.  Every write is an upsert on a natural key (``product_path``
for masters, ``(raw_id, config_hash)`` for frames), so ingesting twice changes no row count.

A processed-frame row stores only what the pipeline created; everything else is inherited from
the raw row through ``raw_id``.
"""

from __future__ import annotations

import csv
import logging
import math
import re
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from sqlalchemy import delete, or_, select, update

import robo43
from robo43.calib.seal import working_name
from robo43.db.models import INSTMODES, MODE_TABLES, PROC_STATUSES, build_metadata, reduced_tables
from robo43.db.query import RawFrame, frames_by_path, night_of, raw_tables
from robo43.exceptions import DatabaseError
from robo43.products.catalog import CatalogMetrics
from robo43.provenance import sha256_file

if TYPE_CHECKING:
    from sqlalchemy import Table
    from sqlalchemy.engine import Connection, Engine

    from robo43.config import Settings

__all__ = [
    "IngestSummary",
    "ingest_outdir",
    "master_files",
    "read_status_csv",
    "run_provenance",
    "settings_provenance",
]

logger = logging.getLogger(__name__)

STATUS_CSV = "proc_status.csv"
_FAILED_STATUSES = ("reduction_error", "FAILED")
_PROVENANCE = ("pipeline_version", "git_sha", "config_hash")
_WCS_CARD = re.compile(
    r"^(WCSAXES|CTYPE\d|CRVAL\d|CRPIX\d|CUNIT\d|CDELT\d|CD\d_\d|PC\d_\d|LONPOLE|LATPOLE"
    r"|RADESYS|EQUINOX|(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+))$"
)
_INPUT_CARD = re.compile(r"^(IMCMB|IMREJ)\d+$")
_COMPRESSION = (".fz", ".gz")


@dataclass(slots=True)
class IngestSummary:
    """What one ingest wrote."""

    n_masters: int = 0
    n_ok: int = 0
    n_degraded: int = 0
    n_failed: int = 0
    n_skipped: int = 0

    def add(self, other: IngestSummary) -> None:
        self.n_masters += other.n_masters
        self.n_ok += other.n_ok
        self.n_degraded += other.n_degraded
        self.n_failed += other.n_failed
        self.n_skipped += other.n_skipped


# --------------------------------------------------------------------------- value coercion


def _num(value: Any) -> float | None:
    """A finite float, or ``None`` (also for the header sentinel ``'NONE'``)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value: Any) -> int | None:
    number = _num(value)
    return None if number is None else int(number)


def _str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _bool(value: Any) -> bool | None:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "none"):
            return None
        return text in ("true", "t", "1")
    return None if value is None else bool(value)


def _master_name(value: Any) -> str | None:
    """The master file name in ``BIASFIL``-style cards, or ``None`` for 'NONE'/'applied'."""
    text = _str(value)
    if text is None or text.lower() in ("none", "applied"):
        return None
    return working_name(Path(text).name)


def _timestamp(value: Any) -> datetime | None:
    text = _str(value)
    if text is None:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _software(header: Mapping[str, Any], name_key: str, version_key: str) -> str | None:
    parts = [_str(header.get(name_key)), _str(header.get(version_key))]
    if parts[0] is None:
        return None
    return " ".join(p for p in parts if p)


# --------------------------------------------------------------------------- provenance


def settings_provenance(settings: Settings) -> dict[str, str | None]:
    """``pipeline_version`` / ``git_sha`` / ``config_hash`` of the running code."""
    return {
        "pipeline_version": robo43.__version__,
        "git_sha": robo43.git_sha(),
        "config_hash": settings.config_hash(),
    }


def run_provenance(engine: Engine, settings: Settings, run_id: int) -> dict[str, str | None]:
    """The provenance recorded on an existing ``processing_run`` row."""
    run = _tables(settings)["processing_run"]
    with engine.connect() as conn:
        row = conn.execute(
            select(*[run.c[name] for name in _PROVENANCE]).where(run.c.id == run_id)
        ).first()
    if row is None:
        msg = f"no processing_run row with id {run_id}"
        raise DatabaseError(msg)
    return dict(zip(_PROVENANCE, row, strict=True))


def _tables(settings: Settings) -> dict[str, Table]:
    md = build_metadata(settings.db.schema_reduced, settings.db.schema_raw)
    return reduced_tables(md)


def _upsert(
    conn: Connection,
    table: Table,
    values: Mapping[str, Any],
    conflict: Sequence[str],
    *,
    keep: Sequence[str] = (),
) -> None:
    """``INSERT ... ON CONFLICT (conflict) DO UPDATE``; ``keep`` columns are insert-only."""
    if conn.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif conn.dialect.name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:
        msg = f"unsupported database dialect: {conn.dialect.name}"
        raise DatabaseError(msg)
    statement = insert(table).values(**values)
    index = [table.c[name] for name in conflict]
    updates = {
        name: statement.excluded[name]
        for name in values
        if name not in conflict and name not in keep
    }
    if updates:
        statement = statement.on_conflict_do_update(index_elements=index, set_=updates)
    else:
        statement = statement.on_conflict_do_nothing(index_elements=index)
    conn.execute(statement)


# --------------------------------------------------------------------------- masters


def master_files(calibdir: Path) -> list[tuple[Path, str]]:
    """``(path, cal_type)`` of every master in ``calibdir``."""
    found: list[tuple[Path, str]] = []
    for pattern, cal_type in (
        ("master_bias.fits", "bias"),
        ("master_dark_*.fits", "dark"),
        ("dark_current_map.fits", "dark"),
        ("master_flat_*.fits", "flat"),
        ("mask.fits", "mask"),
    ):
        found.extend((path, cal_type) for path in sorted(calibdir.glob(pattern)))
        # Per-camera-configuration masters (robo43 reduce, split_by_config).
        found.extend((path, cal_type) for path in sorted(calibdir.glob(f"cfg_*/{pattern}")))
    return found


def _cold_stats(calibdir: Path, header: Mapping[str, Any]) -> tuple[int | None, float | None]:
    name = _master_name(header.get("COLDPIX"))
    if name is None or not (calibdir / name).is_file():
        return None, None
    cold = fits.getheader(calibdir / name, "COLDPIX")
    return _int(cold.get("NCOLD")), _num(cold.get("FRCOLD"))


def _source_nights(header: Mapping[str, Any]) -> str | None:
    for key in ("BIASNGT", "DARKNGT", "FLATNGT"):
        if _str(header.get(key)):
            return _str(header.get(key))
    for prefix in ("BIAS", "FLAT"):
        first = _str(header.get(f"{prefix}N1"))
        if first:
            last = _str(header.get(f"{prefix}N2"))
            return f"{first}..{last} ({_int(header.get(f'{prefix}NNGT'))} nights)"
    return None


def _master_row(path: Path, cal_type: str) -> tuple[dict[str, Any], list[tuple[str, bool]]]:
    """Column values read from a master's header, and its ``(filename, accepted)`` inputs."""
    # MaskSet.write puts its cards on the DQ extension, not on the primary HDU.
    header = fits.getheader(path, "DQ" if cal_type == "mask" else 0)

    filter_name = flat_kind = None
    n_cold: int | None = None
    frac_cold: float | None = None
    if cal_type == "flat":
        key = path.stem.removeprefix("master_flat_")
        suffix = None
        for candidate in ("sky", "dome"):
            if key.endswith(f"_{candidate}"):
                key, suffix = key.removesuffix(f"_{candidate}"), candidate
        filter_name = key
        flat_kind = _str(header.get("FLATKIND")) or suffix
        n_cold, frac_cold = _cold_stats(path.parent, header)
    elif cal_type == "mask":
        n_cold, frac_cold = _int(header.get("NCOLD")), _num(header.get("FRCOLD"))

    inputs: dict[str, bool] = {}
    for keyword in header:
        match = _INPUT_CARD.match(keyword)
        if match:
            name = str(header[keyword]).strip()
            inputs[name] = inputs.get(name, False) or match.group(1) == "IMCMB"

    values = {
        "cal_type": cal_type,
        "filter": filter_name,
        "flat_kind": flat_kind,
        "exptime": _num(header.get("EXPTIME")) if cal_type == "dark" else None,
        "readout": _str(header.get("READOUTM")),
        "product_path": str(path),
        "checksum_sha256": sha256_file(path),
        "n_combine": _int(header.get("NCOMBINE")),
        "n_rejected": _int(header.get("FLATNREJ")),
        "comb_method": _str(header.get("COMBMETH")),
        "rej_frac": _num(header.get("REJFRAC")),
        "nused_min": _int(header.get("NUSEDMIN")),
        "nused_max": _int(header.get("NUSEDMAX")),
        "oscan_level": _num(header.get("OSCANLVL")),
        "gain_e_adu": _num(header.get("GAINVAL")),
        "read_noise_e": _num(header.get("GAINRN")),
        "gain_scatter": _num(header.get("GAINSCT")),
        "n_cold": n_cold,
        "frac_cold": frac_cold,
        "calib_fallback": _bool(header.get("CALFBACK")),
        "reused": bool(header.get("FLATREUS", False)) if cal_type == "flat" else None,
        "source_nights": _source_nights(header),
    }
    return values, sorted(inputs.items())


def _name_candidates(name: str) -> set[str]:
    candidates = {name}
    for suffix in _COMPRESSION:
        if name.lower().endswith(suffix):
            candidates.add(name[: -len(suffix)])
    return candidates


def _resolve_raw_ids(
    conn: Connection, settings: Settings, instrume: str, names: Sequence[str]
) -> dict[str, int | None]:
    """Raw ids by ``FILENAME`` (else the ``raw_path`` basename); ``None`` when not unique."""
    if not names:
        return {}
    primary, _ = raw_tables(settings.db.schema_raw)
    candidates = sorted(set().union(*[_name_candidates(n) for n in names]))
    rows = conn.execute(
        select(primary.c.id, primary.c["FILENAME"]).where(
            primary.c["INSTRUME"] == instrume, primary.c["FILENAME"].in_(candidates)
        )
    ).all()
    resolved: dict[str, int | None] = {}
    for name in names:
        ids = [row[0] for row in rows if row[1] in _name_candidates(name)]
        if not ids:
            ids = list(
                conn.execute(
                    select(primary.c.id).where(
                        primary.c["INSTRUME"] == instrume,
                        primary.c.raw_path.endswith(f"/{name}", autoescape=True),
                    )
                ).scalars()
            )
        resolved[name] = ids[0] if len(ids) == 1 else None
    return resolved


def _ingest_master(
    conn: Connection,
    settings: Settings,
    tables: Mapping[str, Table],
    path: Path,
    cal_type: str,
    *,
    instrume: str,
    night: date,
    run_id: int | None,
    provenance: Mapping[str, str | None],
) -> None:
    master, inputs_table = tables["calib_master"], tables["calib_master_input"]
    values, inputs = _master_row(path, cal_type)
    values.update(provenance, instrume=instrume, night=night, run_id=run_id)
    old = conn.execute(
        select(master.c.checksum_sha256).where(master.c.product_path == str(path))
    ).scalar()
    # An unchanged file keeps the run and code that made it.
    keep = ("run_id", *_PROVENANCE) if old == values["checksum_sha256"] else ()
    _upsert(conn, master, values, ["product_path"], keep=keep)
    master_id = conn.execute(
        select(master.c.id).where(master.c.product_path == str(path))
    ).scalar_one()

    conn.execute(delete(inputs_table).where(inputs_table.c.master_id == master_id))
    raw_ids = _resolve_raw_ids(conn, settings, instrume, [name for name, _ in inputs])
    for name, accepted in inputs:
        conn.execute(
            inputs_table.insert().values(
                master_id=master_id, filename=name, raw_id=raw_ids[name], accepted=accepted
            )
        )


# --------------------------------------------------------------------------- frames


@dataclass(slots=True)
class _Headers:
    path: Path
    sci: fits.Header
    catalog: fits.Header | None


def _read_headers(path: Path) -> _Headers:
    with fits.open(path, mode="readonly") as hdul:
        sci = hdul["SCI"].header.copy()
        catalog = hdul["CATALOG"].header.copy() if "CATALOG" in hdul else None
    return _Headers(path, sci, catalog)


def _footprint(header: fits.Header) -> tuple[float | None, float | None]:
    """RA/Dec (deg) of the image centre from the product's WCS."""
    nx, ny = _int(header.get("NAXIS1")), _int(header.get("NAXIS2"))
    if not nx or not ny:
        return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header).celestial
            ra, dec = wcs.all_pix2world((nx - 1) / 2.0, (ny - 1) / 2.0, 0)
    except Exception as exc:  # a bad WCS must not lose the rest of the row
        logger.warning("cannot evaluate the WCS at the image centre: %s", exc)
        return None, None
    return _num(ra), _num(dec)


def _wcs_cards(header: fits.Header) -> dict[str, Any]:
    return {key: header[key] for key in header if _WCS_CARD.match(key)}


def _photometry_values(headers: _Headers) -> dict[str, Any]:
    sci = headers.sci
    solved = sci.get("ASTRSOLV") is True
    ra, dec = _footprint(sci) if solved else (None, None)
    cat = headers.catalog if headers.catalog is not None else fits.Header()
    m = CatalogMetrics.from_header(cat)
    return {
        "wcs_solved": solved,
        "astrom_rms_arcsec": _num(sci.get("ASTRRMS")),
        "astrom_nsrc": _int(sci.get("ASTRNSRC")),
        "astrom_nmatch": _int(sci.get("ASTRNMAT")),
        "astrom_logodds": _num(sci.get("ASTRLODD")),
        "pixscale_arcsec": _num(sci.get("ASTRSCL")),
        "astrom_sip_order": _int(sci.get("ASTRSIP")),
        "astrom_index": None if sci.get("ASTRSERI") == "NONE" else _str(sci.get("ASTRSERI")),
        "astrom_rung": _str(sci.get("ASTRRUNG")),
        "astrom_blind": _bool(sci.get("ASTRBLND")),
        "astrom_solver": _software(sci, "ASTRSOFT", "ASTRSFTV"),
        "ra_center_deg": ra,
        "dec_center_deg": dec,
        "wcs": _wcs_cards(sci) if solved else None,
        "n_sources": _int(m.n_sources),
        "n_stars": _int(m.n_stars),
        "n_clean": _int(m.n_clean),
        "n_reject": _int(m.n_reject),
        "n_satur": _int(m.n_satur),
        "n_badpix": _int(m.n_badpix),
        "det_thresh": _num(m.det_thrsh),
        "cat_soft": _software(cat, "CATSOFT", "CATSOFTV"),
        "fwhm_pix": _num(m.fwhm_pix),
        "fwhm_arcsec": _num(m.fwhm_arc),
        "ellipticity": _num(m.ellip),
        "theta": _num(m.theta),
        "sky_level": _num(m.sky_lev),
        "sky_rms": _num(m.sky_rms),
        "sky_unit": _str(m.sky_unit),
        "lim_mag3": _num(m.lim_mag3),
        "lim_mag5": _num(m.lim_mag5),
        "snr_lim": _num(m.snr_lim),
        "zp": _num(m.zp),
        "zp_err": _num(m.zp_err),
        "zp_rms": _num(m.zp_rms),
        "zp_nstar": _int(m.zp_nstar),
        "zp_cat": _str(m.zp_cat),
        "zp_band": _str(m.zp_band),
        "magsys": _str(m.magsys),
        "is_photometric": m.photomet,
        "aper_radii": _str(cat.get("APERRAD")),
        "aper_unit": _str(m.aper_unit),
    }


#: Raw INSTMODE spellings (upper case) of the processed-table modes.
_INSTMODE_ALIASES = {
    "PHOT": "PHOTOMETRY",
    "POLAR": "POLARIMETRY",
    "PHOTOPOLARIMETRY": "POLARIMETRY",
    "POLARIMETRY": "POLARIMETRY",
}


def _instmode(frame: RawFrame) -> str:
    mode = (frame.instmode or "PHOTOMETRY").strip().upper()
    mode = _INSTMODE_ALIASES.get(mode, mode)
    if mode not in INSTMODES:
        logger.warning(
            "raw frame %s has unknown INSTMODE %r; treating it as PHOTOMETRY", frame.id, mode
        )
        return "PHOTOMETRY"
    return mode


def _frame_values(
    row: Mapping[str, str],
    frame: RawFrame,
    headers: _Headers | None,
    *,
    run_id: int | None,
    provenance: Mapping[str, str | None],
) -> dict[str, Any]:
    h = headers.sci if headers is not None else fits.Header()
    records = []
    i = 1
    while f"KWSRC{i}" in h:
        records.append(str(h[f"KWSRC{i}"]))
        i += 1
    return {
        "raw_id": frame.id,
        "instmode": _instmode(frame),
        "run_id": run_id,
        "filename": headers.path.name if headers else None,
        "product_path": str(headers.path) if headers else None,
        "checksum_sha256": sha256_file(headers.path) if headers else None,
        "is_current": True,
        "proc_status": row["proc_status"],
        "proc_code": _int(row.get("proc_code")),
        "steps_applied": _str(row.get("steps_applied")),
        "steps_skipped": _str(row.get("steps_skipped")),
        "error": _str(row.get("error")),
        "pipeline_version": _str(h.get("PIPEVER")) or provenance["pipeline_version"],
        "git_sha": _str(h.get("PIPEGIT")) if headers else provenance["git_sha"],
        "config_hash": _str(h.get("PIPECFG")) or provenance["config_hash"],
        "instprof": _str(h.get("INSTPROF")),
        "instpver": _str(h.get("INSTPVER")),
        "date_proc": _timestamp(h.get("PIPEDATE")),
        "duration_s": _num(row.get("duration_s")),
        "bunit": _str(h.get("BUNIT")),
        "gain_e_adu": _num(h.get("GAINVAL")),
        "gain_src": _str(h.get("GAINSRC")),
        "read_noise_e": _num(h.get("GAINRN")),
        "med_raw": _num(h.get("MEDRAW")),
        "oscan_level": _num(h.get("OSCANLVL")),
        "med_bias": _num(h.get("MEDBIAS")),
        "med_dark": _num(h.get("MEDDARK")),
        "med_flat": _num(h.get("MEDFLAT")),
        "med_final": _num(h.get("MEDCOSM")),
        "trim_region": _str(h.get("TRIMREG")),
        "dark_method": _str(h.get("DARKMETH")),
        "calib_fallback": _bool(h.get("CALFBACK")),
        "cr_npix": _int(h.get("CRNPIX")),
        "cr_frac": _num(h.get("CRFRAC")),
        "cr_method": _str(h.get("CRSOFT")),
        "kw_sources": records or None,
    }


def _ingest_frame(
    conn: Connection,
    tables: Mapping[str, Table],
    values: dict[str, Any],
    headers: _Headers | None,
    calibdir: Path,
) -> None:
    """The writes of one frame; the caller holds the transaction."""
    frame, master = tables["processed_table"], tables["calib_master"]
    subdir = _str(headers.sci.get("CALSUB")) if headers else None
    master_dir = calibdir / subdir if subdir else calibdir
    for column, keyword in (
        ("bias_id", "BIASFIL"),
        ("dark_id", "DARKFIL"),
        ("flat_id", "FLATFIL"),
        ("mask_id", "MASKFIL"),
    ):
        values[column] = None
        name = _master_name(headers.sci.get(keyword)) if headers else None
        if name is None:
            continue
        values[column] = conn.execute(
            select(master.c.id).where(master.c.product_path == str(master_dir / name))
        ).scalar()
        if values[column] is None:
            logger.warning("%s=%s of %s is not an ingested master", keyword, name, headers.path)

    raw_id, config_hash = values["raw_id"], values["config_hash"]
    same_key = (frame.c.raw_id == raw_id) & (frame.c.config_hash == config_hash)
    if values["product_path"] is not None:
        # Another row's file at this path has been overwritten: it no longer has a product.
        conn.execute(
            update(frame)
            .where(
                frame.c.product_path == values["product_path"],
                or_(frame.c.raw_id != raw_id, frame.c.config_hash != config_hash),
            )
            .values(product_path=None, checksum_sha256=None)
        )
    conn.execute(
        update(frame)
        .where(frame.c.raw_id == raw_id, frame.c.config_hash != config_hash)
        .values(is_current=False)
    )
    old = conn.execute(select(frame.c.checksum_sha256).where(same_key)).scalar()
    unchanged = old is not None and old == values["checksum_sha256"]
    _upsert(
        conn, frame, values, ["raw_id", "config_hash"], keep=("run_id",) if unchanged else ()
    )
    frame_id = conn.execute(select(frame.c.id).where(same_key)).scalar_one()

    mode_table = MODE_TABLES[values["instmode"]] if headers else None
    for name in MODE_TABLES.values():
        if name != mode_table:
            conn.execute(delete(tables[name]).where(tables[name].c.id == frame_id))
    if headers is None:
        return
    mode_values: dict[str, Any] = {"id": frame_id}
    if mode_table == "processed_photometry":
        mode_values.update(_photometry_values(headers))
    _upsert(conn, tables[mode_table], mode_values, ["id"])


# --------------------------------------------------------------------------- one directory


def read_status_csv(outdir: Path) -> list[dict[str, str]]:
    """The rows of ``outdir/proc_status.csv`` (empty when there is none)."""
    path = outdir / STATUS_CSV
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _product_path(row: Mapping[str, str], outdir: Path) -> Path | None:
    text = _str(row.get("product_path"))
    if text is None:
        return None
    path = Path(text).resolve()
    if not path.is_file():
        path = outdir / path.name  # the output tree was moved
    return path if path.is_file() else None


def _collect_frames(
    rows: Sequence[dict[str, str]],
    by_path: Mapping[str, RawFrame],
    outdir: Path,
    summary: IngestSummary,
) -> list[tuple[dict[str, str], RawFrame, _Headers | None]]:
    """Pair status rows with their raw frame and product headers."""
    collected = []
    for row in rows:
        frame = by_path.get(row["path"])
        status = row.get("proc_status")
        if frame is None:
            logger.warning("%s is not in the selection / raw tables; not ingested", row["path"])
        elif status not in PROC_STATUSES:
            logger.warning("%s has unknown proc_status %r; not ingested", row["path"], status)
        else:
            path = _product_path(row, outdir)
            try:
                headers = _read_headers(path) if path is not None else None
            except (OSError, KeyError, ValueError) as exc:
                logger.error("cannot read product %s: %s", path, exc)
            else:
                if headers is not None or status in _FAILED_STATUSES:
                    collected.append((row, frame, headers))
                    continue
                logger.error("product of %s is missing; not ingested", row["path"])
        summary.n_skipped += 1
    return collected


def ingest_outdir(
    engine: Engine,
    settings: Settings,
    outdir: str | Path,
    *,
    frames: Sequence[RawFrame] | None = None,
    run_id: int | None = None,
    provenance: Mapping[str, str | None] | None = None,
    raw_table: str | None = None,
) -> IngestSummary:
    """Ingest the masters and frames of one output directory.

    ``frames`` is the selection the directory was processed from; without it the raw frames are
    looked up in ``primary_table`` by the ``path`` column of ``proc_status.csv``.  Masters are
    written first (one transaction each), then one transaction per frame.
    """
    outdir = Path(outdir).resolve()
    calibdir = outdir / "calib"
    provenance = dict(provenance or settings_provenance(settings))
    tables = _tables(settings)
    summary = IngestSummary()

    rows = read_status_csv(outdir)
    if frames is None:
        by_path = frames_by_path(
            engine, settings, [row["path"] for row in rows], raw_table=raw_table
        )
        known = list(by_path.values())
    else:
        by_path = {f.raw_path: f for f in frames}
        known = list(frames)

    nights = Counter(f.night for f in known if f.night)
    night = night_of(f"/{outdir.name}/-") or (nights.most_common(1)[0][0] if nights else None)
    instruments = Counter(f.instrume for f in known if f.instrume)
    masters = master_files(calibdir)
    if masters and (night is None or not instruments):
        logger.warning(
            "cannot tell the night/instrument of %s; its masters are not ingested", outdir
        )
    elif masters:
        instrume = instruments.most_common(1)[0][0]
        science_night = datetime.strptime(night, "%Y%m%d").date()
        for path, cal_type in masters:
            try:
                with engine.begin() as conn:
                    _ingest_master(
                        conn,
                        settings,
                        tables,
                        path,
                        cal_type,
                        instrume=instrume,
                        night=science_night,
                        run_id=run_id,
                        provenance=provenance,
                    )
            except (OSError, KeyError) as exc:
                logger.error("cannot read master %s: %s", path, exc)
                continue
            summary.n_masters += 1

    collected = _collect_frames(rows, by_path, outdir, summary)
    hashes = Counter(
        _str(h.sci.get("PIPECFG")) for _, _, h in collected if h and h.sci.get("PIPECFG")
    )
    if hashes:
        # A failed frame has no header: it belongs to the configuration of its neighbours.
        provenance["config_hash"] = hashes.most_common(1)[0][0]

    for row, frame, headers in collected:
        values = _frame_values(row, frame, headers, run_id=run_id, provenance=provenance)
        with engine.begin() as conn:
            _ingest_frame(conn, tables, values, headers, calibdir)
        if row["proc_status"] == "reduced":
            summary.n_ok += 1
        elif row["proc_status"] == "reduced_degraded":
            summary.n_degraded += 1
        else:
            summary.n_failed += 1
    return summary
