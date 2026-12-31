"""``manifest.json`` of a delivered night (``docs/CONTRACT_lnapgdb.md`` section 2).

Everything comes from files in the night directory: the stage status CSVs, the headers of the
products, catalogues and polarimetry sequences, the masters under ``calib/`` and the replaced
versions under ``superseded/``.  The manifest is written last, by atomic rename.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import shutil
import socket
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

import robo43
from robo43.calib.fallback import parse_night_dirname
from robo43.products.failflag import (
    DEGRADED_BITS,
    FAILFLAG_BITS,
    PHOTOMETRY_BITS,
    FailFlag,
    flag_names,
    status_from_flags,
)
from robo43.products.versioning import SUPERSEDED_DIR, content_uuid, new_uuid, read_uuid
from robo43.provenance import sha256_file

__all__ = [
    "MANIFEST_ARCHIVE",
    "MANIFEST_NAME",
    "MASTER_CARDS",
    "METRIC_CARDS",
    "SCHEMA",
    "SEQUENCE_CARDS",
    "archive_manifest",
    "build_manifest",
    "write_manifest",
]

logger = logging.getLogger(__name__)

SCHEMA = "robo43-manifest/1"
MANIFEST_NAME = "manifest.json"
#: Every manifest of a night that was later replaced, as ``<manifest_uuid>.json``.
MANIFEST_ARCHIVE = "manifests"

#: Header cards of contract section 4 copied into each frame entry's ``metrics``.
METRIC_CARDS: tuple[str, ...] = (
    # reduction
    "PIPENAME", "PIPEMODE", "PIPEVER", "PIPEGIT", "PIPETAG", "PIPECFG", "PIPEDATE",
    "INSTPROF", "INSTPVER", "INSTPSHA", "MEDRAW",
    "MEDBIAS", "MEDDARK", "MEDFLAT", "MEDCOSM", "GAINVAL", "GAINSRC", "GAINRN", "OSCANLVL",
    "TRIMREG", "DARKMETH", "DARKSCL", "CRREJ", "CRNPIX", "CRFRAC", "CALFBACK", "BUNIT",
    # astrometry
    "ASTRSOLV", "ASTRFAIL", "ASTRRMS", "ASTRNMAT", "ASTRNSRC", "ASTRSCL", "ASTRSIP",
    "ASTRSERI", "ASTRSOFT", "ASTRSFTV", "WCSSRC",
    # photometry and calibration
    "NSOURCES", "NSATUR", "FWHMPIX", "FWHMARC", "SKYLEV", "SKYRMS", "PIXSCALE", "AIRMASS",
    "DETTHRSH", "CATSOFT", "CATSOFTV",
    *(f"APERD{i}" for i in range(1, 6)),
    *(f"APERR{i}" for i in range(1, 6)),
    "ZPMETH", "ZP", "ZPERR", "ZPRMS", "ZPNSTAR", "ZPCAT", "ZPBAND", "ZPCOLB", "ZPCOLC0",
    "ZPAPER", "PHOTOMET", "MAGSYS", "PSFSOFT", "PSFSOFTV", "PSFNSTAR", "PSFFWHM", "PSFCHI2",
    "PSFHS", "ZPPSF", "ZPPSFERR", "ZPPSFN", "LIMMAG5",
    # what it takes to get back to instrumental values (contract section 5a)
    "ZPINST", "ZPCOLNM", "ZPSURFO", *(f"ZPSF{i:02d}" for i in range(5)),
    "ZPPCOLB", "ZPPCOLC0", *(f"ZPPS{i:02d}" for i in range(5)),
    # aperture correction, not included in any column (contract section 5a)
    *(f"APCOR{i}" for i in range(1, 6)),
    *(f"APCORE{i}" for i in range(1, 6)),
    "APCORN", "APCORMT",
)

#: Provenance cards in the ``metrics`` of a sequence entry and of a master entry.
SEQUENCE_CARDS: tuple[str, ...] = (
    "PIPENAME", "PIPEMODE", "PIPEVER", "PIPEGIT", "PIPETAG", "PIPECFG", "PIPEDATE", "POLCFG",
    "INSTPSHA",
)
MASTER_CARDS: tuple[str, ...] = ("PIPENAME", "PIPEMODE", "PIPEVER", "PIPEGIT")

_MASTER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("master_bias.fits", "bias"),
    ("master_dark_current.fits", "dark_current"),
    ("dark_current_map.fits", "dark_current"),
    ("master_dark_*.fits", "dark"),
    ("master_flat_*.fits", "flat"),
    ("mask.fits", "mask"),
)
_INPUT_CARD = re.compile(r"^(IMCMB|IMREJ)\d+$")


# --------------------------------------------------------------------------- small helpers


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, fits.card.Undefined):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if isinstance(value, bool | int | float | str) else str(value)


def _card(header: Mapping[str, Any], key: str) -> Any:
    """A header value, ``None`` when absent, empty or the sentinel ``'NONE'``."""
    value = _json_value(header.get(key))
    if isinstance(value, str) and value.strip() in ("", "NONE"):
        return None
    return value


def _number(header: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        try:
            value = float(header[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    return None


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _located(text: str | None, night_dir: Path) -> Path | None:
    """The file a status row names, also after the output tree was moved."""
    if not text:
        return None
    path = Path(os.path.abspath(text))  # noqa: PTH100
    if not path.is_file():
        path = night_dir / path.name
    return path if path.is_file() else None


def _headers(path: Path) -> tuple[fits.Header, fits.Header]:
    """``(SCI header, legacy CATALOG header or an empty one)`` of a product."""
    with fits.open(path) as hdul:
        sci = hdul["SCI" if "SCI" in hdul else 0].header.copy()
        catalog = hdul["CATALOG"].header.copy() if "CATALOG" in hdul else fits.Header()
    return sci, catalog


# --------------------------------------------------------------------------- frames


class _Stage:
    """The rows of one later stage's status CSV, by product file name."""

    def __init__(self, night_dir: Path, name: str) -> None:
        path = night_dir / name
        rows = _read_csv(path)
        self.mtime_ns = path.stat().st_mtime_ns if rows else 0
        self.rows = {Path(row["path"]).name: row for row in rows if row.get("path")}

    def row(self, product: Path, *, current: bool = False) -> dict[str, str] | None:
        """The product's row; with ``current``, only when the CSV is not older than the file."""
        row = self.rows.get(product.name)
        if row is not None and current and self.mtime_ns < product.stat().st_mtime_ns:
            return None
        return row


def _catalog_entry(
    product: Path, uid: str | None, legacy: fits.Header
) -> tuple[dict[str, Any] | None, fits.Header]:
    path = product.with_name(product.name.removesuffix("_proc.fits") + "_cat.fits")
    if not path.is_file():
        return None, fits.Header()
    try:
        header = fits.getheader(path, 0)
        parent = _card(header, "PARNUUID")
        if parent is not None and uid is not None and parent != uid:
            logger.warning("%s belongs to another version of %s; left out", path, product.name)
            return None, fits.Header()
        n_sources = _card(header, "NSOURCES")
        entry = {
            "path": str(path),
            "uuid": _card(header, "CATUUID"),
            "sha256": sha256_file(path),
            "n_sources": _card(legacy, "NSOURCES") if n_sources is None else n_sources,
        }
    except OSError as exc:
        logger.error("cannot read catalogue %s: %s", path, exc)
        return None, fits.Header()
    return entry, header


def _frame_entry(
    night_dir: Path,
    rawpath: str,
    row: Mapping[str, str] | None,
    info: Mapping[str, Any],
    astrometry: _Stage,
    photometry: _Stage,
) -> tuple[dict[str, Any], fits.Header]:
    """One entry of ``frames`` and the product's SCI header (empty without a product)."""
    from robo43.cli.reduce import proc_filename  # the CLI module imports the reducer

    expected_product = night_dir / proc_filename(rawpath)
    error: str | None = None
    flags = 0
    product: Path | None = None
    if row is None:
        flags = int(FailFlag.REDUCTION_EXCEPTION)
        error = "no status row was written for this frame"
    else:
        error = row.get("error") or None
        flags = _int(row.get("failflag"))
        if not flags and row.get("proc_status") in ("FAILED", "reduction_error"):
            flags = int(FailFlag.REDUCTION_EXCEPTION)
        product = _located(row.get("product_path"), night_dir)
        if row.get("product_path") and product is None:
            flags |= int(FailFlag.WRITE_FAILED)
            error = error or "the product file is missing"

    header, legacy = fits.Header(), fits.Header()
    uid = sha = None
    if product is not None:
        try:
            header, legacy = _headers(product)
            sha = sha256_file(product)
        except (OSError, KeyError) as exc:
            flags |= int(FailFlag.WRITE_FAILED)
            error = f"cannot read the product: {exc}"
            product = None
    catalog, cat_header = None, fits.Header()
    stages = {"reduce": "failed", "astrometry": "skipped", "photometry": "skipped"}
    if product is not None:
        uid = _card(header, "PRODUUID")
        flags |= _int(header.get("FAILFLAG"))
        catalog, cat_header = _catalog_entry(product, uid, legacy)
        flags |= _int(cat_header.get("FAILFLAG")) & int(PHOTOMETRY_BITS)
        solved = header.get("ASTRSOLV")
        astro_row = astrometry.row(product)
        if solved is True:
            stages["astrometry"] = "solved"
        elif solved is False or (astro_row and astro_row.get("error")):
            stages["astrometry"] = "failed"

        phot_row = photometry.row(product, current=True) or {}
        flags |= _int(phot_row.get("failflag")) & int(PHOTOMETRY_BITS)
        said = phot_row.get("status")
        # A skip stays a skip when the product was rewritten since (no catalogue either way).
        earlier = (photometry.row(product) or {}).get("status")
        if not said and catalog is None and earlier == "skipped":
            said = earlier
        if said == "failed" or (not said and phot_row.get("error")):
            flags |= int(FailFlag.PHOT_FAILED)
            error = error or phot_row.get("error") or None
        if flags & int(FailFlag.PHOT_FAILED):
            stages["photometry"] = "failed"
        elif said in ("ok", "skipped"):
            # An unsolved frame is measured into the product but delivers no catalogue.
            stages["photometry"] = said
        elif catalog is not None or (len(legacy) > 0 and solved is True):
            stages["photometry"] = "ok"
        status = status_from_flags(flags)
        stages["reduce"] = "degraded" if flags & int(DEGRADED_BITS) else "ok"
        if status == "failed":
            stages["reduce"] = "failed"

    current = uid
    if product is None and expected_product.is_file():
        current = read_uuid(expected_product)

    metric_headers = (cat_header, header, legacy)
    metrics: dict[str, Any] = {}
    for key in METRIC_CARDS:
        # The catalogue says ``photometry``; a frame's module is what its product says.
        sources = (header,) if key == "PIPEMODE" else metric_headers
        metrics[key] = next(
            (_json_value(h[key]) for h in sources if key in h), None
        ) if product is not None else None

    rawfile = (
        info.get("rawfile")
        or (row or {}).get("rawfile")
        or _card(header, "RAWFILE")
        or Path(rawpath).name
    )
    instmode = info.get("instmode") or _card(header, "INSTMODE") or "PHOTOMETRY"
    entry = {
        "rawfile": rawfile,
        "rawpath": rawpath,
        "instmode": str(instmode).strip().upper(),
        "status": status_from_flags(flags),
        "failflag": flags,
        "fail_bits": flag_names(flags),
        "error": error,
        "stages": stages,
        "product": None if product is None else {
            "path": str(product),
            "uuid": uid,
            "sha256": sha,
            "supersedes": _card(header, "PRODSUPR"),
        },
        "current_product_uuid": current,
        "catalog": catalog,
        "stamps": None,  # made by the delivery step, from the delivered product
        "masters": {
            kind: _card(header, f"{kind.upper()}UUID")
            for kind in ("bias", "dark", "flat", "mask")
        },
        "metrics": metrics,
    }
    return entry, header


def _frames(
    night_dir: Path, expected: Sequence[Mapping[str, Any]] | None, reduce_ran: bool
) -> list[tuple[dict[str, Any], fits.Header]]:
    """Every frame the run was asked to process, failures included.

    Without ``expected`` these are the rows of ``proc_status.csv`` (or the products, when there
    is no table).  With it, a frame without a row is failed if this run reduced, and is taken
    from its product otherwise.
    """
    from robo43.cli.reduce import proc_filename

    # ``rawpath`` is absolute; ``path`` is what the reduce command line said.
    rows = {
        row.get("rawpath") or os.path.abspath(row["path"]): row  # noqa: PTH100
        for row in _read_csv(night_dir / "proc_status.csv")
        if row.get("path")
    }

    def from_product(rawpath: str, path: Path) -> dict[str, str] | None:
        if not path.is_file():
            return None
        return {"path": rawpath, "product_path": str(path)}

    wanted: list[tuple[str, Mapping[str, Any], dict[str, str] | None]] = []
    if expected is not None:
        for info in expected:
            rawpath = os.path.abspath(info["rawpath"])  # noqa: PTH100
            row = rows.get(rawpath)
            # A later-stage run works on the product that is there, whatever an earlier
            # (failed) reduction left in the table.
            if not reduce_ran and not (row and row.get("product_path")):
                row = from_product(rawpath, night_dir / proc_filename(rawpath)) or row
            wanted.append((rawpath, info, row))
    elif rows:
        wanted = [(rawpath, {}, row) for rawpath, row in rows.items()]
    else:
        for path in sorted(night_dir.glob("*_proc.fits")):
            header = fits.getheader(path, 0)
            rawpath = str(header.get("RAWPATH") or header.get("RAWFILE") or path)
            row = {"path": rawpath, "product_path": str(path)}
            wanted.append((rawpath, {"rawfile": header.get("RAWFILE")}, row))

    astrometry = _Stage(night_dir, "astrometry_status.csv")
    photometry = _Stage(night_dir, "photometry_status.csv")
    return [
        _frame_entry(night_dir, rawpath, row, info, astrometry, photometry)
        for rawpath, info, row in wanted
    ]


# --------------------------------------------------------------------------- masters


def _source_nights(header: Mapping[str, Any], night: str | None) -> list[str]:
    for key in ("BIASNGT", "DARKNGT", "FLATNGT"):
        if _card(header, key):
            return str(header[key]).split(",")
    for prefix in ("BIAS", "FLAT"):
        first, last = _card(header, f"{prefix}N1"), _card(header, f"{prefix}N2")
        if first:
            return [str(first), str(last)]
    return [night] if night and not header.get("CALFBACK", False) else []


def _master_entry(
    path: Path, cal_type: str, *, night: str | None, instrume: str | None, telescop: str | None
) -> dict[str, Any]:
    primary = fits.getheader(path, 0)
    # MaskSet.write puts its cards on the DQ extension.
    header = fits.getheader(path, "DQ") if cal_type == "mask" else primary
    sha = sha256_file(path)

    filter_name = flat_kind = None
    n_cold, frac_cold = _card(header, "NCOLD"), _card(header, "FRCOLD")
    if cal_type == "flat":
        filter_name = path.stem.removeprefix("master_flat_")
        suffix = None
        for candidate in ("sky", "dome"):
            if filter_name.endswith(f"_{candidate}"):
                filter_name, suffix = filter_name.removesuffix(f"_{candidate}"), candidate
        flat_kind = str(_card(header, "FLATKIND") or suffix or "").lower() or None
        if flat_kind == "twilight" or (flat_kind == "dome" and telescop == "T80S"):
            flat_kind = "sky"  # T80S has sky flats only
        coldpix = _card(header, "COLDPIX")
        if coldpix and (path.parent / Path(str(coldpix)).name).is_file():
            cold = fits.getheader(path.parent / Path(str(coldpix)).name, "COLDPIX")
            n_cold, frac_cold = _card(cold, "NCOLD"), _card(cold, "FRCOLD")

    inputs: dict[str, bool] = {}
    for key in header:
        match = _INPUT_CARD.match(key)
        if match:
            original = ("ORCMB" if match.group(1) == "IMCMB" else "ORREJ") + key[5:]
            name = str(header.get(original) or header[key]).strip()
            inputs[name] = inputs.get(name, False) or match.group(1) == "IMCMB"
    n_rejected = _card(header, "FLATNREJ")
    if n_rejected is None and inputs:
        n_rejected = sum(1 for accepted in inputs.values() if not accepted)

    config_key = _card(header, "CALSUB")
    if config_key is None and path.parent.name.startswith("cfg_"):
        config_key = path.parent.name.removeprefix("cfg_")

    return {
        "uuid": _card(primary, "PRODUUID") or content_uuid(sha),
        "cal_type": cal_type,
        "path": str(path),
        "sha256": sha,
        "instrume": _card(header, "INSTRUME") or instrume,
        "filter": filter_name,
        "flat_kind": flat_kind,
        "exptime": _number(header, "EXPTIME"),
        "ccd_temp": _number(header, "CCDTEMP", "CCD-TEMP"),
        "readout": _card(header, "READOUTM"),
        "config_key": config_key,
        "night": night,
        "source_nights": _source_nights(header, night),
        "reused": bool(header.get("FLATREUS", False)),
        "n_combine": _card(header, "NCOMBINE"),
        "n_rejected": n_rejected,
        "comb_method": _card(header, "COMBMETH"),
        "gain_e_adu": _number(header, "GAINVAL"),
        "read_noise_e": _number(header, "GAINRN"),
        "oscan_level": _number(header, "OSCANLVL"),
        "n_cold": n_cold,
        "frac_cold": frac_cold,
        "inputs": [{"rawfile": k, "accepted": v} for k, v in sorted(inputs.items())],
        "metrics": {key: _card(primary, key) for key in MASTER_CARDS},
    }


def _master_paths(night_dir: Path) -> list[tuple[Path, str]]:
    calib = night_dir / "calib"
    found: dict[Path, str] = {}
    for directory in [calib, *sorted(calib.glob("cfg_*"))]:
        for pattern, cal_type in _MASTER_PATTERNS:
            for path in sorted(directory.glob(pattern)):
                found.setdefault(path, cal_type)
    return list(found.items())


# --------------------------------------------------------------------------- sequences, superseded


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _positions(value: Any) -> list[int]:
    return [int(p) for p in str(value or "").split(",") if p.strip()]


def _sequence_entry(path: Path) -> dict[str, Any]:
    """The entry (contract section 2.3) of one polarimetry product on disk."""
    with fits.open(path) as hdul:
        header = hdul[0].header.copy()
        frames: list[dict[str, Any]] = []
        if "POLFRAME" in hdul:
            table = hdul["POLFRAME"].data
            names = set(hdul["POLFRAME"].columns.names)

            def text(row: Any, *columns: str) -> str | None:
                return next((str(row[c]) for c in columns if c in names and str(row[c])), None)

            frames = [
                {
                    "rawfile": text(row, "rawfile", "raw_name"),
                    "product_uuid": text(row, "product_uuid"),
                    "position": int(row["position"]),
                    "psi_deg": _json_value(row["psi"]),
                }
                for row in table
            ]
    sha = sha256_file(path)
    uid = _card(header, "PRODUUID") or content_uuid(sha)
    flags = _int(header.get("FAILFLAG"))
    status = _card(header, "PROCSTAT") or str(_card(header, "STATUS") or "").lower() or None
    return {
        "name": path.name,
        "uuid": uid,
        "path": str(path),
        "sha256": sha,
        "current_uuid": uid,
        "instrume": _card(header, "INSTRUME"),
        "object": _card(header, "OBJECT"),
        "filter": _card(header, "FILTER"),
        "channel": _optional_int(_card(header, "CHANNEL")),
        "retarder": _card(header, "RETARDER"),
        "positions": _positions(header.get("POSLIST")),
        "n_frames": _card(header, "NFRAMES"),
        "frames": frames,
        "beam_dx": _card(header, "BEAMDX"),
        "beam_dy": _card(header, "BEAMDY"),
        "beam_scatter": _card(header, "BEAMSCAT"),
        "n_pairs": _card(header, "NPAIRS"),
        "theta0_deg": _card(header, "THETA0"),
        "status": status,
        "failflag": flags,
        "fail_bits": flag_names(flags),
        "metrics": {key: _card(header, key) for key in SEQUENCE_CARDS},
    }


def _attempt_entry(name: str, row: Mapping[str, str], current: str | None) -> dict[str, Any]:
    """A failed attempt that wrote nothing; ``name`` is the file it would have written and
    ``current`` the product that stays current."""
    flags = _int(row.get("failflag"))

    def number(key: str) -> float | None:
        return _number(row, key)

    return {
        "name": name,
        "uuid": None,
        "path": None,
        "sha256": None,
        "current_uuid": current,
        "instrume": row.get("instrume") or None,
        "object": row.get("object") or None,
        "filter": row.get("filter") or None,
        "channel": _optional_int(row.get("channel")),
        "retarder": row.get("retarder") or None,
        "positions": _positions(row.get("positions")),
        "n_frames": _optional_int(row.get("n_frames")),
        "frames": [],
        "beam_dx": number("beam_dx"),
        "beam_dy": number("beam_dy"),
        "beam_scatter": None,
        "n_pairs": _optional_int(row.get("n_pairs")),
        "theta0_deg": None,
        "status": "failed",
        "failflag": flags,
        "fail_bits": flag_names(flags),
        "metrics": dict.fromkeys(SEQUENCE_CARDS),
    }


def _sequence_entries(night_dir: Path) -> list[dict[str, Any]]:
    """Every sequence product of the night, and every attempt that failed to write one.

    The attempts come from ``polarimetry_status.csv``: a ``failed`` row with an empty ``uuid``
    that is not older than the file it names (which is then an earlier version).
    """
    directory = night_dir / "polarimetry"
    status_csv = night_dir / "polarimetry_status.csv"
    rows = _read_csv(status_csv)
    written = status_csv.stat().st_mtime_ns if rows else 0
    attempts: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("status") != "failed" or row.get("uuid") != "" or not row.get("product"):
            continue
        name = Path(row["product"]).name
        current = directory / name
        if not current.is_file() or current.stat().st_mtime_ns <= written:
            attempts[name] = row

    entries: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*_pol.fits")):
        try:
            entries[path.name] = _sequence_entry(path)
        except (OSError, KeyError, ValueError) as exc:
            logger.error("cannot read sequence product %s: %s", path, exc)
    for name, row in attempts.items():
        current = entries.get(name, {}).get("uuid")
        entries[name] = _attempt_entry(name, row, current)
    return [entries[name] for name in sorted(entries)]


def _kind(name: str) -> str:
    if name.endswith("_cat.fits"):
        return "catalog"
    if name.endswith("_pol.fits"):
        return "sequence"
    if name.endswith("_proc.fits"):
        return "product"
    return "master"


def _superseded_entries(night_dir: Path) -> list[dict[str, Any]]:
    root = night_dir / SUPERSEDED_DIR
    old = sorted(p for p in root.glob("*/*") if p.is_file())
    if not old:
        return []
    live = [
        *night_dir.glob("*_proc.fits"),
        *(p for p, _ in _master_paths(night_dir)),
        *night_dir.glob("polarimetry/*_pol.fits"),
    ]
    #: replaced PRODUUID -> the PRODUUID that replaced it
    successor: dict[str, str] = {}
    for path in [*live, *old]:
        try:
            header = fits.getheader(path, 0)
        except OSError:
            continue
        if _card(header, "PRODSUPR") and _card(header, "PRODUUID"):
            successor[header["PRODSUPR"]] = header["PRODUUID"]

    entries = []
    for path in old:
        uid = path.parent.name
        kind = _kind(path.name)
        by = successor.get(uid)
        if kind == "catalog":
            parent = read_uuid(path, "PARNUUID")
            by = successor.get(parent) if parent else None
            now = night_dir / path.name
            if by and read_uuid(now, "PARNUUID") == by:
                by = read_uuid(now, "CATUUID")
        entries.append({"uuid": uid, "path": str(path), "kind": kind, "superseded_by": by})
    return entries


# --------------------------------------------------------------------------- the manifest


def _common(headers: Sequence[fits.Header], key: str) -> Any:
    values = Counter(v for h in headers if (v := _card(h, key)) is not None)
    return values.most_common(1)[0][0] if values else None


def archive_manifest(night_dir: Path) -> None:
    """Keep the night's manifest under ``manifests/`` before it is replaced.

    ``db run --unprocessed`` needs every delivery lnapgdb has not loaded, and a manifest lists
    only the frames of its own run.
    """
    current = night_dir / MANIFEST_NAME
    try:
        uid = json.loads(current.read_text())["manifest_uuid"]
    except FileNotFoundError:
        return
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("cannot archive %s: %s", current, exc)
        return
    target = night_dir / MANIFEST_ARCHIVE / f"{uid}.json"
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(current, target)


def build_manifest(
    night_dir: str | Path,
    *,
    run_info: Mapping[str, Any] | None = None,
    expected: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Write ``night_dir/manifest.json`` (atomically) and return its path.

    Args:
        night_dir: One night's output directory.
        run_info: What the files cannot tell: ``source_schema`` (the lnapgdb schema the raw
            frames were selected from; absent or None when they were not), ``started_utc``,
            ``finished_utc``, ``host``, ``stages``, ``command``, ``config_hash``,
            ``instrument_profile``, ``profile_version``, ``night``, ``instrume``, ``telescop``.
        expected: The frames the run was asked to process, as ``{"rawpath", "rawfile",
            "instmode"}``; without it the rows of ``proc_status.csv``.
    """
    night_dir = Path(os.path.abspath(night_dir))  # noqa: PTH100
    info = dict(run_info or {})
    stages = list(info.get("stages") or ())
    built = _frames(night_dir, expected, "reduce" in stages)
    headers = [header for _, header in built if len(header)]

    night = night_dir.name if parse_night_dirname(night_dir.name) else info.get("night")
    instrume = info.get("instrume") or _common(headers, "INSTRUME")
    telescop = info.get("telescop") or _common(headers, "TELESCOP")
    masters = []
    for path, cal_type in _master_paths(night_dir):
        try:
            masters.append(
                _master_entry(
                    path, cal_type, night=night, instrume=instrume, telescop=telescop
                )
            )
        except (OSError, KeyError) as exc:
            logger.error("cannot read master %s: %s", path, exc)

    if not stages:
        stages = [
            stage
            for stage, name in (
                ("reduce", "proc_status.csv"),
                ("astrometry", "astrometry_status.csv"),
                ("photometry", "photometry_status.csv"),
                ("polarimetry", "polarimetry_status.csv"),
            )
            if (night_dir / name).is_file()
        ]
    manifest = {
        "schema": SCHEMA,
        "manifest_uuid": new_uuid(),
        "created_utc": _utc_now(),
        "night": night,
        "source_schema": info.get("source_schema"),
        "instrume": instrume,
        "telescop": telescop,
        "outdir": str(night_dir),
        "complete": True,
        "pipeline": {
            "name": "robo43",
            "version": _common(headers, "PIPEVER") or robo43.pipeline_version(),
            "git": _common(headers, "PIPEGIT") or robo43.git_sha(),
            "config_hash": _common(headers, "PIPECFG") or info.get("config_hash"),
            "instrument_profile": info.get("instrument_profile") or _common(headers, "INSTPROF"),
            "profile_version": info.get("profile_version") or _common(headers, "INSTPVER"),
        },
        "run": {
            "started_utc": info.get("started_utc"),
            "finished_utc": info.get("finished_utc"),
            "host": info.get("host") or socket.gethostname(),
            "stages": stages,
            "command": info.get("command"),
        },
        "failflag_bits": FAILFLAG_BITS,
        "masters": masters,
        "frames": [entry for entry, _ in built],
        "sequences": _sequence_entries(night_dir),
        "superseded": _superseded_entries(night_dir),
    }
    final = write_manifest(night_dir, manifest)
    logger.info("wrote %s (%d frame(s), %d master(s))", final, len(built), len(masters))
    return final


def write_manifest(night_dir: Path, manifest: Mapping[str, Any]) -> Path:
    """Keep the night's previous manifest and write ``manifest`` by atomic rename."""
    night_dir.mkdir(parents=True, exist_ok=True)
    archive_manifest(night_dir)
    final = night_dir / MANIFEST_NAME
    staged = night_dir / f".{MANIFEST_NAME}.tmp"
    try:
        with staged.open("w") as handle:
            json.dump(manifest, handle, indent=1, allow_nan=False, default=_json_value)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        staged.replace(final)
    finally:
        staged.unlink(missing_ok=True)
    return final
