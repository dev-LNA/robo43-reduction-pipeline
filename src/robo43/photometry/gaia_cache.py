"""Persistent, sky-tiled cache of Gaia DR3 stars and XP spectra.

The absolute calibration (:mod:`robo43.photometry.gaia_zp`) needs, per field, the
Gaia DR3 stars brighter than ``gaia_gmax`` and, for path (a), the XP continuous
spectra of the brightest of them.  Without ``photometry.gaia_cache_root`` these
come from one cone query per run, cached in the run's own output directory.
With it they come from this cache, shared by every run: a field is queried once,
ever, and a run that finds its field cached needs no network at all.

Layout under the root::

    gaia_dr3/stars/hpx8/<pix // 1000>/<pix>.fits   stars of one tile, G < GMAX
    gaia_dr3/xp/hpx8/<pix // 1000>/<pix>.fits      XP spectra of stars of that tile

A tile is a HEALPix pixel at level 8 (nested; ~0.23 deg, 0.052 deg^2).  Gaia's
``source_id`` carries the level-12 nested HEALPix index of the source in its top
bits, so the stars of a tile are exactly one ``source_id`` range: the ESA archive
answers that range query from its primary key in seconds, where a whole-field cone
(~1 deg) is aborted by the archive at times (2027-01-01: aborted after ~60 s for
radii >= 0.5 deg while small queries worked).  VizieR, the fallback, gets a cone
circumscribing the tile, cut back to the tile's ``source_id`` range.

A star tile records the magnitude limit it was fetched with (card ``GMAX``) and
is reused by any request with a limit at or below it.  An XP tile holds one row
per source asked for: the spectrum, or ``HAS_XP`` false when the archive has none,
so a star is never requested twice.  Both files are written atomically, under a
per-tile lock, so parallel photometry workers never fetch a tile twice.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table, vstack

__all__ = [
    "LEVEL",
    "STAR_COLUMNS",
    "GaiaCache",
    "cone_radius_for_area",
    "tile_id_range",
    "tile_of",
    "tiles_for_cone",
]

logger = logging.getLogger(__name__)

#: HEALPix level (nested) of a tile: nside 256.
LEVEL = 8
_NSIDE = 2**LEVEL
#: source_id = 2**35 * (level-12 nested HEALPix index) + a running number.
_IDS_PER_TILE = 2**35 * 4 ** (12 - LEVEL)

#: Columns of a star tile: the calibration's query columns plus ``has_xp_continuous``
#: (ESA only; VizieR tiles lack it).
STAR_COLUMNS: tuple[str, ...] = (
    "source_id",
    "ra",
    "dec",
    "ref_epoch",
    "pmra",
    "pmdec",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "ruwe",
    "phot_bp_rp_excess_factor",
    "duplicated_source",
)

#: Gaia published XP continuous spectra only for sources brighter than about this G.
XP_GMAX = 17.65

#: XP spectrum columns stored per source, as returned by the archive's datalink
#: (``DATAMODEL_GAIA``); the array-valued ones are stored as vector columns.
XP_SCALAR_COLUMNS: tuple[str, ...] = (
    "solution_id",
    "bp_basis_function_id",
    "bp_degrees_of_freedom",
    "bp_n_parameters",
    "bp_n_measurements",
    "bp_n_rejected_measurements",
    "bp_standard_deviation",
    "bp_chi_squared",
    "bp_n_relevant_bases",
    "bp_relative_shrinking",
    "rp_basis_function_id",
    "rp_degrees_of_freedom",
    "rp_n_parameters",
    "rp_n_measurements",
    "rp_n_rejected_measurements",
    "rp_standard_deviation",
    "rp_chi_squared",
    "rp_n_relevant_bases",
    "rp_relative_shrinking",
)
XP_ARRAY_COLUMNS: tuple[str, ...] = (
    "bp_coefficients",
    "bp_coefficient_errors",
    "bp_coefficient_correlations",
    "rp_coefficients",
    "rp_coefficient_errors",
    "rp_coefficient_correlations",
)

#: The archive gives the coefficients to float64 precision, errors and correlations to float32.
_XP_ARRAY_DTYPES: dict[str, type] = {
    name: (np.float64 if name.endswith("_coefficients") else np.float32)
    for name in XP_ARRAY_COLUMNS
}

#: Array lengths in DR3: 55 basis functions per spectrum, 55*54/2 correlations.
_XP_DR3_WIDTH: dict[str, int] = {
    name: (1485 if name.endswith("_correlations") else 55) for name in XP_ARRAY_COLUMNS
}

#: (pix, gmax, timeout_s) -> stars of the tile brighter than gmax.
TileQuery = Callable[[int, float, float], Table]
#: source ids -> DataFrame of XP continuous spectra (missing ids simply absent).
XpQuery = Callable[[list[int]], Any]


# ---------------------------------------------------------------------------
# Tile geometry
# ---------------------------------------------------------------------------


def _healpix() -> Any:
    from astropy_healpix import HEALPix

    return HEALPix(nside=_NSIDE, order="nested")


def tile_of(source_id: int | np.ndarray) -> int | np.ndarray:
    """Tile (level-8 nested HEALPix pixel) of a Gaia DR3 ``source_id``."""
    if isinstance(source_id, np.ndarray):
        return source_id.astype(np.int64) // _IDS_PER_TILE
    return int(source_id) // _IDS_PER_TILE


def tile_id_range(pix: int) -> tuple[int, int]:
    """``[lo, hi)`` range of the ``source_id`` of every star in tile ``pix``."""
    return pix * _IDS_PER_TILE, (pix + 1) * _IDS_PER_TILE


def tiles_for_cone(ra_deg: float, dec_deg: float, radius_deg: float) -> list[int]:
    """Every tile that overlaps the cone, even partly (sorted)."""
    pixels = _healpix().cone_search_lonlat(ra_deg * u.deg, dec_deg * u.deg, radius_deg * u.deg)
    return sorted(int(p) for p in np.unique(pixels))


def cone_radius_for_area(area_deg2: float) -> float:
    """Radius (deg) of the cone around a square field of ``area_deg2``: its half diagonal."""
    return float(np.sqrt(area_deg2 / 2.0))


def _tile_cone(pix: int) -> tuple[float, float, float]:
    """``(ra, dec, radius)`` of a cone circumscribing tile ``pix``, deg."""
    hp = _healpix()
    lon, lat = hp.healpix_to_lonlat([pix])
    centre = SkyCoord(lon[0], lat[0])
    blon, blat = hp.boundaries_lonlat([pix], step=4)
    edge = SkyCoord(blon[0], blat[0])
    radius = float(np.max(centre.separation(edge).deg)) * 1.02
    return float(centre.ra.deg), float(centre.dec.deg), radius


# ---------------------------------------------------------------------------
# Live tile and XP queries
# ---------------------------------------------------------------------------


def _esa_tile_query(pix: int, gmax: float, timeout_s: float) -> Table:
    """Stars of one tile from the ESA archive: a ``source_id`` range, polled and bounded."""
    from astroquery.gaia import Gaia

    lo, hi = tile_id_range(pix)
    cols = ", ".join((*STAR_COLUMNS, "has_xp_continuous"))
    adql = (
        f"SELECT {cols} FROM gaiadr3.gaia_source "
        f"WHERE source_id >= {lo} AND source_id < {hi} AND phot_g_mean_mag < {gmax}"
    )
    job = Gaia.launch_job_async(adql, background=True)
    start = time.monotonic()
    while True:
        phase = job.get_phase(update=True)
        if phase == "COMPLETED":
            return job.get_results()
        if phase in ("ERROR", "ABORTED"):
            msg = f"ESA Gaia archive job for tile {pix} finished in phase {phase!r}"
            raise RuntimeError(msg)
        if time.monotonic() - start > timeout_s:
            with contextlib.suppress(Exception):
                job.abort()
            msg = f"ESA Gaia archive query for tile {pix} exceeded the {timeout_s}s timeout"
            raise TimeoutError(msg)
        time.sleep(1.0)


def _vizier_tile_query(pix: int, gmax: float, timeout_s: float) -> Table:
    """Stars of one tile from VizieR: a cone around the tile, cut to its ``source_id`` range."""
    from robo43.photometry.gaia_zp import _default_gaia_vizier_query

    ra, dec, radius = _tile_cone(pix)
    table = _default_gaia_vizier_query(ra, dec, radius, gmax=gmax, timeout_s=timeout_s)
    if len(table) == 0:
        return table
    ids = np.asarray(table["source_id"], dtype=np.int64)
    return table[tile_of(ids) == pix]


_TILE_SERVICES: dict[str, TileQuery] = {"esa": _esa_tile_query, "vizier": _vizier_tile_query}


def _default_tile_query(catalog: str) -> TileQuery:
    """The configured service first, the other one on any failure."""
    order = [catalog, *[name for name in _TILE_SERVICES if name != catalog]]

    def query(pix: int, gmax: float, timeout_s: float) -> Table:
        last: Exception | None = None
        for name in order:
            try:
                table = _TILE_SERVICES[name](pix, gmax, timeout_s)
            except Exception as exc:
                logger.warning("Gaia tile %d via %r failed (%s)", pix, name, exc)
                last = exc
                continue
            table.meta["SERVICE"] = name
            return table
        assert last is not None
        raise last

    return query


def _default_xp_query(source_ids: list[int]) -> Any:
    from robo43.photometry.gaia_zp import _download_xp_continuous

    return _download_xp_continuous(source_ids)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Exclusive lock on ``<path>.lock`` (blocks until free)."""
    lock = path.with_name(f"{path.name}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write_atomic(table: Table, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    table.write(tmp, format="fits", overwrite=True)
    tmp.replace(path)


def _read(path: Path) -> Table | None:
    if not path.exists():
        return None
    try:
        return Table.read(path)
    except Exception as exc:
        logger.warning("unreadable Gaia cache tile %s (%s); fetching it again", path, exc)
        return None


def _to_float_array(value: Any) -> np.ndarray:
    """An XP array column value (array, list or the archive's ``"(1.0, 2.0)"`` text)."""
    if isinstance(value, str):
        text = value.strip().strip("()[]")
        if not text:
            return np.zeros(0)
        return np.array([float(v) for v in re.split(r"[,\s]+", text) if v], dtype=np.float64)
    return np.asarray(value, dtype=np.float64).ravel()


def _xp_rows_to_table(df: Any, requested: Iterable[int]) -> Table:
    """One row per requested id: the spectrum where ``df`` has it, else ``HAS_XP`` false."""
    got = {int(s): i for i, s in enumerate(np.asarray(df["source_id"], dtype=np.int64))}
    ids = sorted({int(s) for s in requested})
    arrays = {name: [_to_float_array(v) for v in df[name]] for name in XP_ARRAY_COLUMNS}
    # Per column a fixed width: DR3's, or the longest array if one is longer.
    widths = {
        name: max([_XP_DR3_WIDTH[name], *(a.size for a in arrays[name])])
        for name in XP_ARRAY_COLUMNS
    }
    out = Table()
    out["source_id"] = np.asarray(ids, dtype=np.int64)
    out["HAS_XP"] = np.array([s in got for s in ids])
    for name in XP_SCALAR_COLUMNS:
        values = np.asarray(df[name], dtype=np.float64) if len(df) else np.zeros(0)
        out[name] = np.array([values[got[s]] if s in got else np.nan for s in ids])
    for name in XP_ARRAY_COLUMNS:
        column = np.full((len(ids), widths[name]), np.nan, dtype=_XP_ARRAY_DTYPES[name])
        for row, s in enumerate(ids):
            if s in got:
                a = arrays[name][got[s]]
                column[row, : a.size] = a
        out[name] = column
    return out


def _xp_table_to_frame(table: Table) -> Any:
    """Stored XP rows (``HAS_XP`` only) back into the archive's DataFrame shape."""
    import pandas as pd

    rows = table[np.asarray(table["HAS_XP"], dtype=bool)]
    data: dict[str, Any] = {"source_id": np.asarray(rows["source_id"], dtype=np.int64)}
    ints = {
        "solution_id", "bp_basis_function_id", "rp_basis_function_id",
        "bp_degrees_of_freedom", "rp_degrees_of_freedom", "bp_n_parameters",
        "rp_n_parameters", "bp_n_measurements", "rp_n_measurements",
        "bp_n_rejected_measurements", "rp_n_rejected_measurements",
        "bp_n_relevant_bases", "rp_n_relevant_bases",
    }
    for name in XP_SCALAR_COLUMNS:
        values = np.asarray(rows[name], dtype=np.float64)
        data[name] = values.astype(np.int64) if name in ints else values
    for name in XP_ARRAY_COLUMNS:
        values = np.asarray(rows[name], dtype=np.float64)
        data[name] = [v[np.isfinite(v)] for v in values]
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


@dataclass
class TileReport:
    """What :meth:`GaiaCache.ensure_tiles` did."""

    cached: int = 0
    fetched: int = 0
    failed: list[int] = field(default_factory=list)


@dataclass
class GaiaCache:
    """The persistent cache under ``root``; ``tile_query``/``xp_query`` are for tests."""

    root: Path
    catalog: str = "esa"
    timeout_s: float = 300.0
    tile_query: TileQuery | None = None
    xp_query: XpQuery | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # -- paths ----------------------------------------------------------------

    def _path(self, kind: str, pix: int) -> Path:
        return self.root / "gaia_dr3" / kind / f"hpx{LEVEL}" / f"{pix // 1000:05d}" / f"{pix}.fits"

    def star_path(self, pix: int) -> Path:
        return self._path("stars", pix)

    def xp_path(self, pix: int) -> Path:
        return self._path("xp", pix)

    # -- stars ----------------------------------------------------------------

    def _cached_tile(self, pix: int, gmax: float) -> Table | None:
        table = _read(self.star_path(pix))
        if table is None or float(table.meta.get("GMAX", -np.inf)) < gmax:
            return None
        return table

    def _tile(self, pix: int, gmax: float, *, fetch: bool) -> tuple[Table | None, bool]:
        """``(stars of the tile, fetched now)``; ``None`` when absent and not fetched."""
        table = self._cached_tile(pix, gmax)
        if table is not None or not fetch:
            return table, False
        path = self.star_path(pix)
        with _locked(path):
            table = self._cached_tile(pix, gmax)  # another worker may have fetched it
            if table is not None:
                return table, False
            query = self.tile_query or _default_tile_query(self.catalog)
            fetched = query(pix, gmax, self.timeout_s)
            table = Table(fetched, masked=False)
            for name in STAR_COLUMNS:
                if name not in table.colnames:
                    table[name] = np.full(len(table), np.nan)
            extra = ["has_xp_continuous"] if "has_xp_continuous" in table.colnames else []
            keep = [*STAR_COLUMNS, *extra]
            table = table[keep]
            table.meta.clear()
            table.meta["GMAX"] = float(gmax)
            table.meta["HPXLEVEL"] = LEVEL
            table.meta["HPXPIX"] = int(pix)
            table.meta["SERVICE"] = str(fetched.meta.get("SERVICE", "injected"))
            table.meta["FETCHED"] = datetime.now(UTC).isoformat(timespec="seconds")
            _write_atomic(table, path)
            return table, True

    def ensure_tiles(self, tiles: Iterable[int], *, gmax: float) -> TileReport:
        """Fetch every tile not yet cached at ``gmax``; a failed tile is reported, not raised."""
        report = TileReport()
        for pix in tiles:
            try:
                _, fetched = self._tile(pix, gmax, fetch=True)
            except Exception as exc:
                logger.warning("Gaia tile %d not cached: %s", pix, exc)
                report.failed.append(pix)
                continue
            if fetched:
                report.fetched += 1
            else:
                report.cached += 1
        return report

    def stars(
        self, ra_deg: float, dec_deg: float, radius_deg: float, *, gmax: float, fetch: bool = True
    ) -> Table:
        """Stars in the cone brighter than ``gmax`` (:data:`STAR_COLUMNS`), fetching missing tiles.

        Raises when a tile is neither cached nor fetchable: a partly covered field
        would calibrate on part of the frame only.
        """
        tables = []
        for pix in tiles_for_cone(ra_deg, dec_deg, radius_deg):
            table, _ = self._tile(pix, gmax, fetch=fetch)
            if table is None:
                msg = f"Gaia tile {pix} is not cached under {self.root}"
                raise LookupError(msg)
            if len(table):
                tables.append(table[list(STAR_COLUMNS)])
        if not tables:
            return Table({name: [] for name in STAR_COLUMNS})
        stars = vstack(tables, metadata_conflicts="silent")
        stars.meta.clear()
        g = np.asarray(stars["phot_g_mean_mag"], dtype=float)
        centre = SkyCoord(ra_deg * u.deg, dec_deg * u.deg)
        ra = np.asarray(stars["ra"], dtype=float)
        dec = np.asarray(stars["dec"], dtype=float)
        sep = centre.separation(SkyCoord(ra * u.deg, dec * u.deg)).deg
        return stars[np.isfinite(g) & (g < gmax) & (sep <= radius_deg)]

    # -- XP spectra -----------------------------------------------------------

    def _xp_known(self, pix: int) -> Table | None:
        return _read(self.xp_path(pix))

    def xp_spectra(
        self,
        source_ids: Iterable[int],
        *,
        fetch: bool = True,
        batch: int = 200,
        deadline: float | None = None,
    ) -> Any:
        """XP continuous spectra (the archive's DataFrame shape) of the ids that have one
        (``None`` when none has); see :meth:`xp_lookup`."""
        return self.xp_lookup(source_ids, fetch=fetch, batch=batch, deadline=deadline)[0]

    def xp_lookup(
        self,
        source_ids: Iterable[int],
        *,
        fetch: bool = True,
        batch: int = 200,
        deadline: float | None = None,
        frame: bool = True,
    ) -> tuple[Any, set[int]]:
        """``(spectra, answered)``: the XP spectra of the ids that have one (``None`` when
        none has, or with ``frame`` false) and the ids the cache has an answer for,
        spectrum or ``HAS_XP`` false.

        Ids not yet in the cache are fetched in batches of ``batch``, brightest-first
        order kept as given, until ``deadline`` (``time.monotonic()``) passes; every
        finished batch is stored at once, so an interrupted fill resumes where it
        stopped.  Ids without a stored answer are left out of the result.
        """
        wanted = [int(s) for s in source_ids]
        by_tile: dict[int, list[int]] = {}
        for s in wanted:
            by_tile.setdefault(int(tile_of(s)), []).append(s)
        known: dict[int, Table] = {}
        missing: list[int] = []
        for pix, ids in by_tile.items():
            table = self._xp_known(pix)
            have = set() if table is None else {int(v) for v in table["source_id"]}
            if table is not None:
                known[pix] = table
            missing.extend(s for s in ids if s not in have)
        if fetch and missing:
            order = {s: i for i, s in enumerate(wanted)}
            missing.sort(key=order.__getitem__)
            for start in range(0, len(missing), max(1, batch)):
                if deadline is not None and time.monotonic() > deadline:
                    logger.info(
                        "Gaia XP fill stopped at its deadline; %d spectra left to fetch",
                        len(missing) - start,
                    )
                    break
                chunk = missing[start : start + batch]
                try:
                    df = (self.xp_query or _default_xp_query)(chunk)
                except ValueError as exc:
                    # No spectrum for any of them: record that, it is an answer.
                    if "no XP continuous spectra" not in str(exc):
                        logger.warning("Gaia XP batch failed (%s); stopping the fill", exc)
                        break
                    df = None
                except Exception as exc:
                    logger.warning("Gaia XP batch failed (%s); stopping the fill", exc)
                    break
                self._store_xp(df, chunk)
            for pix in by_tile:
                table = self._xp_known(pix)
                if table is not None:
                    known[pix] = table
        if not known:
            return None, set()
        if not frame:
            wanted_arr = np.asarray(wanted, dtype=np.int64)
            answered = set()
            for table in known.values():
                sid = np.asarray(table["source_id"], dtype=np.int64)
                answered.update(int(v) for v in sid[np.isin(sid, wanted_arr)])
            return None, answered
        stored = vstack(_same_widths(list(known.values())), metadata_conflicts="silent")
        stored = stored[np.isin(np.asarray(stored["source_id"], dtype=np.int64), wanted)]
        answered = {int(v) for v in stored["source_id"]}
        if len(stored) == 0 or not np.any(stored["HAS_XP"]):
            return None, answered
        return _xp_table_to_frame(stored), answered

    def _store_xp(self, df: Any, requested: list[int]) -> None:
        import pandas as pd

        frame = df if df is not None else pd.DataFrame(
            {name: [] for name in ("source_id", *XP_SCALAR_COLUMNS, *XP_ARRAY_COLUMNS)}
        )
        new = _xp_rows_to_table(frame, requested)
        tiles = tile_of(np.asarray(new["source_id"], dtype=np.int64))
        for pix in np.unique(tiles):
            part = new[tiles == pix]
            path = self.xp_path(int(pix))
            with _locked(path):
                old = _read(path)
                if old is not None:
                    part = _merge_xp(old, part)
                part.meta["HPXLEVEL"] = LEVEL
                part.meta["HPXPIX"] = int(pix)
                part.meta["UPDATED"] = datetime.now(UTC).isoformat(timespec="seconds")
                _write_atomic(part, path)

    def xp_candidates(self, tiles: Iterable[int], *, gmax: float) -> list[int]:
        """Ids of the cached stars of ``tiles`` that may have an XP spectrum and none stored,
        brightest first (``has_xp_continuous`` where known, else ``G <`` :data:`XP_GMAX`)."""
        ids: list[np.ndarray] = []
        mags: list[np.ndarray] = []
        for pix in tiles:
            table = self._cached_tile(pix, gmax)
            if table is None or len(table) == 0:
                continue
            g = np.asarray(table["phot_g_mean_mag"], dtype=float)
            ok = np.isfinite(g) & (g < XP_GMAX)
            if "has_xp_continuous" in table.colnames:
                ok &= np.asarray(table["has_xp_continuous"], dtype=bool)
            known = self._xp_known(pix)
            sid = np.asarray(table["source_id"], dtype=np.int64)
            if known is not None:
                ok &= ~np.isin(sid, np.asarray(known["source_id"], dtype=np.int64))
            ids.append(sid[ok])
            mags.append(g[ok])
        if not ids:
            return []
        sid = np.concatenate(ids)
        order = np.argsort(np.concatenate(mags), kind="stable")
        return [int(s) for s in sid[order]]


def _same_widths(tables: list[Table]) -> list[Table]:
    """The XP tables with every array column NaN-padded to the widest of them."""
    for name in XP_ARRAY_COLUMNS:
        width = max(t[name].shape[1] for t in tables)
        for t in tables:
            w = t[name].shape[1]
            if w < width:
                pad = np.full((len(t), width), np.nan, dtype=_XP_ARRAY_DTYPES[name])
                pad[:, :w] = np.asarray(t[name])
                t.replace_column(name, pad)
    return tables


def _merge_xp(old: Table, new: Table) -> Table:
    """``old`` plus the rows of ``new`` for ids ``old`` lacks (array widths reconciled)."""
    new = new[~np.isin(np.asarray(new["source_id"]), np.asarray(old["source_id"]))]
    if len(new) == 0:
        return old
    merged = vstack(_same_widths([old, new]), metadata_conflicts="silent")
    merged.sort("source_id")
    return merged


def read_star_tile_header(path: Path) -> fits.Header:
    """Header of a cached star tile (``GMAX``, ``SERVICE``, ``FETCHED``)."""
    return fits.getheader(path, 1)
