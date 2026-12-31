"""Staged delivery of a night to the archive (``docs/CONTRACT_lnapgdb.md`` section 6).

With ``delivery.archive_root`` set, the stages work in ``<staging_root>/<instrument>/<night>``
and :func:`deliver_night` moves the finished night to ``<archive_root>/<instrument>/<night>``:
``_proc.fits`` fz-compressed, everything else uncompressed, every file read back and verified
before its staging copy is deleted.  Each delivered product gets two PNG stamps beside it
(:mod:`robo43.products.stamps`), which share its fate when it is replaced.  A replaced version
that belongs to a release (``processed_pinned``, read from lnapgdb's database) is moved to
``<night>/superseded/<uuid>/`` instead of being deleted, and so is every replaced version when
that view cannot be read.  The settings and the instrument profile used are kept under
``<archive_root>/configs`` and ``<archive_root>/profiles`` and are never deleted.  Only
committed code that is on ``origin`` delivers, and the delivered version is tagged; the tag is
written into the delivered products, catalogues and sequences as ``PIPETAG``.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits
from astropy.io.fits.hdu.compressed import DITHER_SEED_CHECKSUM, SUBTRACTIVE_DITHER_2

import robo43
from robo43.calib.seal import (
    fixed_gzip_time,
    plain_header,
    seal,
    stamp_checksums,
    unseal,
    working_name,
)
from robo43.config import AstrometrySettings
from robo43.exceptions import ConfigError, DeliveryError, DeliveryRefused
from robo43.instruments.profile import resolve_profile
from robo43.products.manifest import (
    MANIFEST_ARCHIVE,
    MANIFEST_NAME,
    SEQUENCE_CARDS,
    archive_manifest,
    write_manifest,
)
from robo43.products.stamps import stamp_paths, stamp_uuid, write_stamps
from robo43.products.versioning import SUPERSEDED_DIR, new_uuid
from robo43.provenance import sha256_file

if TYPE_CHECKING:
    from robo43.config import Settings

__all__ = [
    "QUANTIZE_LEVEL",
    "SCIENCE_STAGES",
    "code_problems",
    "compress_product",
    "config_snapshot",
    "deliver_night",
    "delivery_enabled",
    "guard_stage_paths",
    "polarimetry_snapshot",
    "restore_masters",
    "seal_masters",
    "tag_release",
    "verify_checksums",
    "verify_compressed",
]

logger = logging.getLogger(__name__)

#: The stages after which a night is complete and can be delivered.
SCIENCE_STAGES: tuple[str, ...] = ("photometry", "polarimetry")
#: fpack's ``q``: the quantisation step of a float tile is its noise / ``QUANTIZE_LEVEL``.
QUANTIZE_LEVEL = 16
TAG_PREFIX = "deliver/"
#: Fixed card comments (astropy writes the time), so equal input gives equal bytes.
_STATUS_TABLES = (
    "proc_status.csv",
    "astrometry_status.csv",
    "photometry_status.csv",
    "polarimetry_status.csv",
)


def delivery_enabled(settings: Settings) -> bool:
    return settings.delivery.archive_root is not None


def _resolved(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.realpath(path))


def _inside(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    return _resolved(path).is_relative_to(_resolved(root))


def guard_stage_paths(
    settings: Settings,
    *,
    reads: Iterable[str | os.PathLike[str]] = (),
    in_place: Iterable[str | os.PathLike[str]] = (),
) -> None:
    """With delivery on, keep a stage out of the archive and in-place changes in staging."""
    if not delivery_enabled(settings):
        return
    modified = list(in_place)
    for path in (*reads, *modified):
        if _inside(path, settings.delivery.archive_root):
            msg = (
                f"{path} is under delivery.archive_root: delivered files are final, a re-run "
                "starts from the raw frame in staging"
            )
            raise ConfigError(msg)
    for path in modified:
        if not _inside(path, settings.delivery.staging_root):
            msg = (
                f"{path}: with delivery.archive_root set, files are changed in place only under "
                f"delivery.staging_root ({settings.delivery.staging_root})"
            )
            raise ConfigError(msg)


def seal_masters(settings: Settings, calibdir: str | os.PathLike[str]) -> None:
    """With delivery on, give every master of a staging ``calibdir`` its archive form."""
    if delivery_enabled(settings) and _inside(calibdir, settings.delivery.staging_root):
        for path in sorted(Path(calibdir).glob("*.fits")):
            seal(path)


def restore_masters(settings: Settings, calibdir: str | os.PathLike[str]) -> list[Path]:
    """Bring the masters of the night's last delivery back into its staging ``calib/``.

    Cleaning staging removed them; without this a re-run builds them again (same pixels, new
    ``PRODUUID``) and every delivery archives another full set.  The archived fz file is copied
    byte for byte and unpacked beside it, so products name it again.  Existing files stay.

    Masters named in ``delivery.rebuild_masters`` (queued for reprocessing) are not brought
    back, so the reduction builds them again; with a dark among them no dark is, since the
    reduction builds the darks only as a set.
    """
    if not (delivery_enabled(settings) and settings.delivery.reuse_masters):
        return []
    calibdir = _resolved(calibdir)
    night_dir = calibdir.parent
    staging = _resolved(settings.delivery.staging_root)
    if calibdir.name != "calib" or night_dir.parent.parent != staging:
        return []
    target = _resolved(settings.delivery.archive_root) / night_dir.parent.name / night_dir.name
    try:
        entries = json.loads((target / MANIFEST_NAME).read_text())["masters"]
    except FileNotFoundError:
        return []
    rebuild = {uid.lower() for uid in settings.delivery.rebuild_masters}
    queued = [e for e in entries if str(e.get("uuid")).lower() in rebuild]
    if any(e["cal_type"].startswith("dark") for e in queued):
        queued += [e for e in entries if e["cal_type"].startswith("dark")]
    skipped = {e["path"] for e in queued}
    if skipped:
        logger.info("not restored, built again: %s", ", ".join(sorted(skipped)))
    listed = [(Path(e["path"]), e["sha256"]) for e in entries if e["path"] not in skipped]
    # The cold-pixel maps are delivered but not listed, and a rebuilt mask needs them all:
    # take the newest version of each.
    coldpix = (target / "calib").rglob("coldpix_*.fits.fz")
    newest = {
        path.with_name(working_name(path.name)): path
        for path in sorted(coldpix, key=lambda p: p.stat().st_mtime_ns)
    }
    listed += [(path, None) for path in newest.values()]
    restored = []
    # mask.fits last: the reduction rebuilds a mask older than its cold-pixel files.
    for source, sha in sorted(listed, key=lambda item: item[0].name.startswith("mask")):
        relative = source.relative_to(target)
        dest = night_dir / relative.with_name(working_name(relative.name))
        if dest.exists():
            continue
        if not source.is_file() or (sha and sha256_file(source) != sha):
            logger.warning("archived master %s is missing or changed; it will be rebuilt", source)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        sealed = night_dir / relative
        partial = sealed.with_name(f".{sealed.name}.partial")
        shutil.copyfile(source, partial)
        partial.replace(sealed)
        restored.append(unseal(sealed, dest))
    if restored:
        logger.info("restored %d delivered master(s) to %s", len(restored), calibdir)
    return restored


# --------------------------------------------------------------------------- frozen code


def _repository() -> Path:
    return Path(robo43.__file__).resolve().parents[2]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
    try:
        return subprocess.run(
            ["git", "-C", str(_repository()), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(args, 1, stdout="", stderr=str(exc))


def code_problems(product_shas: Iterable[str | None] = ()) -> list[str]:
    """Why the code that made and delivers these products is not frozen (empty: it is).

    Frozen: no uncommitted change under ``src/`` or in ``pyproject.toml``, the running commit
    is on a branch of ``origin``, and every product was made with that commit.
    """
    status = _git(*robo43.CODE_STATUS_ARGS)
    head = robo43.git_sha()
    if status.returncode != 0 or head is None:
        return [f"{_repository()} is not a git checkout"]
    problems = []
    if status.stdout.strip():
        problems.append(f"uncommitted changes in {_repository()}/src or pyproject.toml")
    contains = _git("branch", "-r", "--contains", head)
    if contains.returncode != 0 or not any(
        line.strip().startswith("origin/") for line in contains.stdout.splitlines()
    ):
        problems.append(f"commit {head} is on no branch of origin (push it first)")
    for sha in sorted({str(s) for s in product_shas}):
        if sha == "None":
            problems.append("a product has no PIPEGIT card")
        elif not (sha.startswith(head) or head.startswith(sha)):
            problems.append(
                f"products were made by {sha}, the delivering code is {head}: re-run from raw"
            )
    return problems


def tag_release(sha: str) -> str:
    """Create the annotated tag ``deliver/<sha>`` when absent and push it to ``origin``."""
    tag = f"{TAG_PREFIX}{sha}"
    commands: list[tuple[str, ...]] = [("push", "origin", f"refs/tags/{tag}")]
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        commands.insert(0, ("tag", "-a", tag, "-m", f"robo43 delivery code {sha}", sha))
    for command in commands:
        done = _git(*command)
        if done.returncode != 0:
            msg = f"git {' '.join(command[:2])} of {tag} failed: {done.stderr.strip()}"
            raise DeliveryError(msg)
    return tag


# --------------------------------------------------------------------------- snapshots


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Mapping):
        items = ", ".join(
            f"{_toml_value(str(k))} = {_toml_value(v)}"
            for k, v in sorted(value.items())
            if v is not None
        )
        return f"{{{items}}}"
    return f"[{', '.join(_toml_value(v) for v in value)}]"


def _toml(sections: Mapping[str, Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for name in sorted(sections):
        lines.append(f"[{name}]")
        lines += [
            f"{key} = {_toml_value(value)}"
            for key, value in sorted(sections[name].items())
            if value is not None
        ]
        lines.append("")
    return "\n".join(lines)


def config_snapshot(settings: Settings) -> str:
    """The resolved settings behind ``PIPECFG``, as a ``--config`` file.

    Exactly what :meth:`~robo43.config.Settings.config_hash` hashes, so equal ``PIPECFG`` gives
    equal content.  ``astrometry.rms_max_arcsec`` is left out when nothing set it: written, it
    would win over the instrument profile's value on re-use.
    """
    payload = settings.hashed_payload()
    if (
        "astrometry.rms_max_arcsec" not in settings.explicit
        and settings.astrometry.rms_max_arcsec == AstrometrySettings().rms_max_arcsec
    ):
        del payload["astrometry"]["rms_max_arcsec"]
    return _toml(payload)


def polarimetry_snapshot(settings: Settings) -> str:
    """The ``[polarimetry]`` settings behind ``POLCFG`` (with ``PIPECFG``'s own snapshot)."""
    return _toml({"polarimetry": settings.polarimetry_payload()})


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            msg = f"{path} exists with different content; it is never overwritten"
            raise DeliveryError(msg)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_bytes(data)
    staged.replace(path)


# --------------------------------------------------------------------------- FITS


def verify_checksums(path: Path) -> int:
    """Check ``CHECKSUM`` and ``DATASUM`` of every HDU of ``path``; return the HDU count."""
    with fits.open(path, disable_image_compression=True) as hdul:
        for index, hdu in enumerate(hdul):
            if hdu.verify_datasum() != 1 or hdu.verify_checksum() != 1:
                msg = f"{path}: checksum of HDU {index} is missing or wrong"
                raise DeliveryError(msg)
        return len(hdul)


def _apply(header: fits.Header, cards: Mapping[str, Any]) -> None:
    """Set the cards of ``cards``; a ``None`` value removes one."""
    for key, value in cards.items():
        if value is None:
            header.remove(key, ignore_missing=True)
        else:
            header[key] = value


def _is_image(hdu: Any) -> bool:
    return isinstance(hdu, fits.PrimaryHDU | fits.ImageHDU) and hdu.data is not None


def compress_product(source: Path, target: Path, cards: Mapping[str, Any] | None = None) -> None:
    """Write the ``_proc.fits`` at ``source`` as the fz-compressed ``target``.

    Float images are RICE_1 quantised (``q = 16``, ``SUBTRACTIVE_DITHER_2``: zeros stay exact,
    dither seeded from the pixels), integer images are RICE_1 lossless, tables are unchanged.
    ``cards`` go into the first (science) header.
    """
    with fits.open(source) as hdul:
        out: list[Any] = [fits.PrimaryHDU()]
        for index, hdu in enumerate(hdul):
            header = plain_header(hdu)
            if index == 0:
                _apply(header, cards or {})
            if not _is_image(hdu):
                out.append(type(hdu)(data=hdu.data, header=header))
                continue
            options: dict[str, Any] = {"compression_type": "RICE_1"}
            if hdu.data.dtype.kind == "f":
                options.update(
                    quantize_level=QUANTIZE_LEVEL,
                    quantize_method=SUBTRACTIVE_DITHER_2,
                    dither_seed=DITHER_SEED_CHECKSUM,
                )
            if "EXTNAME" in header:
                options["name"] = header["EXTNAME"]
            out.append(fits.CompImageHDU(data=hdu.data, header=header, **options))
        with fixed_gzip_time():
            fits.HDUList(out).writeto(target, overwrite=True, checksum=False)
    stamp_checksums(target)


def _same_table(source: Any, target: Any, where: str, skip: Sequence[str] = ()) -> None:
    if source.columns.names != target.columns.names or len(source.data) != len(target.data):
        msg = f"{where}: the table changed"
        raise DeliveryError(msg)
    for name in source.columns.names:
        if name in skip:
            continue
        a, b = np.asarray(source.data[name]), np.asarray(target.data[name])
        if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            msg = f"{where}: column {name} changed"
            raise DeliveryError(msg)


def _tile_steps(raw: Any, n_rows: int) -> np.ndarray:
    """The quantisation step of every row tile (0: the tile is stored losslessly)."""
    if int(raw.header.get("ZTILE2", 1)) != 1:
        msg = "compressed tiles are not image rows"
        raise DeliveryError(msg)
    if "ZSCALE" in raw.columns.names:
        return np.abs(np.asarray(raw.data["ZSCALE"], dtype=np.float64))
    return np.full(n_rows, abs(float(raw.header.get("ZSCALE", 0.0))))


def _same_image(a: np.ndarray, b: np.ndarray, steps: np.ndarray | None, where: str) -> None:
    """``b`` equals ``a``: exactly, or within each row's quantisation step."""
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        msg = f"{where}: shape or type changed"
        raise DeliveryError(msg)
    if steps is None:
        if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            msg = f"{where}: pixels changed in a lossless extension"
            raise DeliveryError(msg)
        return
    for first in range(0, a.shape[0], 512):
        x = np.asarray(a[first : first + 512], dtype=np.float64)
        y = np.asarray(b[first : first + 512], dtype=np.float64)
        finite = np.isfinite(x)
        with np.errstate(invalid="ignore"):
            outside = finite & ~(np.abs(y - x) <= steps[first : first + 512, None])
        if (
            outside.any()
            or not np.array_equal(x[~finite], y[~finite], equal_nan=True)
            or np.any(y[x == 0] != 0)
        ):
            msg = f"{where}: decompressed pixels differ by more than the quantisation step"
            raise DeliveryError(msg)


def verify_compressed(source: Path, target: Path) -> None:
    """``target`` reads back as ``source``: checksums, pixels within the step, tables equal."""
    verify_checksums(target)
    with (
        fits.open(source) as original,
        fits.open(target) as packed,
        fits.open(target, disable_image_compression=True) as raw,
    ):
        if len(packed) != len(original) + 1:
            msg = f"{target}: HDU count differs from {source}"
            raise DeliveryError(msg)
        for index, hdu in enumerate(original, start=1):
            where = f"{target}[{index}]"
            if not _is_image(hdu):
                _same_table(hdu, packed[index], where)
                continue
            steps = None
            if hdu.data.dtype.kind == "f":
                steps = _tile_steps(raw[index], hdu.data.shape[0])
            _same_image(hdu.data, packed[index].data, steps, where)


def _repoint(hdu: Any, paths: Mapping[str, str]) -> Any:
    """``POLFRAME`` with ``product_path`` naming the delivered files."""
    columns = []
    for column in hdu.columns:
        if column.name == "product_path":
            values = [paths.get(str(v), str(v)) for v in hdu.data["product_path"]]
            width = max([1, *map(len, values)])
            column = fits.Column(name=column.name, format=f"{width}A", array=np.array(values))
        columns.append(column)
    return fits.BinTableHDU.from_columns(columns, header=hdu.header, name=hdu.name)


def _copy_tables(
    source: Path, target: Path, cards: Mapping[str, Any], paths: Mapping[str, str]
) -> None:
    """Copy a catalogue or sequence product uncompressed, with fresh checksums."""
    with fits.open(source) as hdul:
        out = []
        for index, hdu in enumerate(hdul):
            header = plain_header(hdu)
            if index == 0:
                _apply(header, cards)
            hdu.header = header
            out.append(_repoint(hdu, paths) if hdu.name == "POLFRAME" else hdu)
        fits.HDUList(out).writeto(target, overwrite=True, checksum=False)
    stamp_checksums(target)


def _verify_tables(source: Path, target: Path) -> None:
    verify_checksums(target)
    with fits.open(source) as original, fits.open(target) as copy:
        if len(original) != len(copy):
            msg = f"{target}: HDU count differs from {source}"
            raise DeliveryError(msg)
        for index, hdu in enumerate(original):
            if isinstance(hdu, fits.BinTableHDU):
                skip = ("product_path",) if hdu.name == "POLFRAME" else ()
                _same_table(hdu, copy[index], f"{target}[{index}]", skip)


def _header(path: Path) -> fits.Header:
    """The identity header: ``SCI`` (also in a compressed product), else the primary."""
    with fits.open(path) as hdul:
        return hdul["SCI" if "SCI" in hdul else 0].header.copy()


def _value(header: fits.Header, key: str) -> str | None:
    value = str(header.get(key, "")).strip()
    return value or None


def _safe_header(path: Path) -> fits.Header | None:
    """:func:`_header`, or None for a damaged file: a reprocessing has to replace such files."""
    try:
        return _header(path)
    except Exception as exc:
        logger.warning("cannot read %s: %s", path, exc)
        return None


def _uuid_at(path: Path, card: str, previous: Sequence[Mapping[str, Any]]) -> str | None:
    """The ``card`` of the archived ``path``; for a damaged file, as the last manifest had it."""
    header = _safe_header(path)
    if header is not None:
        return _value(header, card)
    for manifest in previous:
        entries = [e for f in manifest["frames"] for e in (f["product"], f["catalog"])]
        for entry in [*entries, *manifest["sequences"]]:
            if entry and entry.get("path") == str(path):
                return entry["uuid"]
    return None


def _calibrated(catalog: Path) -> bool:
    """The catalogue has a zero point."""
    with fits.open(catalog) as hdul:
        return any(
            "ZP" in hdu.header and str(hdu.header.get("ZPMETH", "")).strip().lower() != "none"
            for hdu in hdul
        )


def _losses(old: Path, old_cat: Path, new: fits.Header, new_cat: Path | None) -> list[str]:
    """What the delivered product ``old`` and its catalogue have that the new version lacks."""
    lost = []
    header = _safe_header(old)  # a damaged file has nothing that could be lost
    if header is not None and header.get("ASTRSOLV") is True and new.get("ASTRSOLV") is not True:
        lost.append("astrometric solution")
    if old_cat.is_file() and _safe_header(old_cat) is not None:
        if new_cat is None:
            lost.append("catalogue")
        if _calibrated(old_cat) and (new_cat is None or not _calibrated(new_cat)):
            lost.append("zero point")
    return lost


# --------------------------------------------------------------------------- the plan


@dataclass
class _Item:
    """One file going to the archive."""

    kind: str  # product | catalog | sequence | master
    source: Path
    final: Path
    sha256: str | None  # of the staged file, as the staging manifest lists it
    uuid: str | None = None
    cards: dict[str, Any] = field(default_factory=dict)
    done: bool = False  # already in the archive (an interrupted delivery)

    @property
    def partial(self) -> Path:
        return self.final.with_name(f".{self.final.name}.partial")


def _check_source(item: _Item) -> None:
    """The staged file is the one the manifest describes, or is already delivered."""
    if item.source.is_file():
        if item.sha256 and sha256_file(item.source) != item.sha256:
            msg = f"{item.source} changed since the manifest: run 'robo43 manifest' first"
            raise DeliveryError(msg)
        return
    card = "CATUUID" if item.kind == "catalog" else "PRODUUID"
    if not (item.final.is_file() and _value(_header(item.final), card) == item.uuid):
        msg = f"{item.source} is missing from staging"
        raise DeliveryError(msg)
    item.done = True


def _superseded(
    uid: str,
    path: str | os.PathLike[str],
    kind: str,
    by: str | None,
    sha256: str | None,
    file_state: str = "deleted",
) -> dict[str, Any]:
    """One old version this delivery replaces (contract section 2).

    ``file_state`` says what became of its file: ``deleted``, ``kept`` (masters) or, set by
    :func:`_mark_moved`, ``superseded`` (moved, with ``moved_to``).
    """
    return {
        "uuid": uid,
        "kind": kind,
        "path": str(path),
        "sha256": sha256,
        "superseded_by": by,
        "file_state": file_state,
    }


def _previous_manifests(target: Path) -> list[dict[str, Any]]:
    """Every manifest already in the archive night, newest first."""
    paths = [target / MANIFEST_NAME, *sorted((target / MANIFEST_ARCHIVE).glob("*.json"))]
    found = [json.loads(p.read_text()) for p in paths if p.is_file()]
    return sorted(found, key=lambda m: m.get("created_utc", ""), reverse=True)


def _old_sha(
    path: Path, uid: str, card: str, previous: Sequence[Mapping[str, Any]]
) -> str | None:
    """sha256 of the version ``uid`` that is, or (interrupted delivery) was, at ``path``."""
    header = _safe_header(path) if path.is_file() else None
    if header is not None and _value(header, card) == uid:
        return sha256_file(path)
    for manifest in previous:
        entries = [e for f in manifest["frames"] for e in (f["product"], f["catalog"])]
        for entry in [*entries, *manifest["sequences"]]:
            if entry and entry.get("uuid") == uid:
                return entry["sha256"]
    return None


def _old_catalog_uuid(product: str | None, previous: Sequence[Mapping[str, Any]]) -> str | None:
    """CATUUID of the catalogue delivered with the product ``product``."""
    for manifest in previous:
        for frame in manifest["frames"]:
            entry = frame["product"]
            if entry and entry["uuid"] == product and frame["catalog"]:
                return frame["catalog"]["uuid"]
    return None


def _replaced_masters(
    entries: Sequence[Mapping[str, Any]], previous: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Delivered masters whose place another version takes; their files stay."""

    def place(path: str) -> Path:
        return Path(path).parent / working_name(Path(path).name)

    was: dict[Path, Mapping[str, Any]] = {}
    for manifest in previous:
        for entry in manifest["masters"]:
            was.setdefault(place(entry["path"]), entry)
    replaced = []
    for entry in entries:
        old = was.get(place(entry["path"]))
        if old and old["sha256"] != entry["sha256"]:
            replaced.append(
                _superseded(
                    old["uuid"], old["path"], "master", entry["uuid"], old["sha256"], "kept"
                )
            )
    return replaced


# --------------------------------------------------------------------------- released files


def _release_pins(
    settings: Settings, manifests: Sequence[Mapping[str, Any]]
) -> tuple[set[str] | None, str | None]:
    """The uuids of every file of any release, or ``(None, why)`` when that cannot be known.

    Asked in every schema the night's manifests were selected from.
    """
    schemas = sorted({str(m["source_schema"]) for m in manifests if m.get("source_schema")})
    try:
        from robo43.db.query import pinned_uuids  # needs the [db] extra

        return pinned_uuids(settings, schemas or [settings.db.schema_raw]), None
    except Exception as exc:  # whatever the reason: a deletion cannot be undone
        lines = str(getattr(exc, "orig", None) or exc).strip().splitlines()
        return None, f"{type(exc).__name__}: {lines[0] if lines else ''}"


def _doomed(
    pending: Sequence[_Item], obsolete: Sequence[Path], previous: Sequence[Mapping[str, Any]]
) -> list[tuple[Path, str | None]]:
    """``(path, uuid)`` of the archived files about to be overwritten or removed."""
    found = []
    for item in pending:
        if item.kind == "master" or not item.final.is_file():
            continue
        card = "CATUUID" if item.kind == "catalog" else "PRODUUID"
        uid = _uuid_at(item.final, card, previous)
        if uid is None or uid != item.uuid:
            found.append((item.final, uid))
    found += [(p, _uuid_at(p, "CATUUID", previous)) for p in obsolete if p.is_file()]
    return found


def _old_stamp_sha(
    path: Path, name: str, uid: str, previous: Sequence[Mapping[str, Any]]
) -> str | None:
    """sha256 of the stamp ``name`` of the product version ``uid``; None when it had none."""
    if path.is_file() and stamp_uuid(path) in (uid, None):
        return sha256_file(path)
    for manifest in previous:
        for frame in manifest["frames"]:
            entry, stamps = frame["product"], frame.get("stamps")
            if entry and entry["uuid"] == uid and stamps:
                return stamps[name]["sha256"]
    return None


def _stamp_uuid_at(path: Path, previous: Sequence[Mapping[str, Any]]) -> str | None:
    """``PRODUUID`` of the archived stamp; for a damaged one, as the last manifest had it."""
    uid = stamp_uuid(path)
    if uid is not None:
        return uid
    for manifest in previous:
        for frame in manifest["frames"]:
            stamps = frame.get("stamps") or {}
            if any(isinstance(e, dict) and e["path"] == str(path) for e in stamps.values()):
                return frame["product"]["uuid"]
    return None


def _doomed_stamps(
    items: Sequence[_Item], previous: Sequence[Mapping[str, Any]]
) -> list[tuple[Path, str | None]]:
    """``(path, product uuid)`` of the archived stamps of other versions of these products."""
    found = []
    for item in items:
        if item.kind != "product":
            continue
        for path in stamp_paths(item.final).values():
            if path.is_file():
                uid = _stamp_uuid_at(path, previous)
                if uid is None or uid != item.uuid:
                    found.append((path, uid))
    return found


def _make_stamps(
    product: Path, settings: Settings
) -> tuple[dict[str, Any] | None, str | None]:
    """The stamps of the delivered ``product`` as ``(manifest record, warning)``.

    Whatever is under the stamp names goes first (what must survive is already kept), so that
    none of another version stays beside the product.  A failure never fails the delivery.
    """
    paths = stamp_paths(product).values()
    try:
        for path in paths:
            path.unlink(missing_ok=True)
        return (write_stamps(product) if settings.delivery.stamps else None), None
    except Exception as exc:  # a quick view only: the product is delivered without it
        for path in paths:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        warning = f"no stamps for {product.name}: {type(exc).__name__}: {exc}"
        logger.warning("%s", warning)
        return None, warning


def _keep(path: Path, kept: Path) -> None:
    """Give ``path`` a verified second name (else a copy) before it is replaced or removed."""
    digest = sha256_file(path)
    if not kept.is_file():
        kept.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, kept)
        except OSError:  # a file system without hard links
            partial = kept.with_name(f".{kept.name}.partial")
            try:
                shutil.copy2(path, partial)
                partial.replace(kept)
            finally:
                partial.unlink(missing_ok=True)
    if sha256_file(kept) != digest:
        msg = f"{kept} does not hold what {path} holds; nothing in the archive was replaced"
        raise DeliveryError(msg)


def _keep_released(
    settings: Settings,
    target: Path,
    doomed: Sequence[tuple[Path, str | None]],
    manifests: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Move what must survive to ``<night>/superseded/<uuid>/``; return the warnings.

    Kept: every released file, every file whose uuid cannot be told, and, when the releases
    cannot be read, every file (a deletion cannot be undone).
    """
    if not doomed:
        return []
    pinned, why = _release_pins(settings, manifests)
    warnings = []
    if pinned is None:
        warnings.append(
            f"processed_pinned could not be read ({why}): every replaced file is moved to "
            f"{SUPERSEDED_DIR}/, nothing is deleted"
        )
    for path, uid in doomed:
        if pinned is not None and uid is not None and uid.lower() not in pinned:
            continue
        if uid is None:
            warnings.append(f"{path} has no readable uuid: it is moved, not deleted")
        folder = uid or f"unknown-{sha256_file(path)[:16]}"
        _keep(path, target / SUPERSEDED_DIR / folder / path.name)
    for text in warnings:
        logger.error("%s", text)
    return warnings


def _mark_moved(entries: Iterable[dict[str, Any]], target: Path) -> None:
    """``file_state`` ``superseded`` and ``moved_to`` for the versions found moved."""
    for entry in entries:
        if entry["kind"] == "master":
            continue
        moved = target / SUPERSEDED_DIR / entry["uuid"] / Path(entry["path"]).name
        if moved.is_file():
            entry.update(file_state="superseded", sha256=sha256_file(moved), moved_to=str(moved))


def _masters(
    night_dir: Path, target: Path, entries: list[dict[str, Any]]
) -> tuple[list[_Item], dict[Path, _Item]]:
    """The fz form of every master and cold-pixel file, and which one each working file has.

    Every fz form in staging goes: one that was replaced there may be named by a product.
    """
    calib = night_dir / "calib"
    working = {_resolved(e["path"]): e["sha256"] for e in entries}
    for path in calib.rglob("*.fits"):
        working.setdefault(_resolved(path), None)
    forms = {}
    for path, sha in sorted(working.items()):
        if not path.is_file():
            msg = f"{path} is missing from staging"
            raise DeliveryError(msg)
        if sha and sha256_file(path) != sha:
            msg = f"{path} changed since the manifest: run 'robo43 manifest' first"
            raise DeliveryError(msg)
        forms[path] = seal(path)
    items = {}
    for sealed in sorted(calib.rglob("*.fits.fz")):
        final = target / sealed.relative_to(night_dir)
        digest = sha256_file(sealed)
        if final.is_file() and sha256_file(final) != digest:
            msg = f"{final} exists with other content than {sealed}"
            raise DeliveryError(msg)
        items[sealed] = _Item("master", sealed, final, digest)
    return list(items.values()), {path: items[form] for path, form in forms.items()}


class _Profiles:
    """The profile file behind every ``INSTPROF`` / ``INSTPSHA`` of the night."""

    def __init__(self, override: str | None) -> None:
        self.override = override
        self.files: dict[str, bytes] = {}

    def add(self, name: str | None, sha: str | None, product: Path) -> str:
        """The card value for ``product``; ``sha`` None takes the profile's current one."""
        if name is None:
            msg = f"{product} has no INSTPROF card"
            raise DeliveryError(msg)
        profile = resolve_profile(name=self.override or name)
        if profile.sha256 is None or profile.path is None:
            msg = f"instrument profile {name!r} has no file to keep"
            raise DeliveryError(msg)
        if sha is not None and sha != profile.sha256:
            msg = (
                f"{product} was made with another version of the {name!r} profile "
                "(INSTPSHA): re-run from raw"
            )
            raise DeliveryError(msg)
        data = profile.path.read_bytes()
        self.files[profile.sha256] = data
        return profile.sha256


def _science_done(night_dir: Path, manifest: Mapping[str, Any]) -> bool:
    if any((night_dir / f"{stage}_status.csv").is_file() for stage in SCIENCE_STAGES):
        return True
    if any(s.get("path") for s in manifest["sequences"]):
        return True
    for frame in manifest["frames"]:
        product = frame.get("product")
        if product and Path(product["path"]).is_file():
            with fits.open(product["path"]) as hdul:
                if "CATALOG" in hdul:
                    return True
    return False


def _clean_staging(
    night_dir: Path, sources: Sequence[Path], refused: dict[str, Any] | None = None
) -> None:
    """Delete what was delivered; ``refused`` is the manifest of what has to stay."""
    for source in sources:
        source.unlink(missing_ok=True)
        for old in night_dir.glob(f"{SUPERSEDED_DIR}/*/{source.name}"):
            old.unlink()
    if refused is not None:
        # The status tables stay: a later delivery of the rest needs them.
        write_manifest(night_dir, refused)
        return
    # The staging manifest names files that are gone: keep it only as history.
    archive_manifest(night_dir)
    (night_dir / MANIFEST_NAME).unlink(missing_ok=True)
    for name in _STATUS_TABLES:
        table = night_dir / name
        if table.is_file():
            table.replace(table.with_name(f"{name}.prev"))
    left = sorted(night_dir.glob("*_proc.fits"))
    if left:
        logger.warning(
            "%d product(s) left in %s were not in this delivery (first: %s): run "
            "'robo43 manifest' and 'robo43 deliver' on it",
            len(left),
            night_dir,
            left[0].name,
        )


def deliver_night(
    night_dir: str | os.PathLike[str],
    settings: Settings,
    *,
    instrument: str | None = None,
    allow_unfrozen: bool = False,
    force_replace: bool = False,
) -> Path:
    """Deliver the staged night described by ``night_dir/manifest.json``.

    Args:
        night_dir: ``<delivery.staging_root>/<instrument>/<night>``.
        settings: The settings the night was processed with (``PIPECFG`` is checked).
        instrument: ``--instrument`` of the processing run (a profile name or ``.toml`` path);
            default: each product's ``INSTPROF``.
        allow_unfrozen: Deliver although the code is not frozen (tests and development); the
            manifest says ``"frozen": false`` and no tag is made.
        force_replace: Replace a delivered product also when the new version has lost its
            catalogue, astrometric solution or zero point.

    Returns:
        The archive manifest.  Nothing in the archive changes unless every file verifies, and
        nothing leaves staging before the manifest is written.

    Raises:
        DeliveryRefused: Some or all of the night would lose a delivered calibration; it stays
            in staging.  The rest is delivered, under the exception's ``manifest``.
    """
    if not delivery_enabled(settings):
        msg = "delivery.archive_root is not set"
        raise ConfigError(msg)
    night_dir = _resolved(night_dir)
    staging = _resolved(settings.delivery.staging_root)
    if night_dir.parent.parent != staging:
        msg = f"{night_dir} is not <delivery.staging_root>/<instrument>/<night> ({staging})"
        raise ConfigError(msg)
    night = night_dir.name
    root = _resolved(settings.delivery.archive_root)
    target = root / night_dir.parent.name / night
    try:
        manifest = json.loads((night_dir / MANIFEST_NAME).read_text())
    except (OSError, ValueError) as exc:
        msg = f"no staging manifest in {night_dir} (db run or 'robo43 manifest' writes it): {exc}"
        raise DeliveryError(msg) from exc
    if not _science_done(night_dir, manifest):
        msg = f"{night_dir}: neither photometry nor polarimetry has run; nothing to deliver yet"
        raise DeliveryError(msg)

    staged = copy.deepcopy(manifest)
    previous = _previous_manifests(target)
    refused: list[dict[str, Any]] = []
    kept: set[Path] = set()  # staged products that are refused
    profiles = _Profiles(instrument)
    pipecfg = settings.config_hash()
    polcfg = settings.polarimetry_config_hash()
    items, masters = _masters(night_dir, target, manifest["masters"])
    master_shas = {item.sha256 for item in items}
    superseded: list[dict[str, Any]] = []
    obsolete: list[Path] = []  # archived catalogues without a successor
    dropped: list[Path] = []  # staged files that are never delivered
    pipegits: set[str | None] = set()
    frame_items: list[tuple[dict[str, Any], _Item | None, _Item | None, str | None]] = []
    sequence_items: list[tuple[dict[str, Any], _Item, str | None]] = []
    paths: dict[str, str] = {}

    def check_config(header: fits.Header, path: Path) -> None:
        pipegits.add(_value(header, "PIPEGIT"))
        if _value(header, "PIPECFG") != pipecfg:
            msg = (
                f"{path} has PIPECFG {_value(header, 'PIPECFG')}, the settings give {pipecfg}: "
                "deliver with the configuration it was processed with"
            )
            raise DeliveryError(msg)

    # -- frames: the product and its catalogue
    from robo43.cli.reduce import proc_filename  # the CLI module imports this one

    for frame in manifest["frames"]:
        entry = frame["product"]
        if entry is None:
            old = target / f"{proc_filename(frame['rawpath'])}.fz"
            current = _uuid_at(old, "PRODUUID", previous) if old.is_file() else None
            frame["current_product_uuid"] = current
            continue
        source = _resolved(entry["path"])
        final = target / f"{source.name}.fz"
        item = _Item("product", source, final, entry["sha256"], entry["uuid"])
        _check_source(item)
        header = _header(final if item.done else source)
        check_config(header, source)
        sha = _value(header, "INSTPSHA")
        if sha is None:
            msg = f"{source} has no INSTPSHA card: reduce it again"
            raise DeliveryError(msg)
        # PRODSUPR of a delivered product names the archived version it replaces.
        replaced = None
        if final.is_file():
            replaced = _uuid_at(final, "PRODUUID", previous)
            if replaced == item.uuid:
                replaced = _value(_header(final), "PRODSUPR")
        name = source.name.removesuffix("_proc.fits") + "_cat.fits"
        old_cat = target / name
        old_uuid = _uuid_at(old_cat, "CATUUID", previous) if old_cat.is_file() else None
        catalog = None
        if frame["catalog"] is not None:
            cat = frame["catalog"]
            catalog = _Item(
                "catalog", _resolved(cat["path"]), old_cat, cat["sha256"], cat["uuid"]
            )
            _check_source(catalog)
        if not item.done and final.is_file() and _uuid_at(final, "PRODUUID", previous) != item.uuid:
            new_cat = None if catalog is None else catalog.source
            lost = _losses(final, old_cat, header, new_cat)
            if lost and not force_replace:
                refused.append(
                    {
                        "rawfile": frame["rawfile"],
                        "rawpath": frame["rawpath"],
                        "current_product_uuid": replaced,
                        "lost": lost,
                        "staged": str(source),
                    }
                )
                kept.add(source)
                continue
            if lost:
                logger.warning("replacing %s although it loses the %s", final, ", ".join(lost))
        profiles.add(_value(header, "INSTPROF"), sha, source)
        for prefix in ("BIAS", "DARK", "FLAT", "MASK"):
            named = _value(header, f"{prefix}SHA")
            if named not in (None, "NONE") and named not in master_shas:
                msg = f"{source}: no master in staging is its {prefix}SHA; reduce it again"
                raise DeliveryError(msg)
        item.cards["PRODSUPR"] = replaced
        if replaced:
            sha_was = _old_sha(final, replaced, "PRODUUID", previous)
            superseded.append(_superseded(replaced, final, "product", item.uuid, sha_was))
            for name, path in stamp_paths(final).items():
                sha_was = _old_stamp_sha(path, name, replaced, previous)
                if sha_was:
                    superseded.append(_superseded(replaced, path, "stamp", item.uuid, sha_was))
        items.append(item)
        if catalog is not None:
            items.append(catalog)
            if old_uuid == catalog.uuid:  # renamed already, by an interrupted delivery
                old_uuid = _old_catalog_uuid(replaced, previous)
            if old_uuid and old_uuid != catalog.uuid:
                sha_was = _old_sha(old_cat, old_uuid, "CATUUID", previous)
                superseded.append(
                    _superseded(old_uuid, old_cat, "catalog", catalog.uuid, sha_was)
                )
        elif old_uuid and (
            (old_primary := _safe_header(old_cat)) is None
            or _value(old_primary, "PARNUUID") != item.uuid
        ):
            obsolete.append(old_cat)
            sha_was = _old_sha(old_cat, old_uuid, "CATUUID", previous)
            superseded.append(_superseded(old_uuid, old_cat, "catalog", None, sha_was))
        frame_items.append((frame, item, catalog, sha))
    refused_names = {r["rawpath"] for r in refused}
    manifest["frames"] = [f for f in manifest["frames"] if f["rawpath"] not in refused_names]

    # -- polarimetry sequences
    for sequence in manifest["sequences"]:
        if sequence["path"] is None:
            continue
        source = _resolved(sequence["path"])
        final = target / "polarimetry" / source.name
        item = _Item("sequence", source, final, sequence["sha256"], sequence["uuid"])
        _check_source(item)
        header = _header(final if item.done else source)
        check_config(header, source)
        with fits.open(final if item.done else source) as hdul:
            inputs = {_resolved(str(row["product_path"])) for row in hdul["POLFRAME"].data}
        if inputs & kept:
            refused.append(
                {"sequence": source.name, "lost": ["refused input"], "staged": str(source)}
            )
            continue
        replaced = None
        if final.is_file():
            old_header = _safe_header(final)
            replaced = _uuid_at(final, "PRODUUID", previous)
            if replaced == item.uuid:
                replaced = _value(_header(final), "PRODSUPR")
            elif (
                old_header is not None
                and _value(old_header, "STATUS") == "OK"
                and sequence["status"] != "ok"
            ):
                # A failed attempt never replaces a good product.
                dropped.append(source)
                sequence.update(
                    uuid=None, path=None, sha256=None, current_uuid=replaced,
                    frames=[], beam_scatter=None, theta0_deg=None,
                    metrics=dict.fromkeys(SEQUENCE_CARDS),
                )
                continue
        if _value(header, "POLCFG") != polcfg:
            msg = f"{source} has another POLCFG: deliver with the configuration it was made with"
            raise DeliveryError(msg)
        shas = set()
        with fits.open(final if item.done else source) as hdul:
            for row in hdul["POLFRAME"].data:
                frame_path = Path(str(row["product_path"]))
                if _inside(frame_path, night_dir):
                    paths[str(row["product_path"])] = str(target / f"{frame_path.name}.fz")
                if frame_path.is_file():
                    shas.add(_value(_header(frame_path), "INSTPSHA"))
        if len(shas - {None}) > 1:
            msg = f"the inputs of {source} were made with different instrument profiles"
            raise DeliveryError(msg)
        sha = profiles.add(
            _value(header, "INSTPROF"),
            next(iter(shas - {None}), _value(header, "INSTPSHA")),
            source,
        )
        item.cards.update(PRODSUPR=replaced, INSTPSHA=sha)
        if replaced:
            sha_was = _old_sha(final, replaced, "PRODUUID", previous)
            superseded.append(_superseded(replaced, final, "sequence", item.uuid, sha_was))
        items.append(item)
        sequence_items.append((sequence, item, sha))

    held = {r["staged"] for r in refused}
    manifest["sequences"] = [
        s
        for s in manifest["sequences"]
        if s["path"] is None or str(_resolved(s["path"])) not in held
    ]
    refusal = "; ".join(
        f"{Path(r['staged']).name} loses the {', '.join(r['lost'])}" for r in refused
    )
    if refused:
        logger.error(
            "NOT delivered, left in %s: %s (--force-replace delivers it anyway)",
            night_dir,
            refusal,
        )
        if not frame_items and not sequence_items:
            msg = f"night {night}: nothing delivered: {refusal}; left in {night_dir}"
            raise DeliveryRefused(msg)

    # -- frozen code, snapshots, tag
    problems = [] if allow_unfrozen else code_problems(pipegits)
    if problems:
        msg = "refusing to deliver unfrozen code: " + "; ".join(problems)
        raise DeliveryError(msg)
    frozen = not allow_unfrozen
    config_path = root / "configs" / f"{pipecfg}.toml"
    _write_once(config_path, config_snapshot(settings).encode())
    pol_path = None
    if sequence_items:
        pol_path = root / "configs" / f"pol-{polcfg}.toml"
        _write_once(pol_path, polarimetry_snapshot(settings).encode())
    for sha, data in profiles.files.items():
        _write_once(root / "profiles" / f"{sha}.toml", data)
    # A failed push raises here, before anything in the archive could claim the tag.
    tag = tag_release(robo43.git_sha()) if frozen and settings.delivery.tag else None
    for item in items:
        if item.kind != "master":  # a sealed master is never rewritten
            item.cards["PIPETAG"] = None if tag is None else (tag, "delivery tag")

    # -- write and verify beside the final names, keep what is released, then rename
    pending = [i for i in items if not i.done]
    try:
        for item in pending:
            if item.kind == "master" and item.final.is_file():
                continue
            item.final.parent.mkdir(parents=True, exist_ok=True)
            if item.kind == "product":
                compress_product(item.source, item.partial, item.cards)
                verify_compressed(item.source, item.partial)
            elif item.kind == "master":
                shutil.copyfile(item.source, item.partial)
                verify_checksums(item.partial)
                if sha256_file(item.partial) != item.sha256:
                    msg = f"{item.final}: the copy differs from {item.source}"
                    raise DeliveryError(msg)
            else:
                _copy_tables(item.source, item.partial, item.cards, paths)
                _verify_tables(item.source, item.partial)
        doomed = _doomed(pending, obsolete, previous) + _doomed_stamps(items, previous)
        warnings = _keep_released(settings, target, doomed, [manifest, *previous])
        for item in pending:
            if item.partial.is_file():
                item.partial.replace(item.final)
    finally:
        for item in pending:
            item.partial.unlink(missing_ok=True)

    # -- the archive manifest
    digests = {item.final: sha256_file(item.final) for item in items}

    def describe(entry: dict[str, Any], item: _Item) -> None:
        entry.update(path=str(item.final), sha256=digests[item.final])

    def tag_of(item: _Item) -> str | None:
        # Read back: a file an interrupted delivery left keeps the cards it was written with.
        return _value(_header(item.final), "PIPETAG")

    references = {"config": str(config_path)}
    for frame, item, catalog, sha in frame_items:
        entry = frame["product"]
        describe(entry, item)
        frame["stamps"], warning = _make_stamps(item.final, settings)
        if warning:
            warnings.append(warning)
        entry.update(
            supersedes=item.cards["PRODSUPR"],
            profile=str(root / "profiles" / f"{sha}.toml"),
            **references,
        )
        frame["current_product_uuid"] = item.uuid
        frame["metrics"]["PIPETAG"] = tag_of(item)
        if catalog is not None:
            describe(frame["catalog"], catalog)
    for sequence, item, sha in sequence_items:
        describe(sequence, item)
        sequence.setdefault("metrics", {}).update(INSTPSHA=sha, PIPETAG=tag_of(item))
        sequence.update(
            profile=str(root / "profiles" / f"{sha}.toml"),
            polarimetry_config=str(pol_path),
            **references,
        )
    for entry in manifest["masters"]:
        describe(entry, masters[_resolved(entry["path"])])
    superseded += _replaced_masters(manifest["masters"], previous)
    _mark_moved(superseded, target)
    if warnings:
        manifest["warnings"] = warnings
    manifest.update(
        manifest_uuid=new_uuid(),
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        outdir=str(target),
        frozen=frozen,
        delivery={"tag": tag, "staging_dir": str(night_dir)},
        superseded=superseded,
        refused=refused,
    )
    final_manifest = write_manifest(target, manifest)

    for old in obsolete:
        old.unlink(missing_ok=True)
    sources = [i.source for i in items if not (refused and i.kind == "master")]
    left = None
    if refused:
        # The masters stay with what is left, so that it can still be delivered.
        stays = {r["rawpath"] for r in refused if "rawpath" in r}
        left = {
            **staged,
            "manifest_uuid": new_uuid(),
            "frames": [f for f in staged["frames"] if f["rawpath"] in stays],
            "sequences": [
                s for s in staged["sequences"] if s["path"] and str(_resolved(s["path"])) in held
            ],
        }
    else:
        sources += list(masters)
    _clean_staging(night_dir, [*sources, *dropped], left)
    logger.info("delivered %d file(s) to %s", len(items), target)
    if refused:
        msg = f"night {night}: not all delivered: {refusal}; left in {night_dir}"
        raise DeliveryRefused(msg, final_manifest)
    return final_manifest
