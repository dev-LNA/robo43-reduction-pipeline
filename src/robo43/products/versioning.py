"""Product identity and versioning (``docs/CONTRACT_lnapgdb.md`` section 1).

A file about to be replaced is first kept as ``<root>/superseded/<uuid>/<name>``; nothing under
``superseded/`` is ever deleted.  The new version is written beside the old one and renamed over
it only once it is complete, so a failed write leaves the existing file current.
"""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path

from astropy.io import fits

from robo43.provenance import sha256_file

__all__ = [
    "SUPERSEDED_DIR",
    "archive_catalog",
    "content_uuid",
    "master_uuid",
    "new_uuid",
    "read_uuid",
    "superseded_root",
    "write_versioned",
]

logger = logging.getLogger(__name__)

SUPERSEDED_DIR = "superseded"


def new_uuid() -> str:
    return str(uuid.uuid4())


def read_uuid(path: str | os.PathLike[str], card: str = "PRODUUID") -> str | None:
    """The ``card`` of the primary header, or ``None`` when absent or unreadable."""
    try:
        value = fits.getheader(path, 0).get(card)
    except Exception:
        return None
    return (str(value).strip() or None) if value is not None else None


def content_uuid(sha256: str) -> str:
    """The stable identity of a file written before masters carried ``PRODUUID``."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sha256:{sha256}"))


def master_uuid(path: str | os.PathLike[str], sha256: str | None = None) -> str:
    """A master's ``PRODUUID``, else one derived from its content (the file is not modified)."""
    return read_uuid(path) or content_uuid(sha256 or sha256_file(path))


def superseded_root(calibdir: str | os.PathLike[str]) -> Path:
    """The night directory that owns ``calibdir`` (``calib`` or ``calib/cfg_<key>``)."""
    directory = Path(calibdir)
    if directory.name.startswith("cfg_") and directory.parent.name == "calib":
        return directory.parent.parent
    return directory.parent if directory.name == "calib" else directory


def _keep(path: Path, root: str | os.PathLike[str], uid: str) -> tuple[Path, bool]:
    """Keep ``path`` under ``superseded/`` without removing it; ``(kept copy, newly made)``."""
    target = Path(root) / SUPERSEDED_DIR / uid / path.name
    if target.exists():
        if sha256_file(target) == sha256_file(path):
            return target, False
        target = Path(root) / SUPERSEDED_DIR / new_uuid() / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(path, target)
    except OSError:
        shutil.copy2(path, target)
    return target, True


def write_versioned(
    final: str | os.PathLike[str],
    write: Callable[[Path], object],
    *,
    root: str | os.PathLike[str],
    uid: str,
) -> Path:
    """Replace ``final`` with what ``write(path)`` produces, keeping the old version as ``uid``.

    When ``write`` raises, ``final`` is untouched and nothing is added to ``superseded/``.
    """
    final = Path(final)
    staged = final.with_name(final.name + ".new")
    try:
        write(staged)
        kept, made = _keep(final, root, uid)
        try:
            staged.replace(final)
        except OSError:
            if made:
                kept.unlink()
            raise
    finally:
        staged.unlink(missing_ok=True)
    return final


def archive_catalog(product: str | os.PathLike[str], root: str | os.PathLike[str]) -> None:
    """Move a replaced product's ``<stem>_cat.fits`` to ``superseded/``: it is out of date."""
    product = Path(product)
    catalog = product.with_name(product.name.removesuffix("_proc.fits") + "_cat.fits")
    if catalog == product or not catalog.is_file():
        return
    try:
        _keep(catalog, root, read_uuid(catalog, "CATUUID") or new_uuid())
        catalog.unlink()
    except OSError as exc:
        logger.error("cannot move the old catalogue %s to %s: %s", catalog, SUPERSEDED_DIR, exc)
