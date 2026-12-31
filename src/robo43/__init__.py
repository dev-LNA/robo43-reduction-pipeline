"""ROBO43 reduction pipeline.

A telescope-agnostic photometric reduction pipeline. See ``REFACTORING_PLAN.md``
for the architecture this package implements.
"""

from __future__ import annotations

import functools
import re
import subprocess
from pathlib import Path

__version__ = "0.2.0.dev0"

__all__ = ["CODE_STATUS_ARGS", "__version__", "git_sha", "pipeline_version"]

#: The git command that lists uncommitted changes of the code: empty output is clean.  Shared by
#: :func:`pipeline_version` and the frozen-code check of :mod:`robo43.products.delivery`.
CODE_STATUS_ARGS: tuple[str, ...] = (
    "status", "--porcelain", "--untracked-files=all", "--", "src", "pyproject.toml",
)

#: ``git describe --long`` of a release tag ``vX.Y.Z``.
_DESCRIBE = re.compile(r"^v(?P<version>.+)-(?P<n>\d+)-g(?P<sha>[0-9a-f]+)$")


def _git_output(*args: str) -> str | None:
    """Output of a git command on the checkout of this package, ``None`` on failure."""
    repo = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


@functools.lru_cache(maxsize=1)
def git_sha() -> str | None:
    """Short git SHA of the checkout this package was imported from.

    Returns ``None`` for an installed copy that is not inside a git work tree,
    which is the normal case for a released wheel.  The value is recorded in
    every product header as ``PIPEGIT`` so a product can be traced back to the
    exact code that made it.
    """
    return _git_output("rev-parse", "--short", "HEAD") or None


@functools.lru_cache(maxsize=1)
def pipeline_version() -> str:
    """The release version of the running code (card ``PIPEVER``), from the tags ``vX.Y.Z``.

    ``0.6.0`` on the tagged commit, ``0.6.0.post3+g9a3dca8`` three commits after it, with
    ``dirty`` in the local part when :data:`CODE_STATUS_ARGS` lists a change (``src/`` or
    ``pyproject.toml``).  :data:`__version__` where git cannot tell (not a checkout, no
    release tag, or a git command failed).
    """
    described = _git_output("describe", "--tags", "--match", "v[0-9]*", "--long")
    found = _DESCRIBE.match(described or "")
    changes = _git_output(*CODE_STATUS_ARGS)
    if found is None or changes is None:
        return __version__
    version = found["version"]
    local = []
    if int(found["n"]):
        version += f".post{found['n']}"
        local.append(f"g{found['sha']}")
    if changes:
        local.append("dirty")
    return f"{version}+{'.'.join(local)}" if local else version
