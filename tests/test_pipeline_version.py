"""Pipeline name, module and version cards; git is mocked, no tag is read or made."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from astropy.io import fits

import robo43
from robo43.config import load_settings
from robo43.provenance import pipeline_mode, provenance_cards


@pytest.fixture
def uncached():
    robo43.pipeline_version.cache_clear()
    yield
    robo43.pipeline_version.cache_clear()


@pytest.fixture
def describe(monkeypatch, request):
    """Mock git: what ``describe`` and ``status`` answer (text, exit code, or an exception)."""
    request.getfixturevalue("uncached")
    calls: list[list[str]] = []

    def use(
        reply: str | int | Exception, status: str | int | Exception = ""
    ) -> list[list[str]]:
        def run(command, **_kwargs):
            calls.append(command)
            answer = status if command[3] == "status" else reply
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, int):
                return subprocess.CompletedProcess(command, answer, stdout="", stderr="no")
            return subprocess.CompletedProcess(command, 0, stdout=f"{answer}\n", stderr="")

        monkeypatch.setattr(robo43.subprocess, "run", run)
        return calls

    return use


@pytest.mark.parametrize(
    ("described", "status", "version"),
    [
        ("v0.6.0-0-g9a3dca8", "", "0.6.0"),
        ("v0.6.0-3-g9a3dca8", "", "0.6.0.post3+g9a3dca8"),
        ("v0.6.0-3-g9a3dca8", " M src/x.py", "0.6.0.post3+g9a3dca8.dirty"),
        ("v0.6.0-0-g9a3dca8", "?? src/new.py", "0.6.0+dirty"),
        ("v1.0.0-rc1-2-gabc1234", "", "1.0.0-rc1.post2+gabc1234"),
    ],
)
def test_version_from_the_release_tags(describe, described, status, version):
    calls = describe(described, status)
    assert robo43.pipeline_version() == version
    assert [c[3:] for c in calls] == [
        ["describe", "--tags", "--match", "v[0-9]*", "--long"],
        list(robo43.CODE_STATUS_ARGS),
    ]


@pytest.mark.parametrize(
    "reply", [128, OSError("no git"), subprocess.TimeoutExpired("git", 5), ""]
)
def test_version_without_git_is_the_package_version(describe, reply):
    describe(reply)
    assert robo43.pipeline_version() == robo43.__version__


@pytest.mark.parametrize("status", [128, OSError("no git"), subprocess.TimeoutExpired("git", 5)])
def test_version_when_the_changes_cannot_be_listed(describe, status):
    describe("v0.6.0-0-g9a3dca8", status)
    assert robo43.pipeline_version() == robo43.__version__


@pytest.mark.parametrize(
    ("changed", "version"),
    [
        (None, "0.6.0"),
        ("config/x.toml", "0.6.0"),
        ("docs/a.md", "0.6.0"),
        ("docs/new.md", "0.6.0"),
        ("src/robo43/a.py", "0.6.0+dirty"),
        ("src/robo43/new.py", "0.6.0+dirty"),
        ("pyproject.toml", "0.6.0+dirty"),
    ],
)
@pytest.mark.usefixtures("uncached")
def test_only_the_frozen_paths_make_the_version_dirty(tmp_path, monkeypatch, changed, version):
    """Real ``git status`` on a scratch repository; ``describe`` is mocked, no tag is made."""
    real_run = subprocess.run

    def git(*args: str) -> None:
        options = ("user.name=t", "user.email=t@t", "commit.gpgsign=false",
                   "core.hooksPath=/dev/null")
        flags = [part for option in options for part in ("-c", option)]
        real_run(["git", "-C", str(tmp_path), *flags, *args], check=True, capture_output=True)

    for name in ("config/x.toml", "docs/a.md", "src/robo43/a.py", "pyproject.toml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("committed\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "scratch")
    if changed:
        (tmp_path / changed).write_text("changed\n")

    def run(command: list[str], **kwargs):
        if command[3] == "describe":
            return subprocess.CompletedProcess(command, 0, stdout="v0.6.0-0-g9a3dca8\n")
        assert Path(command[2]) == tmp_path.resolve()
        return real_run(command, **kwargs)

    monkeypatch.setattr(robo43, "__file__", str(tmp_path / "src" / "robo43" / "__init__.py"))
    monkeypatch.setattr(robo43.subprocess, "run", run)
    assert robo43.pipeline_version() == version


def test_provenance_cards_name_the_pipeline_and_module(describe, monkeypatch):
    describe("v0.6.0-0-g9a3dca8")
    monkeypatch.setattr(robo43, "git_sha", lambda: "9a3dca8")
    settings = load_settings(use_user_config=False, env={})
    cards = {key: value for key, value, _ in provenance_cards(settings, "polarimetry")}
    assert (cards["PIPENAME"], cards["PIPEMODE"], cards["PIPEVER"], cards["PIPEGIT"]) == (
        "robo43", "polarimetry", "0.6.0", "9a3dca8",
    )
    assert "PIPEMODE" not in {key for key, _, _ in provenance_cards(settings)}


@pytest.mark.parametrize(
    ("cards", "mode"),
    [
        ({}, "photometry"),
        ({"INSTMODE": "PHOTOMETRY"}, "photometry"),
        ({"INSTMODE": "PHOTOPOLARIMETRY"}, "photometry"),  # no waveplate position
        ({"INSTMODE": "POLAR"}, "photometry"),
        ({"INSTMODE": "PHOTOMETRY", "LAM-POS": 3}, "polarimetry"),
        ({"LAMINA": "L3"}, "polarimetry"),
        ({"LAMINA": "LF"}, "polarimetry"),
        ({"LAMINA": "OUT"}, "photometry"),
        ({"LAM-POS": 16}, "photometry"),
        ({"WPSEL": "L4", "WPPOS": 5}, "polarimetry"),
        ({"WPSEL": "L2", "WPPOS": 16}, "polarimetry"),
        ({"WPSEL": "L4"}, "photometry"),  # no position
        ({"WPSEL": "L2", "WPPOS": 17}, "photometry"),
        ({"WPSEL": "OFF", "WPPOS": 3}, "photometry"),
    ],
)
def test_pipeline_mode_of_a_frame(cards, mode):
    assert pipeline_mode(fits.Header(cards)) == mode
