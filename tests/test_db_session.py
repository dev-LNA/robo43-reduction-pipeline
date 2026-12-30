"""The database URL rules and the ``[db]`` extra (no live database unless ROBO43_DB_URL)."""

from __future__ import annotations

import os
import sys

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import text

from robo43.cli.main import main
from robo43.config import load_settings
from robo43.db.session import make_engine, require_db
from robo43.exceptions import DatabaseError
from tests.fixtures import lnadb_stub as stub


@pytest.fixture(autouse=True)
def _reset_logging():
    with stub.restored_logging():
        yield


def test_url_rules(monkeypatch):
    monkeypatch.delenv("ROBO43_DB_URL", raising=False)
    settings = load_settings(use_user_config=False, env={})
    with pytest.raises(DatabaseError, match="no database URL"):
        require_db(settings)
    monkeypatch.setenv("ROBO43_DB_URL", "postgresql://user:secret@127.0.0.1/db")
    with pytest.raises(DatabaseError, match="must not carry a password") as excinfo:
        require_db(settings)
    assert "secret" not in str(excinfo.value)
    pytest.importorskip("psycopg")
    monkeypatch.setenv("ROBO43_DB_URL", "postgresql://user@127.0.0.1/db")
    engine = make_engine(settings)  # connects only on first use
    assert engine.url.drivername == "postgresql+psycopg"
    engine.dispose()


def test_help_works_without_sqlalchemy(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    with pytest.raises(SystemExit) as excinfo:
        main(["db", "--help"])
    assert excinfo.value.code == 0
    assert main(["db", "list", "--instrume", "SPLUSINST"]) == 2
    assert "[db] extra" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["init", "ingest"])
def test_the_table_writing_commands_are_gone(action, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["db", action])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.needs_db
@pytest.mark.skipif("ROBO43_DB_URL" not in os.environ, reason="ROBO43_DB_URL is not set")
def test_live_connection():
    """Read-only: the configured database answers."""
    engine = make_engine(load_settings())
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1
    engine.dispose()
