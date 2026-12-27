"""robo43.db -- the database-driven front end (lnadb).

Nothing here imports SQLAlchemy at package level, so ``robo43 --help`` and every file-based
subcommand keep working without the ``[db]`` extra.  See
``docs/PLAN_db_driven_processing.md``.
"""

from __future__ import annotations
