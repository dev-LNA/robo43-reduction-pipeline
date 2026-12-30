# lnapgdb requests R3 and R4, `db init` / `db ingest` removed (contract v1.8), 2026-12-30

Branch `lnapgdb-r3-r4` (worktree `/home/herpich/robo43-wt/lnapgdb-r3-r4`, from main `ff3b64a`).
Nothing committed, pushed or tagged. robo43 now writes no table.

## Design

### R3a: `db list` / `db run --reprocess-queue` (`db/reprocess.py`)

- Takes the `pending` rows of `processed_reproc` for `--instrume` (or with no instrument), oldest
  first. `--night` / `--night-range` filter requests, `--limit` counts requests, `--obstype`,
  `--object`, `--filter`, `--raw-id`, `--exptime-min` filter their frames. `--unprocessed` is
  refused, `reduce` must be in `--stages`, `--clobber` is implied, the calibration-loss refusal
  stays.
- Inputs of a request come from robo43's own manifests of that night, not from loader tables
  (a bad file has no file-derived rows there).
- `frame`: the raw frame. `sequence`: all input frames or none; `polarimetry` is added to the
  stages.
- `master`: the frames whose current product names it, so no current product keeps naming the bad
  file and no other frame is redone. If no manifest names it: every `OBJECT` frame of the night.
  The master is not restored from the archive (`delivery.rebuild_masters`, set by the run) and a
  working copy left in `calib/` is moved to `superseded/<uuid>/`; the other delivered masters are
  reused. A dark takes the night's other darks with it, since `reduce` builds darks only as a set.
- A request whose `uuid` a manifest already lists as superseded is skipped: it waits for the
  loader. Missing raw row, missing raw file and `raw_problem` are skipped and logged.

### R3b: released versions (`products/delivery.py`)

- After every new file is written and verified, and before any old name is taken, the replaced
  products, catalogues and sequences listed in `processed_pinned` (either column) get a second
  name under `<night>/superseded/<uuid>/` (hard link, else copy), verified by sha256. The old name
  is then overwritten or removed, so the net effect is a move that survives an interruption.
- Manifest: `file_state` `superseded`, `moved_to`, `path` and `sha256` of the old version.
- The view is read in every `source_schema` of the night's manifests, and only when something is
  being replaced.
- Fail closed: **move everything** rather than refuse. Moving is reversible, and refusing would
  block re-deliveries (and the rest of their nights) whenever the database is down or absent.
  Logged as an error and written to the manifest's `warnings`. A file with no readable uuid is
  also moved.
- A damaged delivered file (the reason for many queued requests) can be replaced: its uuid then
  comes from the earlier manifest, and there is nothing it could lose.

### R4 and removal

- `select_raw` drops `suspect` / `corrupted` raw files before `--limit` and logs the count;
  a missing `raw_problem` warns and drops nothing.
- Masters: every master built by `robo43 reduce` leaves out suspect and corrupted bias, dark
  and flat raws when a database is configured, whether they are inputs, borrowed from another
  night or pooled, and logs each one; `cleared` rows are used. `raw_problem` is read once per
  run; `DbNightScanner` still skips the headers of the listed files. A missing `raw_problem`
  excludes nothing; a failed lookup excludes nothing and is logged; without a database one INFO
  line says the table was not checked.
- Removed: `db init`, `db ingest`, `db/models.py`, `db/ingest.py`, `start_run` / `finish_run`,
  `frames_by_path`, `db.schema_reduced`, `--reduced-schema`, `tests/test_db_ingest.py`,
  `tests/test_db_models.py` (URL and extra tests moved to `tests/test_db_session.py`).
  A configuration file or script that still names `schema_reduced` is now an error.

## Results

- Full suite in the worktree: 1217 tests, 0 failures, 0 errors, 1 skipped (baseline 1204).
  Ruff: no finding that the base commit does not have.
- Default `PIPECFG` unchanged: `01b48d103e163bfe`.
- Live, read only, lnapgdb `dev` (`processed_reproc`, `raw_problem`, `processed_pinned`,
  `processed_table`, `processed_load` all empty): `db list` (59 frames of T80S 20250610),
  `db list` and `db run --dry-run` with `--reprocess-queue` (0 requests), and
  `db run --night 20250610 --unprocessed --limit 2 --dry-run`, without errors.
- No image was processed.

## Not covered

- With empty tables nothing was selected, excluded or pinned on the live database; those paths are
  tested on SQLite only. A master rebuild and a queued sequence have not run on real data.
- Masters already made (in `calib/`, copied back by the delivery or from a `flat_master_roots`
  tree) are reused without a `raw_problem` check of the frames behind them.
- A master shared with other nights is rebuilt for the request's night only. A bad flat that also
  sits in a `flat_master_roots` tree would be copied from there again.
- A release made between the read of `processed_pinned` and the rename is not seen.
- A request for a file that was simply missing leaves no `superseded` entry for it, so it can be
  processed again until lnapgdb closes it.
- Nothing prunes `superseded/`.
- lnapgdb has to accept `file_state` `superseded`, `moved_to` and `warnings`.
