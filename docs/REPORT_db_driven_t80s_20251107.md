# Report: database-driven processing, first live test (T80S 2025-11-07)

**Date:** 2026-12-26. **Branch:** `db-driven` (worktree `~/robo43-wt/db-driven`, not committed).
**Design:** `docs/PLAN_db_driven_processing.md`.

## What was built

* **`robo43 db`** with four actions:
  * `init`: create the tables (idempotent, never drops or alters). `--dry-run` prints the DDL.
  * `list`: show the raw frames a database selection picks.
  * `run`: select → reduce → astrometry → photometry → ingest.
  * `ingest`: record existing products (idempotent).
* **Selection flags:** `--instrume`, `--night`/`--night-range`, `--obstype`, `--object`, `--filter`,
  `--raw-id`, `--exptime-min`, `--unprocessed` (no current product under this config hash),
  `--limit`.
* **Schema flags:** `--schema` (or `--raw-schema`/`--reduced-schema`).
* **Modules:**
  * new: `db/session.py`, `models.py`, `query.py`, `ingest.py`, `run.py` and `cli/db.py`;
  * changed: `calib/master.py::input_cards` (+ `bias.py`, `flat.py`, `dark.py`).
* **New master header cards:** masters now list their inputs. `IMCMBnnn` is a frame that was
  combined; `IMREJnnn` is a flat rejected by the level cut or the twilight scaling check.
* **Tests:** 900 passed, 1 skipped (`needs_db`), against a baseline of 867. The 34 new tests run
  on SQLite with attached schemas and on DDL rendered for PostgreSQL. `ruff` is clean on every
  new or changed file. (Three findings remain in `calib/gain.py`, which this branch does not
  touch; they predate it.)

### Deviations from the plan

| # | change |
|---|---|
| 1 | The `proc_status` CHECK also allows `FAILED`, which `cli/reduce.py` writes. |
| 2 | `dark_current_map.fits` is ingested as a `dark` master, because `DARKFIL` can name it. |
| 3 | When a new configuration overwrites a file at the same path, the older row loses its `product_path` and checksum. Otherwise the UNIQUE constraint would fail. |
| 4 | `db run` refuses to reduce onto existing products without `--clobber`. |
| 5 | Before `reduce` runs, an old `proc_status.csv` is renamed to `.prev`. |
| 6 | Re-ingesting an unchanged file keeps the `run_id` of the run that made it. |
| 7 | Master inputs are matched on `FILENAME` (with or without `.fz`/`.gz`), then on the `raw_path` basename. When there is no single match, `raw_id` is NULL and the name is kept. |
| 8 | Failed frames get a `processed_table` row but no mode row. |
| 9 | A database URL that contains a password is rejected. Passwords come from `~/.pgpass`. |

## Tables created in lnadb `dev` (`robo43 db init --schema dev`)

The tables are:

* `processing_run`
* `calib_master`
* `calib_master_input`
* `processed_table`
* `processed_photometry`
* `processed_polarimetry` and `processed_spectroscopy` (stubs: `id` only)

The existing lnapgdb tables were not touched. A second `init` was a no-op.

A `~/.pgpass` entry (mode 0600) was created for `127.0.0.1:5432:lnapgdb:mypguser`, so robo43
connects with `ROBO43_DB_URL=postgresql+psycopg://mypguser@127.0.0.1:5432/lnapgdb`.

## Live run

**Selection:** `db list --schema dev --instrume SPLUSINST --night 2025-11-07 --object MC0087
--filter R --limit 3` returned raw ids 390126–390128 (`TOO-20251108-0341..0345`, 90 s).

**Output:** `/ssdsto1/data/mnt/robo43-db-test/20251107` (6.2 GB). Every run ran in a transient
systemd unit with `--np 3`.

| run | stages | wall | result |
|---|---|---|---|
| 1 | reduce, astrometry, photometry | 18.9 min | 3 degraded (no darks, as usual for T80S), 3 masters. Astrometry 0/3: `astrometry.index_dir` not configured |
| 2 | same, `--clobber --set astrometry.index_dir=…` | 8.0 min (cached masters) | astrometry still 0/3: **`--set` does not reach `Settings`** (an existing gap; the help says "consumed by a later phase") |
| 3 | astrometry, photometry, with `ROBO43_ASTROMETRY_INDEX_DIR` in the environment | 6.6 min | 3/3 solved |
| 4 | `db ingest` only | seconds | no change (below) |

The peak RSS of `reduce` was 3.2 GB. The master flat was built from 23 frames.

### What the database holds

**Masters:**

| master | inputs | resolved to `raw_id` | other |
|---|---|---|---|
| bias | 22 frames from 20251107 and 20251106 | 22/22 | gain 0.942 e⁻/ADU, RN 4.67 e⁻ |
| flat R (twilight) | 22 accepted + 1 rejected (`skyflat-20251101-235107`, level cut), from 7 nights | 23/23 | 64,637 cold pixels |
| mask | — | — | `frac_cold` 0.00076 |

**Frames:** 3 `processed_table` rows, all `reduced_degraded` and `is_current`. Each points to the
bias, flat and mask masters (no dark). The reduction keywords are filled in: `MEDRAW` ≈ 2180 ADU,
`CRNPIX` 16.6k–44.7k.

**Photometry:** 3 `processed_photometry` rows:

| quantity | values |
|---|---|
| astrometry | solved, RMS 0.401 / 0.477 / 0.500″, 120–140 matches, 0.555″/px, `astrometry 4.3.0` |
| centre (from WCS) | RA 79.36°, Dec −70.97° |
| WCS | full WCS stored as JSONB |
| sources | 132.8k–172.8k |
| FWHM | 3.23–3.52″ |
| sky | 1156–1159 ADU |

The zero point and limiting magnitudes are NULL because `photometry.abs_calibration` is off by
default. Nothing was computed, so nothing was stored.

**Header check:** for `TOO-20251108-034537_proc.fits`, the database values equal the SCI/CATALOG
headers. `MEDRAW` 2182.0, `CRNPIX` 44658, `PIPECFG` 99ad2f5a12cc2f2b, `NSOURCES` 172809,
`FWHMARC` 3.1987, `SKYLEV` 1158.74, and `IMCMB*`/`IMREJ*` match the input rows.

### Checks run in PostgreSQL

The delete checks ran inside `BEGIN … ROLLBACK`, so nothing changed.

| check | result |
|---|---|
| `db ingest` again | counts 3/3/3/45 and the md5 of all `processed_photometry` rows unchanged |
| delete raw 390126 | its `processed_table` and `processed_photometry` rows deleted (3 → 2) |
| delete the raw of the rejected flat | `calib_master_input.raw_id` becomes NULL; the input row stays |
| delete `calib_master` 2 (flat in use) | refused: `fk_processed_table_flat_id` |
| second `is_current` row for the same raw | refused: `uq_processed_table_current` |

## Open items

1. **`--set` is a no-op for settings.** It is accepted by every subcommand but never merged into
   `Settings`. Until that is fixed, pass astrometry/photometry settings to `db run` with a
   `--config` file or `ROBO43_<SECTION>_<FIELD>` environment variables (the stages inherit the
   environment).
2. **Calibration pooling** still scans the archive night folders, not the database. Inputs are
   tied back to raw ids by name, and that worked 45/45. A database-backed `NightScanner` is the
   next step towards a fully database-driven run.
3. **Masters reused from `flat_master_roots`** that were built before this branch have no
   `IMCMB*` cards, so they get no input rows.
4. **`mask` rows:** `n_cold` is NULL because `mask.fits` carries `FRCOLD` but not `NCOLD`.
5. **Not yet built:** coadd products (`processed_coadd` + members) and columns for the
   polarimetry/spectroscopy tables.
6. **lnapgdb:** `docs/PLAN-processed-data-ingestion.md` there still describes the
   delivery-driven design. This branch implements its §4 topology from the robo43 side, with mode
   instead of `PRODCATG` as the discriminator.
7. **Default schemas** are still `raw`/`reduced`, so lnadb needs `--schema dev` or
   `[db] schema_raw/schema_reduced = "dev"` in a config file.
8. **Test products and rows: removed on 2026-12-27** at the user's request. The folder
   `/ssdsto1/data/mnt/robo43-db-test` was deleted and the rows were removed with the SQL below
   (the tables remain, empty):
   ```sql
   DELETE FROM dev.processed_table;   -- cascades to processed_photometry
   DELETE FROM dev.calib_master;      -- cascades to calib_master_input
   DELETE FROM dev.processing_run;
   ```
