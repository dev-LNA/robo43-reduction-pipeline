# Plan: database-driven processing (lnadb)

**Status:** implemented on branch `db-driven` and tested live on 2026-12-26 (`docs/REPORT_db_driven_t80s_20251107.md`).
**Superseded in part** (2026-12-30, contract v1.8): lnapgdb owns and writes the processed tables.
`db init`, `db ingest`, `db/models.py`, `db/ingest.py` and `db.schema_reduced` are removed, and
robo43 writes no table. Sections 2, 3.5, 3.4 (`init`, `ingest`, run rows) and 6 are history;
see `docs/CONTRACT_lnapgdb.md`.
**Goal:** the pipeline gets a second front end. Instead of being handed files, it asks the
lnadb database (`lnapgdb`, PostgreSQL 17 on 127.0.0.1) which raw frames to process. It then
runs the normal reduce → astrometry → photometry stages on them and writes what it made back
into new tables in the same database. The first instrument is T80S
(`INSTRUME = SPLUSINST`, raw rows in `dev.primary_table` + `dev.splusinst`, 6,148 frames).

This plan replaces the speculative `raw`/`reduced` schema sketch in `REFACTORING_PLAN.md`
§9.1, because lnadb already owns the raw side. It also takes over the topology of lnapgdb's
`docs/PLAN-processed-data-ingestion.md` §4: a parallel processed hierarchy, a provenance join
to raw, and per-type subclasses with `ON DELETE CASCADE`. The differences are that robo43 writes
the rows itself and that the subclass is the observing **mode**, not `PRODCATG`.

---

## 1. What exists in lnadb (verified 2026-12-26)

* Schemas: `dev`, `cyc`, `prod`, `archive`, `public`. Only `dev` holds tables. The convention
  is `dev` first, then `prod`.
* Role `mypguser` (no superuser, no CREATEDB). It has CREATE on `dev`/`cyc`/`prod`/`public`.
  The only extension is `plpgsql`, so there is no q3c or PostGIS.
* `dev.primary_table`:
  * `id integer` PK. It is the joined-inheritance parent, with `polymorphic_on = INSTRUME`.
  * The header keywords are stored as quoted upper-case columns: `"FILENAME"`, `"INSTRUME"`,
    `"OBJECT"`, `"OBSTYPE"`, `"EXPTIME"`, `"DATE-OBS"` (text, ISO), `"TELESCOP"`, `"PROPID"`, …
  * Out-of-model columns: `raw_path` (UNIQUE, absolute), `ra_deg`/`dec_deg`, `date_insert`,
    `status_code`, `public_id`.
  * There is no night column. The night is the `/YYYYMMDD/` folder in `raw_path`.
* `dev.splusinst`: `id` is both PK and FK to `primary_table(id)` `ON DELETE CASCADE`, plus the
  instrument keywords (`"FILTER"`, `"INSTMODE"` = `PHOTOMETRY`, `"CCDTEMP"`, …). **`FILTER`
  lives here, not in `primary_table`.** The child table name is `INSTRUME.lower()`, the same rule
  as lnapgdb's `insertdb`.
* T80S `OBSTYPE` values: `OBJECT`, `ZERO` (bias), `FLAT`. Bias rows carry whatever filter was
  in the wheel.

## 2. Data model (new tables)

All new tables go in `settings.db.schema_reduced`. The raw tables are read from
`settings.db.schema_raw`. For lnadb both are `dev`. Paths are stored **absolute**, the same as
lnadb's `raw_path`; this deliberately deviates from the old contract's "relative to `data_root`".

Every row carries `pipeline_version`, `git_sha` and `config_hash`.

The rule from the request: **a processed-frame row stores only what the pipeline created.**
Everything else (OBJECT, DATE-OBS, FILTER, EXPTIME, AIRMASS, site, …) is inherited from the raw
row through `raw_id` and is never copied.

```
processing_run              one row per `robo43 db run` / `db ingest` invocation
calib_master                one row per master calibration product (bias / dark / flat / mask)
calib_master_input          raw frames combined into (or rejected from) each master
processed_table             parent: one row per processed science frame (per config hash)
  ├─ processed_photometry     mode table, id FK -> processed_table ON DELETE CASCADE
  ├─ processed_polarimetry    mode table (stub: id only, until a polarimetry pipeline exists)
  └─ processed_spectroscopy   mode table (stub: id only)
```

### 2.1 `processing_run`

| column | type | notes |
|---|---|---|
| id | bigint identity PK | |
| pipeline | text NOT NULL default `'robo43'` | |
| pipeline_version, git_sha, config_hash | text (`git_sha` nullable) | |
| instrument | text NOT NULL | robo43 profile name (`t80s`) |
| stages | text NOT NULL | e.g. `reduce,astrometry,photometry` |
| selection | JSON NOT NULL | the query parameters, verbatim |
| n_selected | int NOT NULL | |
| n_ok, n_degraded, n_failed | int | filled at the end |
| outdir | text NOT NULL | |
| host | text | |
| status | text NOT NULL, CHECK in (`running`,`done`,`failed`) | |
| started_at | timestamptz NOT NULL | |
| finished_at | timestamptz | |
| wall_s | real | |
| error | text | |

### 2.2 `calib_master`

| column | type | source |
|---|---|---|
| id | bigint identity PK | |
| run_id | FK processing_run ON DELETE SET NULL | |
| instrume | text NOT NULL | raw `INSTRUME` (`SPLUSINST`) |
| cal_type | text NOT NULL, CHECK in (`bias`,`dark`,`flat`,`mask`) | file name |
| filter, flat_kind | text | flat group key (`R:sky` → `R`, `sky`), header `FLATKIND` |
| exptime | real | darks |
| readout | text | `READOUTM` |
| night | date NOT NULL | the science night the master was built for |
| product_path | text NOT NULL **UNIQUE** | upsert key |
| checksum_sha256 | text NOT NULL | |
| n_combine | int | `NCOMBINE` |
| n_rejected | int | `FLATNREJ` |
| comb_method | text | `COMBMETH` |
| rej_frac | real | `REJFRAC` |
| nused_min, nused_max | int | `NUSEDMIN`/`NUSEDMAX` |
| oscan_level | real | `OSCANLVL` |
| gain_e_adu, read_noise_e, gain_scatter | real | `GAINVAL`, `GAINRN`, `GAINSCT` |
| n_cold, frac_cold | int, real | `NCOLD`/`FRCOLD` (from `coldpix_<key>.fits`, or `mask.fits` for `cal_type = mask`) |
| calib_fallback | bool | `CALFBACK` |
| reused | bool | `FLATREUS` (copied from another night's tree) |
| source_nights | text | `BIASNGT` / `FLATNGT` |
| pipeline_version, git_sha, config_hash | text | from the run |
| created_at | timestamptz NOT NULL default now() | |

### 2.3 `calib_master_input`

| column | type | notes |
|---|---|---|
| master_id | FK calib_master **ON DELETE CASCADE** | |
| filename | text NOT NULL | basename as written in the master header |
| raw_id | int FK `primary_table(id)` ON DELETE SET NULL, nullable | resolved by `"FILENAME"` + `"INSTRUME"`; NULL when the match is missing or ambiguous (the input is kept by name) |
| accepted | bool NOT NULL | `IMCMBnnn` = accepted, `IMREJnnn` = rejected by the flat level cut |
| PK | (master_id, filename) | |

This needs one pipeline change (§4.1): masters must list their inputs in their headers.

### 2.4 `processed_table` (parent)

| column | type | source / notes |
|---|---|---|
| id | bigint identity PK | |
| raw_id | int NOT NULL FK `primary_table(id)` **ON DELETE CASCADE** | the inheritance link |
| instmode | text NOT NULL, CHECK in (`PHOTOMETRY`,`POLARIMETRY`,`SPECTROSCOPY`) | discriminator; raw `INSTMODE`, default `PHOTOMETRY` |
| run_id | FK processing_run ON DELETE SET NULL | |
| filename | text | product basename; NULL when the reduction failed |
| product_path | text UNIQUE (NULLs allowed) | |
| checksum_sha256 | text | |
| is_current | bool NOT NULL default true | partial UNIQUE (raw_id) WHERE is_current |
| proc_status | text NOT NULL, CHECK in (`reduced`,`reduced_degraded`,`reduction_error`) | `proc_status.csv` |
| proc_code | int | |
| steps_applied, steps_skipped, error | text | |
| bias_id, dark_id, flat_id, mask_id | FK calib_master ON DELETE RESTRICT | from `BIASFIL`/`DARKFIL`/`FLATFIL`/`MASKFIL` matched to `calib_master.product_path` |
| pipeline_version, git_sha, config_hash | text NOT NULL (git_sha nullable) | `PIPEVER`/`PIPEGIT`/`PIPECFG` |
| instprof, instpver | text | `INSTPROF`/`INSTPVER` |
| date_proc | timestamptz | `PIPEDATE` |
| date_insert | timestamptz NOT NULL default now() | |
| duration_s | real | `proc_status.csv` |
| bunit | text | `BUNIT` |
| gain_e_adu, gain_src, read_noise_e | real, text, real | `GAINVAL`/`GAINSRC`/`GAINRN` |
| med_raw, oscan_level, med_bias, med_dark, med_flat, med_final | real | `MEDRAW`/`OSCANLVL`/`MEDBIAS`/`MEDDARK`/`MEDFLAT`/`MEDCOSM` |
| trim_region | text | `TRIMREG` |
| dark_method | text | `DARKMETH` |
| calib_fallback | bool | `CALFBACK` |
| cr_npix, cr_frac, cr_method | int, real, text | `CRNPIX`/`CRFRAC`/`CRSOFT` |
| kw_sources | JSON | `KWSRC1..n` (metadata provenance) |
| UNIQUE | (raw_id, config_hash) | upsert key: re-running the same config updates in place, a new config adds a version |

### 2.5 `processed_photometry` (mode table)

`id` bigint PK, FK `processed_table(id)` **ON DELETE CASCADE**.

| group | columns | source |
|---|---|---|
| astrometry | wcs_solved bool, astrom_rms_arcsec real, astrom_nsrc int, astrom_nmatch int, astrom_logodds real, pixscale_arcsec real, astrom_sip_order int, astrom_index text, astrom_rung text, astrom_blind bool, astrom_solver text | SCI `ASTRSOLV`, `ASTRRMS`, `ASTRNSRC`, `ASTRNMAT`, `ASTRLODD`, `ASTRSCL`, `ASTRSIP`, `ASTRSERI`, `ASTRRUNG`, `ASTRBLND`, `ASTRSOFT`+`ASTRSFTV` |
| footprint | ra_center_deg, dec_center_deg double (indexed) | WCS evaluated at the image centre (solved frames only). The raw `ra_deg`/`dec_deg` is the telescope pointing; this is where the frame actually is. |
| | wcs JSON | the WCS cards (`CTYPE*`, `CRVAL*`, `CRPIX*`, `CD*`, SIP `A_*`/`B_*`/`AP_*`/`BP_*`), so footprints can be computed without the file |
| detection | n_sources, n_stars, n_clean, n_reject, n_satur, n_badpix int; det_thresh real; cat_soft text | CATALOG `NSOURCES`…`NBADPIX`, `DETTHRSH`, `CATSOFT`+`CATSOFTV` |
| image quality | fwhm_pix, fwhm_arcsec, ellipticity, theta real | `FWHMPIX`, `FWHMARC`, `ELLIP`, `THETA` |
| sky | sky_level, sky_rms real, sky_unit text | `SKYLEV`, `SKYRMS`, `SKYUNIT` |
| depth | lim_mag3, lim_mag5, snr_lim real | `LIMMAG3`, `LIMMAG5`, `SNRLIM` |
| zero point | zp, zp_err, zp_rms real, zp_nstar int, zp_cat, zp_band, magsys text, is_photometric bool | `ZP`, `ZPERR`, `ZPRMS`, `ZPNSTAR`, `ZPCAT`, `ZPBAND`, `MAGSYS`, `PHOTOMET` |
| apertures | aper_radii, aper_unit text | `APERRAD`, `APERUNIT` |

Per-frame metrics are read **from the headers** (`CatalogMetrics.from_header` for CATALOG) and
never recomputed, so the file and the row cannot disagree (contract §9.2).

### 2.6 `processed_polarimetry`, `processed_spectroscopy`

`id` bigint PK FK `processed_table(id)` ON DELETE CASCADE, and nothing else yet. Their columns
come with the first pipeline that fills them. They exist now so that the `instmode` CHECK and
the hierarchy are complete.

### 2.7 Delete semantics

* Deleting a raw `primary_table` row removes its `processed_table` rows. Their mode rows go with
  them through the cascade, because a processed frame is meaningless without its raw parent. The
  same deletion only nulls `calib_master_input.raw_id`; the master keeps the input's name.
* Deleting a `processed_table` row removes its mode row.
* Deleting a `calib_master` row removes its input rows. It is **refused** while a processed frame
  still references it.
* Deleting a `processing_run` row nulls `run_id` everywhere and deletes nothing else.

### 2.8 Querying the joined view

To read a processed frame together with everything it inherits from raw:

```sql
SELECT p."FILENAME", p."OBJECT", p."DATE-OBS", s."FILTER", p."EXPTIME", p."AIRMASS",
       f.proc_status, f.product_path, ph.fwhm_arcsec, ph.zp, ph.lim_mag5, ph.astrom_rms_arcsec
FROM dev.processed_table f
JOIN dev.processed_photometry ph USING (id)
JOIN dev.primary_table p ON p.id = f.raw_id
JOIN dev.splusinst s     ON s.id = f.raw_id
WHERE f.is_current;
```

## 3. Code (robo43)

`[db]` is an optional extra: `sqlalchemy`, `psycopg`. `robo43 --help` must keep working without
it (Addendum 2: the `db` module is already in `SUBCOMMAND_MODULES`).

### 3.1 Connection: `db/session.py`

* `make_engine(settings)`.
* The URL comes from `ROBO43_DB_URL`, else `settings.db.url`, with the password **never** in
  either. libpq reads `~/.pgpass` (or `PGPASSFILE`) and enforces mode 0600 itself.
* `statement_timeout` and `pool_pre_ping` come from `[db]`.
* `require_db()` raises `DatabaseError` when sqlalchemy/psycopg are missing or no URL is set.

### 3.2 Model: `db/models.py`

* SQLAlchemy Core `Table`s, built by `build_metadata(schema_reduced, schema_raw)` so the schema
  is a parameter. That matters because the tests run against SQLite with attached schemas.
* The raw tables are referenced through a minimal stub (`primary_table(id)`). The stub is never
  created against PostgreSQL: `create_tables()` passes an explicit table list.
* `create_tables(engine, settings, dry_run)` uses `checkfirst`, so it is idempotent, and it never
  drops or alters anything. `--dry-run` prints the PostgreSQL DDL.
* JSON columns are `JSON().with_variant(JSONB, 'postgresql')`.

### 3.3 Selection: `db/query.py`

`select_raw(engine, settings, *, instrume, night | night_range, obstype='OBJECT', object, filter,
raw_ids, exptime_min, unprocessed_config_hash, limit) -> list[RawFrame]`

* The joins are `primary_table` and the instrument table (`INSTRUME.lower()`, or
  `--raw-table`) for `FILTER`/`INSTMODE`.
* Night: an SQL prefilter `raw_path LIKE '%/YYYYMMDD/%'` (one OR term per night), then an exact
  Python check of the folder name.
* `unprocessed_config_hash` keeps only the frames that have no `processed_table` row with that
  hash and a status of `reduced`/`reduced_degraded`.
* Rows are ordered by `"DATE-OBS"`.

### 3.4 Orchestration: `db/run.py` + `cli/db.py`

`robo43 db` has four actions:

* `db init [--dry-run]`: create the tables.
* `db list <selection>`: print the selection (or write `--csv`).
* `db run <selection> --outroot ROOT [--stages reduce,astrometry,photometry] [--rms-max X]`:
  1. Select, then group by night.
  2. Insert a `processing_run` row with status `running`.
  3. For each night `N`, with `OUT = ROOT/N` and `OUT/calib`, run the stages as **subprocesses**
     of the normal CLI (`python -m robo43.cli.main reduce|astrometry|photometry`). The common
     flags `--config/--set/--np/--instrument` are passed through, so the database path and the
     file path run the same code. Each stage logs to `OUT/logs/<stage>.log`.
  4. Calibration pooling keeps scanning the archive night folders, exactly as for a file run.
     Those folders are the ingested raw frames (`raw_path`), and master inputs are tied back to
     database ids by file name. Calibration pooling uses `robo43.db.scanner.DbNightScanner` (`[db] calib_pool_from_db`, turned on by `db run`): the raw tables say which files are science frames and their headers are skipped; every other file is read as before, so the pools are identical, and a failed lookup falls back to reading every header.
  5. Ingest the masters and frames (§3.5), then set the run to `done` (or `failed` with the
     error) with its counts.
* `db ingest OUTDIR [--run-id]`: ingest existing products again. This is idempotent.

`db run --dry-run` prints the selection and the exact stage commands, and writes nothing.

### 3.5 Ingest: `db/ingest.py`

* **Masters:** `OUT/calib/master_bias.fits`, `master_dark_*.fits`, `master_flat_*.fits` and
  `mask.fits`. Each is upserted on `product_path`, its inputs are replaced by `IMCMB*`/`IMREJ*`,
  and `raw_id` is resolved.
* **Frames:** the rows of `OUT/proc_status.csv` whose raw `path` is in the selection, or is
  resolved through `primary_table.raw_path` when ingesting standalone.
  * Open the product read-only and take the SCI header plus the CATALOG header when present.
  * Map `BIASFIL`/`FLATFIL`/`DARKFIL`/`MASKFIL` to master ids.
  * In **one transaction per frame**:
    1. `UPDATE … SET is_current=false WHERE raw_id=:r AND config_hash<>:h`;
    2. upsert `processed_table` on (raw_id, config_hash);
    3. upsert `processed_photometry` on id.
* Upserts use `ON CONFLICT … DO UPDATE` through the `postgresql` and `sqlite` dialect inserts,
  so a re-ingest is idempotent.

## 4. Pipeline changes

### 4.1 Masters list their inputs

`calib/master.py::input_cards(accepted, rejected=())` returns:

* `IMCMBnnn` (IRAF convention) = basename of each frame combined;
* `IMREJnnn` = basename of each flat dropped by the level cut or the twilight scalability check.

It is applied in `build_master_bias`, `build_master_darks` and `build_master_flats`. The cards
change only the header, not the data or `PIPECFG`.

## 5. Tests

* **SQLite.** An in-memory engine with `ATTACH ':memory:' AS dev`, `PRAGMA foreign_keys=ON`,
  and stub `primary_table`/`splusinst` tables. It covers DDL, selection, ingest (synthetic MEFs
  from `tests/fixtures/synthetic_proc.py`), idempotent re-ingest, the `is_current` flip under a
  new config hash, the cascades of §2.7, and `db run --dry-run` with the subprocesses mocked.
* **DDL rendered for `postgresql`.** Assert CASCADE/RESTRICT/SET NULL, the CHECKs, the partial
  unique index and JSONB.
* **Masters.** `IMCMB`/`IMREJ` on synthetic bias and flat builds.
* **Live PostgreSQL** tests are marked `needs_db` and skipped unless `ROBO43_DB_URL` is set.

## 6. Live acceptance test

1. `robo43 db init` against lnadb `dev`.
2. `robo43 db list --instrume SPLUSINST --night 2025-11-07 --object MC0087 --filter R --limit 3`.
3. `robo43 db run` on the same selection into `/ssdsto1/data/mnt/robo43-db-test` (transient
   systemd unit).
4. Check with SQL:
   * 3 `processed_table` + 3 `processed_photometry` rows;
   * bias and R flat masters with input rows resolved to `raw_id`;
   * metrics equal the headers;
   * a second `db ingest` changes no row count;
   * the cascade, checked by deleting the raw row inside a transaction that is rolled back.
