# Real-data check of the lnapgdb delivery products (contract v1.6 to v1.6.2), 2026-12-29

Code: main checkout `/home/herpich/Dropbox/robo43-reduction-pipeline` (editable install). `PIPEGIT` of
the products: `ac9f9b1` (T80S 20261024, all Cam1), `220d947` (T80S 20250610). No code was changed.

## Verdict

| check | result |
|---|---|
| A1 `_cat.fits` schema (§5), cards §4.1/§4.3 | PASS (ambiguity: `ASTR*`, `BUNIT` not mirrored) |
| A2 invertibility (§5a) | PASS |
| A3 aperture corrections | PASS for 3-12"; 1.5" marginal |
| A4 ZP, ZPPSF, LIMMAG5, PSF cards, FAILFLAG | PASS; `ZPMETH = XP` not exercised |
| A5 manifest (§2) | PASS except archived-manifest sha256 (bug 7) |
| A, defaults | FAIL: no frame gets an astrometric solution (bug 1) |
| B1 product structure (§5b) | FAIL in detail (bugs 3, 4, 5) |
| B2 invertibility (§5b) | PASS |
| B3 science regression | PASS, values unchanged |
| B4 manifest sequences and sha256 | PASS, except bugs 2, 3, 6 |

## Frames and runs

All image processing ran in transient units `realcheck-*` (MemoryMax 24G, swap 8G, one thread per
library, `--np 2`, `TMPDIR=/ssdsto1/data/mnt`); outputs under `/ssdsto1/data/mnt/realdata-check`
(deleted after this report). Database `dev`, read only (`db run` writes no rows).

- T80S 20261024, field MC0039 (LMC, crowded): raw ids 393761, 393762, 393764, 393727, 393742
  (3 x R 90 s, 2 x F660 290 s). First choice; `ac9f9b1`. Stopped before completion after the
  instruction to use lighter frames. 2 R frames reached calibrated catalogues (a third only an
  uncalibrated one); the F660 frames got neither.
- T80S 20250610, SPLUS-n05n45, G 33 s: raw ids 389346-389349 (less crowded, faster, lighter);
  `220d947`, so these carry the static bad-column mask (contract v1.6.2).
- Cam1 `/ssdsto1/data/mnt/cam1-test` (kept): 20260628 (16 frames), 20260717 (18), 20260213 (32),
  re-reduced because the old products lack `PRODUUID`/`RAWFILE`.

Commands (T80S):

    robo43 db run --schema dev --instrume SPLUSINST --night <night> --raw-id <id> ... \
      --outroot <out> --set astrometry.index_dir=/home/herpich/Documents/.astrometry --np 2
    # second pass, after 0 solutions with the defaults
    robo43 db run ... --stages astrometry,photometry --rms-max 0.6

Commands (Cam1): `robo43 reduce --np 2 --outdir <night> --calibdir <night>/calib <files_<night>.txt>`,
`robo43 polarimetry --np 2 --outdir <night> <night>/*_proc.fits`, `robo43 manifest <night>`, and one
`robo43 db run --instrume Cam1 --night 20260717 --object HD176425 --filter F2 --stages polarimetry`.

VizieR at CDS returned 404 for the whole session. On 20261024 the ESA fallback also failed (job
`ABORTED`): the two frames measured then were delivered uncalibrated as designed (`ZPMETH = none`,
`MAGSYS = INSTRUMENTAL`, `FAILFLAG` 541312, CAL columns NaN). Repeated with the Harvard mirror
(`vizier.cfa.harvard.edu`, set through a private `XDG_CONFIG_HOME`). On 20250610 the ESA cone search
worked. The Gaia XP query timed out every time, so every calibration is `ZPMETH = gaia_phot`,
`ZPNXP = 0`.

## A. T80S photometry

Calibrated catalogues checked: 2 (20261024, R) and 4 (20250610, G).

1. Schema: HDUs, column names, order, dtypes, `TUNIT` (`ct`, `ct/pix`) and `FLUXUNIT = electron`
   match; checksums clean; `PARNUUID == PRODUUID`; bias, flat and mask sha256 and UUIDs match the
   files; catalogue WCS against `RA_deg`/`DEC_deg` 0.0000". `NBADCOL = 24` on product and catalogue
   (20250610); 10-19 sources per frame carry `IMAFLAGS_ISO` bit 128.
2. Invertibility, all rows: `MAG_x` against `ZPINST`, `MAG_x_CAL` against `ZPSRC`/`ZPSRC_PSF`
   (max 1.7e-6 mag), `ZPSRC` rebuilt from the header (ZP, surface, colour term; max 9.6e-7 mag).
3. `APCORMT = empirical`, `APCORN` 431-441 (June) and 3259-3567 (LMC). `APCOR1..5`:
   June -1.45..-1.27, -0.40..-0.33, -0.098..-0.086, 0, +0.104..+0.110;
   LMC -1.135, -0.30..-0.29, -0.081..-0.077, 0, +0.082..+0.084.
   Median `MAG_APER_CAL_n + APCORn - MAG_PSF_CAL` on isolated SNR > 100 stars (239-250 June,
   13-14 LMC): June apertures 1-5: +0.037..+0.046, +0.015..+0.019, +0.002..+0.005, within 0.001,
   -0.006..-0.002. LMC: -0.006..+0.031, -0.006..+0.009, -0.001..+0.009, -0.005..+0.009,
   -0.016..-0.010. The 0.14-0.20 mag instrumental PSF-aperture offset is absorbed by
   `ZPPSF - ZP` (June +0.14, LMC +0.20).
4. Zero points:

   | night, filter | ZP | ZPPSF | ZPRMS | ZPNSTAR | LIMMAG5 |
   |---|---|---|---|---|---|
   | 20250610 G | 27.024-27.031 | 27.166-27.172 | 0.017-0.019 | 379-386 | 18.86 |
   | 20261024 R | 28.052-28.071 | 28.248-28.272 | 0.035-0.036 | 841-953 | 19.36-19.43 |

   Against Gaia `REFMAG` (June): `MAG_PSF_CAL` +0.002, `MAG_APER_CAL_4` +0.002,
   `MAG_AUTO_CAL` -0.06 (not corrected to the 6" reference aperture). Frame to frame (June, about
   190 stars): median below 0.003 mag, MAD 0.006-0.009.
   PSF: psfex 3.24.2; June `PSFNSTAR` 94-100, `PSFFWHM` 4.1-4.6 pix, chi2 1.14-1.16; LMC 1437-1599,
   3.56-3.57 pix, 2.65-2.85.
   `FAILFLAG`: 16512 (`NO_DARK`, `CALIB_BORROWED`) on June; 17024 (plus `NO_MASK`) on LMC R;
   49280 (plus `ASTROM_FAILED`) for unsolved June frames.
5. Manifest (20250610): top, pipeline, run, master and frame keys complete; master, product and
   catalogue sha256 and UUIDs match; `config_hash` 074615ed0e84fb0e equals `PIPECFG`;
   `source_schema = dev`; `instmode = PHOTOMETRY`; unsolved frames have `catalog: null` and
   `photometry: skipped`; the previous manifest is archived in `manifests/`.

## B. Cam1 polarimetry

Six sequence products.

1. HDUs `PRIMARY` (empty), `POLSRC`, `POLAPER`, `POLFRAME`, `POLPOS`; contract columns present and in
   order for successful sequences; checksums clean; identity, provenance and version cards present;
   `FLUXUNIT electron`; `QUREF`/`TH0REF = default`; `POLFRAME` rawfile, product_uuid and exptime
   match the inputs. Failures: bugs 3, 4, 5.
2. q, u, sigmas, P, p_err, p_debiased, theta, theta_err and sigma_photon recomputed from `POLPOS`
   plus cards agree to 6e-16 or better, ln k to 1e-6; `flux_e` is the mean over finite positions;
   `POLSRC` equals `POLAPER` at the chosen aperture. Also passes with non-zero q_inst, u_inst, their
   errors, theta0 = 30, sign -1 (HD 110984 P = 5.434 +/- 0.044 %, theta = 31.08) and with
   `retarder_cam1 = quarter` including v and sigma_v (P = 10.997 +/- 0.053 %).
3. Against `REPORT_polarimetry_cam1_20261228.md`:

   | target | P (%) | theta (deg) |
   |---|---|---|
   | HD 110984 F2 | 5.544 +/- 0.032 | 177.91 +/- 0.16 |
   | HD 176425 F2 | 0.080 +/- 0.037 | 83.41 |
   | HR 3708 F1 | 2.872 +/- 0.023 | 146.62 |
   | HR 3708 F2, F3, F4 (saturated, flagged) | 1.79 +/- 1.01, 0.15 +/- 1.20, 1.06 +/- 1.22 | |

4. Sequence entries, sha256 and UUIDs match. Forced failure (`polarimetry.min_pairs_sparse=1000`):
   `STATUS FAILED`, `FAILFLAG` 33554432 (bit 25), listed in the manifest. Failed `--clobber` attempt
   over a good product keeps the product and lists the attempt with null uuid/path/sha256.
   Superseding moves the old file to `superseded/<PRODUUID>/` and lists it. Re-running `reduce`
   gives a clean `PRODSUPR` chain; truncated and garbage inputs give `FAILFLAG` 2 and 1.

## Bugs

1. **High. Default `astrometry.rms_max_arcsec = 0.3` rejects every T80S frame tried.**
   `data/config.default.toml:26`, `astrometry/solve.py:378`. 20261024: 0/5, residuals 0.358-0.440";
   20250610 (sparse): 0/4, 0.365-0.400". Unsolved frames get no catalogue. With `--rms-max 0.6`
   (the value `[forced]` already uses) all attempted frames solve (5/5, 4/4; 0.345-0.407", about
   140 matches). `astrometry.refine_with_gaia` (`config.py:138`, toml line 27) is read nowhere.
   The cause of the residual floor was not investigated.
2. **Medium-high. Manifest `frames[].instmode = PHOTOPOLARIMETRY` for Cam1**, outside the §2.2 enum.
   `products/manifest.py:297-301`; the alias map exists in `db/ingest.py:458-470` and is not used.
   Failed frames default to `PHOTOMETRY` even if polarimetric. Reproduce: `db run` or
   `robo43 manifest` on 20260717.
3. **Medium. Polarimetry `INSTRUME = cam1`** (profile key) instead of the input's `Cam1`; manifest
   `sequences[].instrume` disagrees with the top-level `instrume`. `polarimetry/stage.py:768` and
   `:583`; `InputInfo` (`:127`) does not carry `INSTRUME`.
4. **Low. Polarimetry `TUNIT` is `count` / `count pix-1`**, contract says `ct` / `ct/pix`.
   `polarimetry/product.py:47`, `:80-86`, `:95`.
5. **Low-medium. A failed sequence's `POLSRC` lacks `r_centre` and `target`**, so its schema differs.
   `polarimetry/product.py:52-59` (`SOURCE_COLUMNS`); added only with rows, `stage.py:557`, `:568`.
6. **Medium-low. `polarimetry --outdir <outroot>` loses failed attempts in the manifest.** The status
   CSV goes to `<outroot>/` (`cli/polarimetry.py:180`) while products go to `<outroot>/<night>/`;
   `robo43 manifest <outroot>/<night>` then reports the old product as ok. `db run` is unaffected.
7. **Design, low-medium. Archived manifests stop matching the files.** §2 tells a late loader to load
   every file in `manifests/`, but in-place stages rewrite `_proc.fits` (§6.5): all 4 product sha256
   of the archived June manifest no longer match. Reprocessing that moves a file to `superseded/`
   leaves the archived path pointing at the new file.

Fix suggestions (not applied): raise the default to 0.6 or find the residual floor; apply
`_INSTMODE_ALIASES` in `_frame_entry`; carry `INSTRUME` in `InputInfo`; use `ct`; add the two columns
to `SOURCE_COLUMNS`; write the status CSV in the night directory; state in §2 that only the newest
entry per path is verifiable.

## Minor and ambiguities

- `_cat.fits` primary lacks `ASTR*` and `BUNIT`: §4.1 says mirrored, §5 lists identity and §4.3 cards.
- Manifest masters `exptime`/`ccd_temp` are null (master headers carry neither); a reused archive
  flat without `IMCMB` has `inputs: []`; mask `n_cold` null.
- The XP failure warning has an empty reason (`photometry/gaia_zp.py:673`, timeout exception).
- When XP is unavailable each frame waits the 300 s timeout; dithered frames do not share the Gaia
  cache (key from the frame centre), so each queries again.
- A failed attempt over a good product is listed; the kept product has no separate entry (§2.3
  wording allows either reading).
- `PIPECFG` does not change when `db run` re-runs astrometry with `--rms-max`; only `run.command`
  records it.

## Cost

| run | time | memory |
|---|---|---|
| June reduce, 4 frames | about 10 min calibrations, 5.4 min science | peak RSS 17.3 GB (parent); unit at the 24G cap |
| June astrometry | 37 s for 4 frames | 234 MB |
| June photometry | 12.3 min for 4 frames, about 10 min of it XP timeouts | unit peak 13.8G |
| LMC reduce, 5 frames | about 14 min | peak RSS 16.7 GB, 5.8 GB swap |
| LMC photometry | 10.5-14 min per frame | about 10 GB per worker |
| Cam1 reduce | - | peak RSS 0.6-2.2 GB |
| Cam1 polarimetry | 5-12 s per sequence | about 300 MB |

Product sizes per frame: `_proc` 1.3 GB; `_cat` 1 MB (June), 141-146 MB (LMC).
The parent's 17 GB in `reduce` (with `max_memory_mb = 2048`) was not root-caused.

## Not verified

- XP zero points (`ZPMETH = XP`): the ESA archive query timed out throughout.
- Narrowband (F660) calibration: stopped before completion, and June 2025 has only G.
- Very high `NSOURCES` on LMC (about 430 000 at detection threshold 1.5) was not examined.

## Fixes (realdata-fixes branch)

On `220d947`, not committed. Bugs 1, 4, 5 and 6 are fixed; 2 and 3 are deferred until the lnadb
legacy survey is done; 7 is not addressed here. No real frames were processed: the checks are
synthetic tests.

* **Bug 1.** `[instrument.astrometry] rms_max_arcsec` is a new profile key, set to 0.6 in
  `t80s.toml` only. It replaces the built-in 0.3; a value from a config file, the environment,
  `--set` or `--rms-max` wins (`Settings.astrometry_for`). `coadd` and `colour` use the same limit
  (`rms_limit`), so frames that now solve are not then rejected. `config show` still prints 0.3.
  Tests, in `tests/test_profile_rms_max.py`: `test_only_t80s_sets_a_limit`,
  `test_profile_replaces_only_the_built_in_default`,
  `test_profile_limit_leaves_hash_and_dump_alone`,
  `test_astrometry_cli_uses_the_effective_limit`, `test_coadd_limit_follows_the_profile`,
  `test_coadd_accepts_t80s_frames_above_the_default`.
  `astrometry.refine_with_gaia` is still read nowhere (not implemented).
* **Bug 4.** Electron fluxes are written with `TUNIT` `ct` and `ct/pix`; `adu` is unchanged.
  Test `test_electron_fluxes_are_written_as_ct`. The contract (section 5b) already said `ct`.
* **Bug 5.** `r_centre` and `target` are part of the `POLSRC` schema, so failed sequences have
  them. Test `test_failed_and_successful_products_share_the_source_schema`.
* **Bug 6.** `polarimetry` writes one `polarimetry_status.csv` per night directory, next to that
  night's `polarimetry/`; with `--outdir <outroot>` there is no longer one in `<outroot>`. `db run`
  uses the night directory, so its path is unchanged. Tests
  `test_outroot_run_reports_failed_attempts_in_the_night_manifest` and the updated
  `test_recovers_injected_polarisation_and_checks_sparse_field`.

Full suite: 1160 tests, 1159 passed, 1 skipped (`test_live_connection`, no `ROBO43_DB_URL`),
0 failures, 0 errors. `ruff` reports the same messages as before the change.

`PIPECFG`: the default is unchanged (`01b48d103e163bfe`, `POLCFG` `e6f634e3d201a27c`). T80S is
unchanged too, because the profile value is not part of the hashed settings. So
`db run --unprocessed` does not reselect T80S frames already recorded under that hash, and the
limit used is not recorded in the headers.

Sequence products written before this change keep `count` and, if failed, the shorter `POLSRC`,
until they are re-run with `--clobber`.
