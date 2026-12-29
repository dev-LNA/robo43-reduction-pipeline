# Staged delivery (contract v1.7), 2026-12-29

Branch `delivery` (worktree `/home/herpich/robo43-wt/delivery`, from main `2179281`). Nothing
committed, pushed or tagged.

## Design

- `[delivery]` settings: `staging_root` (default `/ssdsto1/data/tmp/robo43-staging`), `archive_root`
  (no default), `tag` (default true). Not in `PIPECFG`; the default stays `01b48d103e163bfe`.
- With `archive_root` set, stages work in `<staging_root>/<instrument>/<night>` and refuse to touch
  the archive or to change files in place outside staging. Without it, behaviour is unchanged.
- `products/delivery.py`: `deliver_night`, run by `db run` after photometry or polarimetry, or by
  `robo43 deliver <night>`. Order: check the staging manifest against the files, the settings and
  the profile; check frozen code; write the snapshots; tag; write `.partial` files and verify all of
  them; rename; write the archive manifest; clean staging.
- Images: `.fits.fz`, float HDUs RICE_1 q=16 `SUBTRACTIVE_DITHER_2` seeded by checksum, integers
  lossless. Determinism also needed a fixed gzip mtime and fixed CHECKSUM/DATASUM comments.
- Re-run: from raw in staging; new `PRODUUID`, `PRODSUPR` = replaced; the old archive file is
  deleted after the new one is verified. The masters and cold-pixel maps of the last delivery are
  copied back into staging, unpacked and reused (`delivery.reuse_masters`, default true; kept as
  the default by the user).
- Masters (decision: lossless fz): when a master is built in staging, `calib/seal.py` also writes
  `<name>.<sha8>.fits.fz` beside it (GZIP_2 unquantised for floats, RICE_1 for integers, tables
  unchanged), verified against the working file and paired with it by modification time. Products
  record that file's name and sha256 at reduction, and delivery copies it byte for byte. So
  nothing is rewritten at delivery, the reduction code still reads `<name>.fits`, and a restored
  master names the same archived file. Rejected: compressing at delivery (would mean rewriting the
  cards of every product and catalogue), and `.fits.fz` as the working format (every master
  reader and glob would change).
- Refusal (decision): a new version without the catalogue, zero point or astrometric solution the
  delivered one has stays in staging with its masters; the rest of the night is delivered; the
  manifest lists it under `refused`; exit status is non-zero; `--force-replace` overrides.
- `superseded` lists every replaced version: `uuid`, `kind`, `path`, `sha256`, `superseded_by`,
  `file_state` (`deleted`; `kept` for masters).
- Reproducibility: `configs/<PIPECFG>.toml`, `configs/pol-<POLCFG>.toml`,
  `profiles/<INSTPSHA>.toml` (write once); `INSTPSHA` on products and catalogues.
- Frozen code: clean `src` and `pyproject.toml`, `PIPEGIT` = HEAD, HEAD on a branch of `origin`;
  annotated tag `deliver/<short sha>` created and pushed. `--allow-unfrozen` marks
  `"frozen": false` and never tags.

## Decisions taken where the brief was silent

1. `<instrument>` is the profile name.
2. A product's `PIPEGIT` must equal the running commit, not only be on `origin`.
3. A failed tag push blocks the delivery.
4. The configuration snapshot holds the hashed science sections only (the other sections vary per
   run and may carry a database URL). `astrometry.rms_max_arcsec` is left out when not set, so that
   the profile's value applies on reload.
5. An archived master is never overwritten or deleted, so a replaced one is listed with
   `file_state` `kept`, not `deleted`.
6. `ERR` and `WEIGHT` are quantised like `SCI`.
7. Status CSVs, logs and the change log stay in staging.
8. A new version without a catalogue deletes the old catalogue; a failed polarimetry attempt never
   replaces an `OK` product; a delivered frame needs `--clobber` to be redone; `--rms-max` is
   refused with delivery on.
9. A run with a failed stage, or without photometry or polarimetry, stays in staging.
10. The manifest schema name stays `robo43-manifest/1`; only archive manifests are deliveries.
11. A re-run reuses the delivered masters instead of building them again (added after the first
    real-data re-run, below; confirmed by the user).
12. A lost catalogue is refused like a lost zero point or astrometric solution. A polarimetry
    sequence using a refused input is held back with it.
13. A product naming a master (`*SHA`) that is not in the delivery is not delivered.

## Tests

- Full suite in the worktree: 1204 tests, 0 failures, 0 errors, 1 skipped (baseline 1160).
- `tests/test_delivery.py`: 44 tests. No test can run `git`: the call is replaced by an assertion,
  and the tag function is mocked.

## Real data, first pass (masters archived uncompressed)

T80S 20250610, SPLUS-n05n45, G 33 s, raw ids 389346-389348, lnadb `dev` (read only), in the
transient unit `robo43-delivery-test` (MemoryMax 32G, one thread per library, `--np 2`), staging and
archive under `/ssdsto1/data/tmp/delivery-test`, `--allow-unfrozen`, tagging off.

| step | time |
|---|---|
| reduce + astrometry, 3 frames (masters built) | 962 s |
| photometry, 3 frames | 742 s |
| compression of one product | 10.5 s |
| deliver (3 products, 3 catalogues, masters, with read-back) | 49 s |
| `db run --clobber` of one frame, masters rebuilt | 1086 s |
| the same, delivered masters reused | 548 s |

Reduction peak RSS 17.3 GB; unit memory peak 23.5 GB (first run).

- Sizes: `_proc.fits` 1,362.5 MB to `.fits.fz` 223.3 MB (factor 6.1); `SCI`, `ERR`, `WEIGHT` 4.65,
  `DQ` 125. Catalogues unchanged (1.0 MB).
- Compressing the same product twice gave identical bytes.
- Decompressed against staged: `SCI`, `ERR`, `WEIGHT` within 0.502 of the quantisation step
  (largest `SCI` difference 1.54 e-), zeros exact, NaN unchanged, no lossless rows; `DQ` exact; no
  header card lost or changed; `HISTORY` kept.
- CHECKSUM/DATASUM verified on all 27 HDUs of products and catalogues; manifest paths and sha256 of
  all 9 files match; no staging path in any delivered header; `INSTPSHA` on the catalogues; the
  configuration snapshot reloads to the same `PIPECFG`; no `.partial` left.
- Astrometry 0.36-0.37" (profile limit 0.6"), ZP 27.024-27.031 (`gaia_phot`), 2871-2975 sources,
  as in the v1.6.2 check.
- Frames are `degraded` because the night has no darks.
- Re-run of one frame from raw (`db run --clobber`, which also delivered): new `PRODUUID`,
  `PRODSUPR` = the old one, product and catalogue under `superseded`, the old files replaced, the
  other two products untouched, the earlier manifest kept in `manifests/`. Its pixels differ from the
  first run's staged product by the quantisation error only; `ASTRRMS`, `ZP` and source count are
  unchanged.
- That re-run rebuilt the masters: same pixels, new `PRODUUID` and `CHECKSUM`, so a second full set
  (2.5 GB: bias 1.02, flat 1.02, mask 0.34, cold pixels 0.09) went into the archive. With
  `restore_masters`, a further re-run restored the 3 listed masters, reused them and added no file
  to `calib/`. The cold-pixel map (delivered but not listed in the manifest) was added to the
  restore afterwards; a direct call on the same test archive restored all 4 files.
- Test data under `/ssdsto1/data/tmp/delivery-test` deleted afterwards.

## Real data, lossless masters (same night, raw id 389346)

Transient unit `robo43-delivery-test3`, same settings as above; `db run` reduce and astrometry,
`robo43 photometry`, `manifest`, `deliver`, then `db run --clobber` of the same frame.

| step | time |
|---|---|
| reduce + astrometry, 1 frame (masters built and sealed) | 899 s |
| photometry | 364 s |
| deliver | 18 s |
| `db run --clobber`, delivered masters restored | 549 s |

| master | working `.fits` | archived `.fits.fz` | factor | sealing |
|---|---|---|---|---|
| bias | 1021.0 MB | 197.9 MB | 5.16 | 20 s |
| flat G sky | 1021.0 MB | 775.6 MB | 1.32 | 82 s |
| mask | 340.3 MB | 2.0 MB | 172 | 0.6 s |
| cold pixels | 85.1 MB | 1.3 MB | 68 | 0.3 s |

- Total 2,467 MB to 977 MB. Sealing the same file again gave identical bytes.
- `BIASSHA`/`BIASFIL`, `FLAT*`, `MASK*` of the product and the catalogue match the archived files
  and the manifest master entries (bias and flat also their `HISTORY` sha256 lines); each archived
  name carries the first 8 of its sha256; checksums verify.
- Re-run: the 4 masters restored (pixels identical to the originals built in the first run), no new
  file in `calib/`, and the delivered `SCI`, `ERR`, `DQ`, `WEIGHT` identical to the first delivery.
- `superseded` listed the product and the catalogue, with the old path and sha256 of the first
  manifest, `file_state` `deleted`.
- Test data deleted afterwards.

## Gaps

- The branch is not on `origin`, and local `main` (`2179281`) is one commit ahead of `origin/main`:
  a frozen delivery from this code is refused until it is pushed. The tag path ran only mocked.
- A frame processed from a dirty tree that is later stashed is not detected (no dirty flag is
  stamped), and astrometry and photometry do not stamp their own commit.
- Bit-for-bit reproduction of a superseded product is not guaranteed: rebuilt masters, pooled
  calibrations, the Gaia service, the astrometry index and external tool versions.
- The refusal was exercised by unit tests only, not on real data.
- Master headers name each other by working name (`BIASFIL = master_bias.fits` in a flat,
  `COLDPIX`), not by the archived name.
- `flat_master_roots` pointed at an archive would find no flats (`*.fits.fz`); the T80S profile
  points at the legacy tree.
- A night delivered by the earlier code of this branch (uncompressed masters) is not handled; none
  exists.
- A change in how masters are built does not rebuild them on a re-run: use
  `--set delivery.reuse_masters=false`.
- Gaia cache, logs, earlier manifests and `.prev` status files stay in staging; nothing prunes them.
- A tag push from a systemd unit needs `SSH_AUTH_SOCK` or a key usable without a prompt.
- lnapgdb has to implement the skipping of out-of-date older manifests (contract §1).
- Not run on real data: polarimetry delivery, Cam1 or ROBO43, the loader call.
- With `archive_root` set, `db run --outroot` is refused: scripts that pass it need changing.
