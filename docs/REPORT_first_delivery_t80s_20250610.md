# First real frozen delivery: T80S 20250610 (2026-12-31)

The first production delivery of robo43 to the lnapgdb archive: every science frame of one sparse
T80S night, reduced from raw with the release v0.6.0 and delivered to
`/mnt/sto01/processed/t80s/20250610` for lnapgdb's load-rate test.

## Run

- Code: v0.6.0 = `ff1e036`, production checkout and venv `/home/herpich/py313`, frozen (clean
  `src/`, HEAD on origin). Tag `deliver/ff1e036` pushed to origin by the delivery.
- Command (systemd unit `robo43-delivery-20250610`, MemoryMax 48G, 2 threads per library):

      robo43 db run --config config/lna-production.toml --raw-schema dev --instrume SPLUSINST \
        --night 20250610 --set astrometry.index_dir=/home/herpich/Documents/.astrometry \
        --set db.loader_command= --np 3 --clobber

- Selection: lnadb `dev` (read only), 59 frames, SPLUS-n05n45, G, 33 s. The `raw` schema has no
  T80S tables. Masters from the database calibration pool (the raw night has science frames only).
- Loader off on purpose: lnapgdb loads the manifest itself to measure its load rates.
- First attempt stopped by the user during astrometry (reduce of 59 frames with masters built:
  38 min); nothing was delivered. The run reported here is the full rerun with `--clobber`, which
  reused the staged masters. Ran alongside a one-frame relphot pilot and lnapgdb's raw-stamp
  backfill (NFS reads); neither slowed it visibly.

| step | wall time |
|---|---|
| reduce, 59 frames (masters reused) | 31 min |
| astrometry | 13 min |
| photometry | 134 min (about 6.8 min per frame per worker) |
| manifest | 5 min |
| delivery: compress, stamps, archive write, read-back, tag | 34 min |
| total | 3 h 37 min |

Unit memory peak 49.1 GB (cgroup, page cache included; limit 51.5 GB).

## Result

- `run done: 0 reduced, 59 degraded, 0 failed of 59`. Degraded = `NO_DARK` + `CALIB_BORROWED`
  (the night has no darks and no calibrations of its own), as expected.
- Astrometry: 59/59 solved, RMS 0.32-0.40" (T80S limit 0.6"). Photometry: ZP 27.024-27.077,
  2819-3977 sources per catalogue. No WARNING or ERROR in the run log.
- Archive (14 GB): 59 `_proc.fits.fz` (mean 223 MB), 59 `_cat.fits` (1.2 MB), 59 thumbs and 59
  previews (0.7 MB), `calib/` with master bias, master flat G, mask and the `coldpix` map
  (archived, not listed, as the contract says), `manifest.json`; `configs/074615ed0e84fb0e.toml`
  and `profiles/<INSTPSHA>.toml` at the archive root.
- Manifest: `frozen` true, `delivery.tag` `deliver/ff1e036`, `refused` [], no `warnings`, 59
  frames with product, catalogue and stamps, 3 masters with metrics, no sequences or superseded.
  The sha256 of all 239 listed files match.
- Headers: all 59 products carry `PIPENAME` robo43, `PIPEMODE` photometry, `PIPEVER` 0.6.0,
  `PIPEGIT` ff1e036, `PIPETAG` deliver/ff1e036; masters `PIPEMODE` calibration, no `PIPETAG`; no
  staging path in any product or catalogue header.
- Stamps: 59/59 north-up, 8-bit greyscale, tEXt with PRODUUID and the pipeline cards.

## Load into lnadb (by lnapgdb, reported by LNADB)

Loaded into schema `dev` with no issues: manifest `a25e081a`, 59 frame rows (all matched to raw
frames by `raw_path`), 3 masters, 59 catalogues, 194,419 sources, 2 pipeline-version rows
(calibration and photometry 0.6.0), 118 stamp files verified. Dry run 8 s, load 12 s; a second load
reports nothing to do. Sources in partition `dev.processed_source_202506` (78 MB); a 60" cone
search takes 0.6 ms.

## Findings

1. `PIPECFG` is `074615ed0e84fb0e`, not the default `01b48d103e163bfe`, because
   `astrometry.index_dir` (a local path) is part of the hashed configuration. Moving the index
   directory would change `PIPECFG` without changing the science. Not changed here; worth deciding
   whether `index_dir` should leave the hash.
2. Photometry dominates (62 % of the run). A full T80S night of 59 sparse frames takes about
   3.5 h with `--np 3`; crowded fields will take longer.

The staging copies (80 GB) and the run's scratch files were removed after this report.
