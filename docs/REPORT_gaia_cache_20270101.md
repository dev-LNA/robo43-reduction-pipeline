# Persistent Gaia DR3 cache (2027-01-01)

## Why

The Copilot/relphot pilot night T80S 20261024 (MC0039, 64 frames) finished on
2027-01-01 02:58 with every frame `ZP_FAILED`: all 64 Gaia cone queries failed
(ESA jobs `ABORTED`, VizieR "Exceeded 30 redirects").  The photometry
calibration made one whole-field cone query (r ≈ 1.05 deg, G < 17) per run and
cached it only in that run's output directory, which delivery empties.  So every
run of a field queried Gaia again, and one bad day of the archive made a night
uncalibrated.

## State of the Gaia services on 2027-01-01 (probes)

| Query | Result |
|---|---|
| ESA ADQL cone r = 0.05 deg, G < 17 | OK, 131 rows, 14 s |
| ESA ADQL cone r = 0.25 deg | OK, 3079 rows, 10 s |
| ESA ADQL cone r = 0.50 deg and 1.05 deg | `ABORTED` by the archive after ~60 s |
| ESA ADQL `source_id` range of one HEALPix level-8 tile | OK, 847 rows, 4 s |
| ESA datalink XP continuous, 5 spectra | OK, 79 s |
| ESA datalink XP continuous, 50 spectra | no answer within 300 s; once "connection reset by peer" |
| VizieR CDS `viz-bin/votable` | HTTP 404 (other projects report this since mid-December 2026) |
| VizieR CfA mirror | 301 redirect to itself (the "30 redirects") |
| VizieR IDIA / NAO / IUCAA | no answer in 30 s |

The ESA web interface said "performing poorly and recovery investigations are ongoing".

## What was built (branch `gaia-cache`)

- `robo43.photometry.gaia_cache`: a cache under `photometry.gaia_cache_root`, shared by every run.
  - **Stars:** one FITS file per HEALPix level-8 tile (nested, ~0.23 deg, 0.052 deg²). The file is fetched as the tile's `source_id` range: Gaia ids carry their level-12 HEALPix index, so the range is exact and the archive answers it from its primary key. The tile records the G limit it was fetched with (`GMAX`) and is reused at any limit up to that. VizieR, the fallback, gets a cone around the tile, cut to the range.
  - **XP spectra:** one file per tile, one row per source asked for. A row holds either the DR3 continuous spectrum (coefficients as float64; errors and correlations as float32, as the archive gives them) or `HAS_XP` false, so no star is requested twice. Fetches go in batches, and each finished batch is stored at once, so an interrupted fill resumes where it stopped.
  - **Safety:** writes are atomic, under a per-tile lock, so parallel photometry workers never fetch a tile twice.
- **Calibration:** `calibrate_frame` / `query_gaia_cone` / `xp_synthetic_mags` take the cache when the root is set. A frame whose field is cached needs no network at all. XP synthetic magnitudes are computed locally with gaiaxpy from the stored spectra. A spectrum not fetched yet is tried again by a later frame rather than being recorded as missing.
- **`robo43 gaiacache`:** fills the cache ahead of a run.
  - Accepts `--center RA DEC --area 2`, which covers the half diagonal of a 2 deg² square, `--cone RA DEC R`, or products, using the same cone the calibration uses.
  - `--xp` adds the spectra brightest first, bounded by `--xp-hours` and `--xp-max`.
- **PIPECFG:** `gaia_cache_root` is not part of it (new `HASH_NEVER`). The default PIPECFG stays `01b48d103e163bfe`.
- **Dependency:** new `astropy-healpix` (already in the production venv).
- **Round trip:** stored spectra → gaiaxpy J-PLUS magnitudes are identical (max |Δm| = 0.0 over 12 bands) to the ones computed from the archive's own download.
- **Tests:** 17 new, offline. The full suite gives 1313 passed and 1 skipped. Ruff is at baseline 229.

## Initial fill: MC0039 (T80S 20261024)

Cache root: `/ssdsto1/data/gaia_cache`.

```
robo43 gaiacache --root /ssdsto1/data/gaia_cache --set photometry.gaia_catalog=esa \
  --center 76.9676 -68.3238 --area 2  <the 64 products>
```

- **Result:** 65 fields (2 deg² around the median pointing plus the exact calibration cone of each frame), 97 tiles at G < 17, all 97 fetched, 0 failed, in 916 s. Size 6.9 MB.
- **Completeness check:** in a 0.9 deg cone at (77.50, −68.50), the cache has 41,231 stars, and all 40,354 stars with G < 16.98 that relphot's own earlier Gaia query of this field holds are among them (0 missing). BP/RP are finite for 98.7 % of the stars and RUWE for 99.5 %.
- **XP spectra:** not filled. At ~16 s per spectrum (ESA datalink, 2027-01-01) the ~33,000 XP stars of a 2 deg² field would take days. The first delivery (T80S 20250610) used `ZPMETH = gaia_phot` on all 59 frames, i.e. the G/BP/RP transform without XP, so 20261024 is recalibrated the same way, with `gaia_xp_timeout_s = 0`. The XP fill runs later, separately: filling during a night's run would give its frames different XP star counts.

## One-frame check

I ran photometry on a scratch copy of the pilot product `VAR02-20261025-034953` with
`photometry.gaia_cache_root=/ssdsto1/data/gaia_cache` and `gaia_xp_timeout_s=0`, otherwise
the pilot config. It took 14 min for 417k sources, with no Gaia network query. The cache
answered the cone, and XP was skipped as intended.

| Card | Pilot (2026-12-31) | With the cache |
|---|---|---|
| ZPMETH | none | gaia_phot |
| PHOTOMET | F | T |
| ZP | 20.0 (instrumental) | 28.052 ± 0.001 |
| ZPRMS / ZPNSTAR | — | 0.037 mag / 989 |
| LIMMAG5 | — | 19.37 |
| FAILFLAG | 541312 (… ZP_FAILED) | 17024 (NO_DARK, NO_MASK, CALIB_BORROWED) |

Two invocation pitfalls came up:

- Global options (`--config`, `--set`, `--logfile`) must follow the subcommand. When they
  come before it, the subcommand's defaults silently replace them, and the first attempt
  ran with the default settings.
- `photometry` refuses inputs under `delivery.archive_root` ("delivered files are final").
