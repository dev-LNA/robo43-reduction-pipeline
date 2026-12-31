# robo43 → lnapgdb processed-data contract

Version 1.9.1 (draft for implementation), 2026-12-31; 1.1 adds lnapgdb's review: `RA_deg`/`DEC_deg`,
uniform flux unit, manifest `source_schema`; 1.2 fixes the PSF columns (per-frame PSF at detected
positions; per-night forced PSF stays in relphot for now); 1.3 adds `manifests/`, `ORCMB`/`ORREJ`, RAWFILE
from the raw header's `FILENAME` card; 1.4 makes the calibration invertible from the product alone
(cards `ZPINST`, `ZPCOLNM`, `ZPPCOLB`, `ZPPCOLC0`, `ZPPSnn` and the surface cards on the catalogue;
columns `ZPSRC`, `ZPSRC_PSF`, `BP_RP_ZP`; `MAG_AUTO_CAL` is now the calibrated `MAG_AUTO`; §5a, §5b);
1.5 adds the per-frame aperture correction cards `APCOR1`..`APCOR5`, `APCORE1`..`APCORE5`, `APCORN`,
`APCORMT` (§4.3, §5a; no column changes); 1.6 delivers the polarimetry product (§5b: table `POLPOS`,
`FLUXUNIT`, input provenance, identity cards, instrumental-polarisation uncertainties, versioning),
its manifest entry (§2.3) and the names of `FAILFLAG` bits 24-31 (§3); 1.6.1 states the in-place
stage rule and that delivered files are final (§6.5, §6.6); 1.6.2 adds `NBADCOL` and lists the
DQ bits behind `IMAFLAGS_ISO`, including `BAD_COLUMN` from the instrument profile's static column
list (§4.1, §5; no column changes); 1.7 adds the staged delivery (§1, §6): processing in a staging
area, `_proc.fits.fz` in a permanent archive, re-runs from raw with the replaced file deleted,
kept settings and instrument profiles, frozen code, masters archived as lossless fz, and no
replacement by a version that lost calibration (manifest `frozen`, `delivery`, `refused`,
per-product `config` and `profile`, card `INSTPSHA`; it replaces the in-place and `superseded/`
rules of 1.6.1; no column changes); 1.8 adds lnapgdb's requests R3 and R4: a replaced version that
belongs to a release is moved to `superseded/<uuid>/` instead of deleted, and nothing is deleted
when `processed_pinned` cannot be read (§6.7; `file_state` `superseded`, `moved_to`, manifest
`warnings`), `db run --reprocess-queue` processes what `processed_reproc` asks for (§6.12), raw
files listed in `raw_problem` are not selected (§8) and are left out of every master `robo43 reduce` builds when a database is
configured, and `db init` / `db ingest` are removed, so
robo43 writes no table (no column changes); 1.9 names the code behind every product: cards
`PIPENAME`, `PIPEMODE` and `PIPETAG`, `PIPEVER` from the release tags instead of the package
version, the same in the manifest (frame `metrics`, and new `metrics` on sequence and master
entries), the request for a pipeline-version table (§4.0, §8a), and two PNG quick-view stamps of
every delivered product (§1.1; manifest `stamps`, `superseded` kind `stamp`; no column changes);
1.9.1 adds `name` to every sequence entry, so attempts that wrote nothing can be told apart
(lnapgdb's request; §2.3).
Decided by the user: robo43 delivers files;
lnapgdb loads them and is the only writer of processed, calibration and photometry rows. robo43
only reads: `primary_table` to select frames and the loader's tables of §8. One batch = one delivered night (or run), closed by
its manifest; robo43 calls lnapgdb's loader (working name `load-processed <manifest>`) once,
after the manifest is written. Until that entry point exists robo43 only writes the manifest.

Paths in this document are absolute in the delivered files, like `primary_table.raw_path`.
`★` marks items that robo43 does not produce yet (to be built under this contract).

## 1. Layout of a delivered night

Delivered files live in the permanent archive, `delivery.archive_root` (no default; a path in
robo43's configuration):

```
<delivery.archive_root>/
    configs/<PIPECFG>.toml          # the settings behind PIPECFG; written once, never deleted
    configs/pol-<POLCFG>.toml       # the [polarimetry] settings behind POLCFG, likewise
    profiles/<INSTPSHA>.toml        # the instrument profile file used; never deleted
    <instrument>/<YYYYMMDD>/
        manifest.json               # written last, atomic rename; the batch is complete when it exists
        manifests/<manifest_uuid>.json  # every earlier manifest of the night, kept when a new run replaces manifest.json
        <raw stem>_proc.fits.fz     # one processed product per raw frame (MEF, fz-compressed)
        <raw stem>_proc_thumb.png   # quick-view stamp of the product, longest side <= 256 px (§1.1)
        <raw stem>_proc_preview.png # the same, <= 1024 px
        <raw stem>_cat.fits         # per-frame source catalogue (astrometry-solved frames only)
        calib/[cfg_<key>/]<name>.<sha8>.fits.fz  # masters and cold-pixel maps, lossless fz; never rewritten
        polarimetry/<object>_<filter>_<first raw stem>_pol.fits      # per-sequence polarimetry (§5b)
        superseded/<uuid>/<name>    # replaced versions that are kept (released ones, §6.7), with their stamps
```

`<instrument>` is the instrument profile name (`t80s`, `robo43`, `cam1`). The stages work in
`<delivery.staging_root>/<instrument>/<YYYYMMDD>/` (default root
`/ssdsto1/data/tmp/robo43-staging`), which also holds the status CSVs and `logs/`; nothing there
is part of a delivery and lnapgdb never reads it.

Each run's `manifest.json` lists only the frames that run processed; when a later run writes a new
one, the previous manifest is first copied to `manifests/<its manifest_uuid>.json`. A loader that
has fallen behind loads every manifest in `manifests/` it has not loaded yet, then `manifest.json`,
in `created_utc` order. An older manifest may name a file that a later one replaced: an entry whose
file is gone, or whose `sha256` no longer matches, is out of date and is skipped.

In a polarimetry file name `<object>` is the normalised object name (lower case, without spaces,
`_` or `-`), `<first raw stem>` is the name of the sequence's first input product without `_proc`
and the extension, and characters outside `A-Za-z0-9.+_-` are dropped.

The archive holds one current version of every product. A reprocessing that FAILS leaves the
delivered product in place (its manifest entry reports the failed attempt and points to the product
that stays current); a successful one replaces it, and the old file is deleted, or moved to
`superseded/<uuid>/` when it belongs to a release (§6.7).

Without `delivery.archive_root` robo43 writes a night under `<outroot>/<YYYYMMDD>/` and changes it
in place, as before 1.7. Such a manifest has no `frozen` key and is not a delivery under this
contract.

### 1.1 PNG stamps

For a quick view on the LNA website and portal, every delivered `_proc.fits.fz` (imaging and
polarimetry frames alike) has two PNG stamps beside it, `<raw stem>_proc_thumb.png` (longest side
<= 256 px) and `<raw stem>_proc_preview.png` (<= 1024 px). Masters, catalogues, polarimetry
sequences and raw frames have none.

* Made at delivery from the delivered `.fits.fz`, so they show the archived pixels. Image only:
  8-bit greyscale, no axes, text or colour bar.
* Downsampled by the mean of integer blocks (factor = longest side / size, rounded up; the last
  block of a row or column may be partial). A smaller frame is not enlarged. Non-finite pixels and
  pixels with DQ `NO_DATA` or `BAD_COLUMN` are left out of the mean; a block with none left is
  shown at the sky level.
* Stretch, per stamp: `sky` and `sigma` are the 3-sigma-clipped median and standard deviation of
  the downsampled image; black = `sky - 1 sigma`, white = the 99.8th percentile but at least
  `sky + 20 sigma`, asinh with softening `2 sigma`.
* Orientation `north-up` (north up, east left) when `ASTRSOLV` is true, reached only by flips and
  90-degree turns (the nearest of the eight; no resampling); else `native`, the stored array with
  its first row at the bottom, as FITS viewers show it.
* PNG `tEXt` chunks: `PRODUUID`, `PIPENAME`, `PIPEVER`, `PIPEGIT`, `PIPETAG` (the product's cards,
  each when present), `STRETCH`, `ORIENTATION`. No time stamps: equal input gives equal bytes.
* Like the product they are written once and final, and they share its fate when it is replaced:
  deleted, or moved to `superseded/<uuid>/` when it is released (§6.7).
* A stamp that cannot be made does not hold the delivery back: the frame's `stamps` is null and
  the manifest has a `warnings` entry. `delivery.stamps = false` switches stamps off (not part of
  `PIPECFG`).

**For lnapgdb:** the stamps of a product belong with its `processed_table` row (the frame entry's
`stamps`, replaced with the product). A bad stamp is only an issue to report to robo43, never a
reprocessing request.

## 2. manifest.json (schema `robo43-manifest/1`)

```json
{
  "schema": "robo43-manifest/1",
  "manifest_uuid": "uuid4",
  "created_utc": "2026-12-28T21:14:03Z",
  "night": "20251107",
  "source_schema": "dev",
  "instrume": "SPLUSINST",
  "telescop": "T80S",
  "outdir": "/abs/<archive_root>/t80s/20251107",
  "complete": true,
  "frozen": true,
  "delivery": {"tag": "deliver/c344964", "staging_dir": "/abs/<staging_root>/t80s/20251107"},
  "pipeline": {"name": "robo43", "version": "0.6.0.post3+gc344964", "git": "c344964",
               "config_hash": "99ad2f5a12cc2f2b", "instrument_profile": "t80s",
               "profile_version": "…"},
  "run": {"started_utc": "…", "finished_utc": "…", "host": "…",
          "stages": ["reduce", "astrometry", "photometry"], "command": "robo43 db run …"},
  "failflag_bits": {"0": "HEADER_UNREADABLE", "1": "PIXELS_UNREADABLE", "…": "…"},
  "masters": [ { …master entry, §2.1… } ],
  "frames":  [ { …frame entry, §2.2… } ],
  "sequences": [ { …polarimetry sequence entry, §2.3… } ],
  "superseded": [ {"uuid": "…", "kind": "product|catalog|sequence|master|stamp", "path": "…/<file>",
                   "sha256": "…", "superseded_by": "uuid", "file_state": "deleted|kept|superseded",
                   "moved_to": "…/superseded/<uuid>/<file>"} ],
  "refused": [ {"rawfile": "…", "rawpath": "…", "current_product_uuid": "uuid",
                "lost": ["zero point"], "staged": "…/<file>"} ],
  "warnings": [ "…" ]
}
```

`frozen` is false only for a test or development delivery made with `--allow-unfrozen` (§6.9):
the loader refuses it in production. `delivery.tag` is the git tag of the delivering code (null
when tagging was switched off or the delivery is not frozen). `superseded` lists **every old version
this delivery replaces**: `uuid` (its `PRODUUID`, or `CATUUID` for a catalogue), `path` and
`sha256` (where its file was in the archive and what it held; the path usually holds the successor
now), `superseded_by` (the `uuid` that replaces it; null for a catalogue that has no successor) and
`file_state`: `deleted` or `superseded` for products, their stamps (§1.1; one entry per file, with
the product's `uuid` and `superseded_by`), catalogues and polarimetry products; `kept`
for a master, whose file stays because other products name it (listed when another version takes its
place, e.g. after `delivery.reuse_masters = false`). `superseded` means the old file was moved, not
deleted (§6.7): `path` is still where it was, the added key `moved_to` is where it is now, and
`sha256` describes it there; no other state has `moved_to`. A loader should not assume these three
states are the only ones. `warnings` is absent unless the delivery has something to report about the
archive itself (the releases could not be read, a replaced file had no readable uuid, or a
product's stamps could not be made).
`refused` lists new
versions this delivery held back (§6.7); those frames are not in `frames`, their delivered files are
untouched and the loader changes nothing for them (a refused polarimetry sequence has `sequence`,
`lost` and `staged`).

`pipeline.config_hash` is the most common `PIPECFG` among the run's products; each frame's own
`metrics.PIPECFG` is authoritative when they differ. `pipeline.version` and `pipeline.git` are
likewise the most common `PIPEVER` and `PIPEGIT` (§4.0). There is no `pipeline.module`: one night
can hold both imaging and polarimetry frames, so the module is per entry (`metrics.PIPEMODE`).

`source_schema` is the lnapgdb schema the raw frames were selected from (dev / cyc / prod;
`settings.db.schema_raw` of the run, `null` for a run that did not select from lnapgdb); the loader
writes into the matching schema.

### 2.1 Master entry
`uuid` (= the master's PRODUUID card), `cal_type` (bias|dark|flat|mask|dark_current), `path`,
`sha256`, `instrume`, `filter`, `flat_kind` (sky|dome|null), `exptime`, `ccd_temp`, `readout`
(readout-mode key), `config_key` (CALSUB), `night`, `source_nights` [YYYYMMDD…],
`reused` (an existing master copied instead of built), `n_combine`, `n_rejected`,
`comb_method`, `gain_e_adu`, `read_noise_e`, `oscan_level`, `n_cold`, `frac_cold`,
`inputs`: [{"rawfile": "<primary_table FILENAME>", "accepted": true}],
`metrics`: {`PIPENAME`, `PIPEMODE`, `PIPEVER`, `PIPEGIT`} of the code that built the master (null
for one built before 1.9, which may be reused for later nights). The top-level `pipeline` block
and `delivery.tag` describe the run, not a reused master.
Masters are archived as lossless fz (float images GZIP_2 without quantisation, integer images
RICE_1, tables unchanged) named `<name>.<first 8 of its sha256>.fits.fz`, made once in staging
when the master is built. That file's name and sha256 are what `path` / `sha256` here and the
products' `BIASFIL`… / `BIASSHA`… cards give; it is never rewritten, overwritten or deleted. The
images are in the extensions after an empty primary (the first carries the former primary header).
`coldpix_*` maps are archived the same way and not listed. A master that was rebuilt in staging
before delivery is archived too, unlisted, when an earlier product of the night names it.
In the master's header, `IMCMBnnn` / `IMREJnnn` hold the input disk basenames; when the raw
header's `FILENAME` differs (Cam1/Cam2: the original observatory name), `ORCMBnnn` / `ORREJnnn`
carry that name, and `inputs[].rawfile` uses it.

### 2.2 Frame entry (one per raw frame the run was asked to process, failures included)
`rawfile` (exactly `primary_table.FILENAME`), `rawpath`, `instmode`
(PHOTOMETRY|POLARIMETRY|SPECTROSCOPY), `status` (ok|degraded|failed), `failflag` (int, §3),
`fail_bits` [names], `error` (text or null), `stages`: {"reduce": ok|degraded|failed,
"astrometry": solved|failed|skipped, "photometry": ok|failed|skipped},
`product`: {"path" (the `.fits.fz`), "uuid", "sha256" (of the compressed file), "supersedes":
uuid|null, "config": path, "profile": path} or null,
`current_product_uuid` (the product that is current after this run; differs from
`product.uuid` only when this attempt failed and an older delivered product stays current; null
when there is none),
`catalog`: {"path", "uuid", "sha256", "n_sources"} or null,
`stamps`: {"thumb": {"path", "sha256", "width", "height"}, "preview": {…}, "stretch": str,
"orientation": "north-up"|"native"} or null (§1.1; null when this run delivered no product for the
frame, or its stamps are switched off or could not be made; always null outside a delivery),
`masters`: {"bias": uuid|null, "dark": …, "flat": …, "mask": …},
`metrics`: the product's header metrics listed in §4 (flat key → value; null when absent),
including `PIPENAME`, `PIPEMODE`, `PIPEVER`, `PIPEGIT`, `PIPETAG`. `metrics.PIPEMODE` is the
frame's own (its `SCI` header), not the catalogue's.

### 2.3 Polarimetry sequence entry
One entry per sequence product under the night's `polarimetry/`, failed ones included, and one per
attempt that wrote nothing.

`name` (1.9.1: the product's file name, `<object>_<filter>_<first raw stem>_pol.fits`; also on an
attempt that wrote nothing, where it is the file the attempt would have written and so tells two
repeats of one star apart), `uuid` (= the product's `PRODUUID`), `path`, `sha256`, `current_uuid`
(the product current after this run), `instrume`, `object`, `filter`, `channel` (int or null), `retarder` (half|quarter),
`positions` [int, one per frame in time order], `n_frames`,
`frames`: [{"rawfile", "product_uuid", "position", "psi_deg"}] (every input of the sequence; `used`
in `POLFRAME` says which were measured), `beam_dx`, `beam_dy`, `beam_scatter`, `n_pairs`,
`theta0_deg`, `status` (ok|failed), `failflag` (bits 24-31 of §3), `fail_bits`, `metrics`
({`PIPENAME`, `PIPEMODE`, `PIPEVER`, `PIPEGIT`, `PIPETAG`, `PIPECFG`, `PIPEDATE`, `POLCFG`,
`INSTPSHA`}; all null when the attempt wrote nothing), and `config`,
`polarimetry_config`, `profile` (the kept settings and profile, §6.8).

* A sequence that failed has a product with empty `POLSRC`/`POLAPER`/`POLPOS`, listed with
  `status` `failed`.
* When the attempt wrote nothing (it failed and an existing good product is kept, or the file
  could not be written: `WRITE_FAILED`), `uuid`, `path` and `sha256` are null, `current_uuid` is
  the product that stays current (null if there is none), `frames` is empty and `beam_scatter`
  and `theta0_deg` are null. The other fields come from `polarimetry_status.csv`.
* Frames that were never grouped into a sequence (fewer than `polarimetry.min_positions`
  positions, acquisition frames) have no entry here; their frame entries (§2.2) are unaffected.

## 3. FAILFLAG bits

Frame `status`: **failed** when any fatal bit is set; **degraded** when any of bits 6-10 is set
and no fatal bit; **ok** otherwise. Astrometry/photometry bits never change `status`; an
unsolved frame has no catalogue.

| bit | value | name | kind | when |
|---|---|---|---|---|
| 0 | 1 | HEADER_UNREADABLE | fatal | the header cannot be read or a tier-1 field is missing |
| 1 | 2 | PIXELS_UNREADABLE | fatal | pixel data cannot be read |
| 2 | 4 | CALIB_SETUP_FAILED | fatal | overscan detection or master build/load failed for the run |
| 3 | 8 | WRITE_FAILED | fatal | the product could not be written (incl. exists without --clobber) |
| 4 | 16 | REDUCTION_EXCEPTION | fatal | any other error during reduction |
| 5 | 32 | INVALID_INPUT | fatal | header `VALID = False` |
| 6 | 64 | NO_BIAS | degraded | no master bias applied |
| 7 | 128 | NO_DARK | degraded | dark needed and none applied |
| 8 | 256 | NO_FLAT | degraded | no master flat applied |
| 9 | 512 | NO_MASK | degraded | no bad-pixel mask applied |
| 10 | 1024 | NO_GAIN | degraded | product left in ADU |
| 11 | 2048 | OVERSCAN_FAILED | warning | overscan correction failed |
| 12 | 4096 | COSMICS_SKIPPED | warning | cosmic-ray rejection not applied |
| 13 | 8192 | WEIGHT_FAILED | warning | no WEIGHT extension |
| 14 | 16384 | CALIB_BORROWED | info | a master came from other nights or an existing master was reused |
| 15 | 32768 | ASTROM_FAILED | astrometry | no acceptable solution (reason in `ASTRFAIL`) |
| 16 | 65536 | ASTROM_ERROR | astrometry | solver error or no pixel scale |
| 17 | 131072 | PHOT_FAILED | photometry | photometry raised |
| 18 | 262144 | FEW_SOURCES | photometry | fewer sources than `photometry.min_sources` |
| 19 | 524288 | ZP_FAILED | photometry | no photometric zero point (method `none`) |
| 20 | 1048576 | PSF_FAILED | photometry | the PSF model or PSF fit failed (aperture photometry kept) |
| 21-23 | | reserved | | |
| 24 | 16777216 | NO_OFFSET | sequence | no significant beam offset |
| 25 | 33554432 | TOO_FEW_PAIRS | sequence | fewer beam pairs than required |
| 26 | 67108864 | TOO_FEW_POSITIONS | sequence | fewer distinct waveplate positions than required |
| 27 | 134217728 | NO_SOURCES | sequence | nothing detected on any frame |
| 28 | 268435456 | PHOTOMETRY_FAILED | sequence | the beams could not be measured (unreadable input, mixed flux units, …) |
| 29 | 536870912 | FIT_FAILED | sequence | no finite Stokes fit |
| 30 | 1073741824 | UNKNOWN_RETARDER | sequence | half- or quarter-wave not known |
| 31 | 2147483648 | ILL_CONDITIONED | sequence (warning) | the position set separates the Stokes parameters badly; `status` stays ok |
| 32+ | | spectroscopy | | reserved |

Bits 24-31 are set on polarimetry sequences only (and never on frames). The `failflag` column
needs a 64-bit integer: bit 31 does not fit a signed 32-bit one.

## 4. FITS cards

In a delivered `_proc.fits.fz` the primary HDU is empty and the product's header is on the `SCI`
extension (HDU 1), which `ERR`, `DQ`, `WEIGHT`, `CATALOG` and `CATFLAGS` follow. Read by
extension name. `_proc.fits` below means this product.

### 4.0 Which code made a product (1.9)

| card | type | meaning |
|---|---|---|
| `PIPENAME` | str | `robo43` |
| `PIPEMODE` | str | the robo43 module whose products the file is or feeds: `photometry`, `polarimetry` or `calibration` (masters) |
| `PIPEVER` | str | release version from the git tags `vX.Y.Z`: `0.6.0` on the tagged commit; `0.6.0.post3+gc344964` three commits after it; `.dirty` ends the local part when `src/` or `pyproject.toml` had uncommitted changes, untracked files included (the test of §6.9; `0.6.0+dirty` on the tagged commit). The package version where git cannot tell. Products made before 1.9 say `0.2.0.dev0`, which does not identify their code (`PIPEGIT` does) |
| `PIPEGIT` | str | short git SHA of the running code (absent when not a checkout) |
| `PIPETAG` | str | the delivery tag, `deliver/<short sha>` (§6.9). Written by the delivery step only; absent in staging, with `delivery.tag` off, with `--allow-unfrozen`, and on masters |

`PIPEMODE` of a frame is `polarimetry` when its raw header has the usable waveplate position the
polarimetry stage takes frames by (Cam1 `LAMINA` `L0`-`LF` or `LAM-POS` 0-15; SPARC4 `WPSEL`
`L2`/`L4` with `WPPOS` 1-16), else `photometry`. `INSTMODE` is not used, so the card names the
module that processed the frame even where `INSTMODE` is mislabelled. A catalogue is
always `photometry`, also when its parent frame is `polarimetry`; a sequence product is
`polarimetry`; a master is `calibration`.

Masters carry `PIPENAME`, `PIPEMODE`, `PIPEVER` and `PIPEGIT`, written when they are built (not
`PIPECFG`; never `PIPETAG`, since a sealed master is not rewritten).

### 4.1 Every product (`_proc.fits` SCI header; mirrored on `_cat.fits` primary header)
`PIPENAME`, `PIPEMODE`, `PIPEVER`, `PIPEGIT`, `PIPETAG` (§4.0; on the catalogue `PIPEMODE` is
`photometry`, the others are its parent's).
Existing: `PIPECFG`, `PIPEDATE`, `INSTPROF`, `INSTPVER`, reduction cards
(`MEDRAW`, `MEDBIAS`, `MEDDARK`, `MEDFLAT`, `GAINVAL`, `GAINSRC`, `GAINRN`, `OSCANLVL`,
`TRIMREG`, `DARKMETH`, `CRNPIX`, `CRFRAC`, `CALFBACK`, `BUNIT`, …), astrometry cards (§4.2).

New ★:

| card | type | meaning |
|---|---|---|
| `RAWFILE` | str | exactly `primary_table.FILENAME`: the raw header's `FILENAME` card (disk basename when absent) |
| `RAWPATH` | str | absolute raw path (long-string CONTINUE if needed) |
| `PRODUUID` | str | uuid4 of this product version |
| `PRODSUPR` | str | PRODUUID of the delivered version this one replaced (absent if none) |
| `INSTPSHA` | str | sha256 (hex) of the instrument profile file used; names `profiles/<INSTPSHA>.toml` |
| `PROCSTAT` | str | ok / degraded / failed |
| `FAILFLAG` | int | §3 bits |
| `BIASUUID`, `DARKUUID`, `FLATUUID`, `MASKUUID` | str | PRODUUID of each master used (`NONE` when not applied) |
| `BIASSHA`, `DARKSHA`, `FLATSHA`, `MASKSHA` | str | sha256 (hex) of each master file used |
| `BIASFIL`, `DARKFIL`, `FLATFIL`, `MASKFIL` | str | basename (existing; with delivery on, of the archived fz file, §2.1), plus `CALSUB` (existing) for the config subdirectory |
| `NBADCOL` | int | number of the instrument profile's static defective-column segments flagged `BAD_COLUMN` (§5); absent when the profile lists none or the frame shape does not match it |

Masters carry `PRODUUID`, the existing `IMCMBnnn` / `IMREJnnn` input lists and the cards of §4.0.

### 4.2 Astrometry
On success (existing): WCS + SIP, `ASTRSOLV = T`, `ASTRRMS` (″), `ASTRNMAT`, `ASTRNSRC`,
`ASTRSCL` (″/px), `ASTRSIP`, `ASTRSERI`, `ASTRSOFT`, `ASTRSFTV`.
On failure ★: `ASTRSOLV = F` and `ASTRFAIL` = reason (`no_index`, `budget`, `no_match`,
`too_few_matches`, `rms_too_high`, `error`); the product keeps its header WCS, if any, with
`WCSSRC = nominal|header`.

### 4.3 Photometry / calibration (catalogue primary header and SCI header)
Existing: `NSOURCES`, `NSATUR`, `FWHMPIX`, `FWHMARC`, `SKYLEV`, `SKYRMS`, `PIXSCALE`, `AIRMASS`,
`DETTHRSH`, `CATSOFT`, `CATSOFTV`.
New / changed ★:

| card | meaning |
|---|---|
| `APERD1`..`APERD5` | aperture DIAMETERS in arcsec: 1.5, 3, 4.5, 6, 12 |
| `APERR1`..`APERR5` | the same as radii in pixels for this frame (plate scale from the WCS) |
| `ZPMETH` | `gaia_xp` (every star used has a Gaia DR3 XP synthetic magnitude) / `gaia_phot` (Gaia G/BP/RP transformed) / `mixed` (per-star choice, XP where available) / `none` |
| `ZPNXP` | stars whose reference magnitude came from XP spectra |
| `ZPINST` | zero point of the instrumental `MAG_*` columns (`photometry.instrumental_zp`, default 20.0); written calibrated or not |
| `ZP`, `ZPERR`, `ZPRMS`, `ZPNSTAR` | zero point (mag) at the detector centre and colour `ZPCOLC0`, for total counts per exposure; its error, star RMS, stars used |
| `ZPCAT` | `gaia_dr3` |
| `ZPBAND` | the frame's band (canonical filter name) |
| `ZPCOLNM`, `ZPCOLB`, `ZPCOLC0` | colour term: colour name (`BP-RP`, Gaia), slope (mag/mag), pivot colour (mag); absent without a colour term |
| `ZPSURFO`, `ZPSF00`.. | spatial surface: order (0, 1, 2) and coefficients of `ZP` (0, 2, 5 cards; §5a) |
| `ZPAPER` | aperture (diameter ″) or `AUTO`/`PSF` used for the fit |
| `PHOTOMET` | T when a zero point with `ZPMETH != none` passed the quality cuts |
| `MAGSYS` | `AB` (calibrated) or `INSTRUMENTAL` |
| `PSFSOFT`, `PSFSOFTV` | PSF software (`psfex` + robo43 stamp fit) and version |
| `PSFNSTAR`, `PSFFWHM`, `PSFCHI2`, `PSFHS` | PSF stars accepted, model FWHM (px), PSFEx χ², fit stamp half-size (px) |
| `ZPPSF`, `ZPPSFERR`, `ZPPSFN` | zero point for MAG_PSF (same method as `ZP`, fitted on PSF fluxes) |
| `ZPPCOLB`, `ZPPCOLC0`, `ZPPS00`.. | colour slope, pivot and surface coefficients of `ZPPSF` (order `ZPSURFO`) |
| `LIMMAG5` | 5σ limiting magnitude in the PSF/aperture used for the ZP |
| `APCOR1`..`APCOR5` | aperture correction of aperture `n` (mag, point sources) to the `ZPAPER` scale, to be ADDED to `MAG_APER_n` / `MAG_APER_CAL_n`; included in no column (§5a). Exactly 0 for the `ZPAPER` aperture; absent = unknown |
| `APCORE1`..`APCORE5` | standard error of `APCORn` (robust scatter / sqrt(`APCORN`)); `empirical` only |
| `APCORN` | stars in the median (0 unless `empirical`) |
| `APCORMT` | `empirical` (median over stars of the frame) / `psf_cog` (curve of growth of the PSF model) / `none` |

## 5. Source catalogue `<raw stem>_cat.fits` ★

Only for astrometry-solved frames. Primary HDU: no data; header = §4.1 identity cards
(`RAWFILE`, `RAWPATH`, parent product `PRODUUID` as `PARNUUID`, own `CATUUID`) + §4.3.
The primary header also carries the frame context: `IMNAXIS1`/`IMNAXIS2` (image size; a
data-less HDU cannot carry NAXIS1/2), `DATE-OBS`, `EXPTIME`, `AIRMASS`, `FILTER`, `OBJECT`,
`TELESCOP`, `INSTRUME`, the WCS, `FLUXUNIT`.
HDU 1 `CATALOG`: FITS binary table, one row per detected source, units in `TUNITn`.
**Every flux column (AUTO, APER, PSF, BACKGROUND, FLUX_MAX and their errors) is in total
electrons collected in the exposure** (not per second); the header carries `FLUXUNIT = 'electron'`
and `EXPTIME`. A frame left in ADU (FAILFLAG NO_GAIN) says `FLUXUNIT = 'adu'`, uniformly for the
whole catalogue.
`TUNITn` of the flux columns is `ct` (`ct/pix` for `SKY_FIT`) for electrons, since FITS has no
electron unit, and `adu` for ADU; `FLUXUNIT` is authoritative. The polarimetry product follows the same rule.

| column | dtype | unit | notes |
|---|---|---|---|
| `NUMBER` | i4 | | source id within the frame |
| `X_IMAGE`, `Y_IMAGE` | f8 | pix | 1-based |
| `ERRX_IMAGE`, `ERRY_IMAGE` | f4 | pix | ★ position errors |
| `RA_deg`, `DEC_deg` | f8 | deg | ICRS from the solved WCS |
| `RA_ERR_arcsec`, `DEC_ERR_arcsec` | f4 | arcsec | ★ |
| `FLUX_AUTO`, `FLUXERR_AUTO` | f4 | e- | total electrons in the exposure (see `FLUXUNIT`) |
| `MAG_AUTO`, `MAGERR_AUTO` | f4 | mag | instrumental: `ZPINST - 2.5 log10(FLUX)`, NaN where `FLUX <= 0`; same for APER and PSF (§5a) |
| `FLUX_APER_1`..`_5`, `FLUXERR_APER_1`..`_5` | f4 | e- | ★ diameters 1.5, 3, 4.5, 6, 12″ |
| `MAG_APER_1`..`_5`, `MAGERR_APER_1`..`_5` | f4 | mag | ★ |
| `FLUX_PSF`, `FLUXERR_PSF`, `MAG_PSF`, `MAGERR_PSF` | f4 | e-, mag | ★ PSF photometry (PSFEx model + joint neighbour fit, relphot's method) at the detected position |
| `FLAGS_PSF` | i4 | | ★ relphot bits: 1 neighbour < 4″, 2 blend < 1.4″, 4 saturated/non-linear, 8 edge, 16 bad pixel, 32 fit failed, 64 poor fit, 128 flux ≤ 0 or non-finite |
| `CHI2_CORE`, `CHI2_STAMP` | f4 | | ★ reduced χ² in the core (max(3, 1.2·FWHM) px) and in the fit stamp |
| `NSRC_FIT` | i2 | | ★ sources fitted jointly in the stamp |
| `SKY_FIT` | f4 | e-/pix | ★ fitted local background |
| `SPREAD_PSF` | f4 | mag | ★ star/galaxy indicator: aperture magnitude (3″ radius) corrected to total with the PSF's curve of growth, minus MAG_PSF (≈ 0 for point sources, < 0 for extended) |
| `BACKGROUND` | f4 | e- | local background |
| `FLUX_MAX` | f4 | e- | peak |
| `FWHM_IMAGE`, `FWHM` | f4 | pix, arcsec | |
| `A_IMAGE`, `B_IMAGE`, `THETA_IMAGE` | f4 | pix, pix, deg | |
| `ELONGATION`, `ELLIPTICITY` | f4 | | |
| `FLUX_RADIUS`, `KRON_RADIUS`, `ISOAREA_IMAGE` | f4 | pix, —, pix² | ★ KRON/ISOAREA |
| `SNR` | f4 | | |
| `FLAGS` | i4 | | neighbour 1, deblended 2, saturated 4, truncated 8, aperture incomplete 16, bad photometry 32, nonlinear 64, PSF fit failed 128 ★ |
| `IMAFLAGS_ISO`, `NIMAFLAGS_ISO` | i4 | | OR / count of DQ bits under the source: hot 1, dead/cold 2, unstable 4, saturated 8, cosmic ray 16, no data 32, non-linear 64, bad column 128, no flat 256. Bad-column pixels are interpolated across before detection and left out of the segment, so a source on a defective column stays one source and carries 128 here (the flag also covers a source whose segment touches the column) |
| `MAG_AUTO_CAL`, `MAG_APER_CAL_1`..`_5` (+ `MAGERR_*`) | f4 | mag (AB) | ★ calibrated with `ZP` (§5a); NaN when `ZPMETH = none` |
| `MAG_PSF_CAL`, `MAGERR_PSF_CAL` | f4 | mag (AB) | ★ calibrated with `ZPPSF` (the PSF zero point) |
| `ZPSRC`, `ZPSRC_PSF` | f4 | mag | total zero point applied to this source (AUTO and APER; PSF); NaN when not calibrated |
| `BP_RP_ZP` | f4 | mag | Gaia BP-RP used by the colour term; NaN when none was applied (no match, no BP/RP, no colour term, or not calibrated) |
| `GAIA_SOURCE_ID` | i8 | | Gaia DR3 match (−1 when none) |
| `GAIA_SEP_ARCSEC`, `REFMAG`, `REFMAGERR` | f4 | | reference used for the ZP (NaN when not used) |

## 5a. Recovering instrumental photometry

Everything below needs only `<raw stem>_cat.fits` (or the SCI header and CATALOG table of
`_proc.fits`, where `NAXIS1`/`NAXIS2` replace `IMNAXIS1`/`IMNAXIS2`, the aperture columns are
vectors and `MAG_AUTO_CAL` is called `MAG_CALIB`). `x` stands for `AUTO`, `APER_n` or `PSF`.

Instrumental magnitude (flux is the total per exposure; `EXPTIME` enters neither formula):

    MAG_x = ZPINST - 2.5 log10(FLUX_x)              MAGERR_x = 1.0857 FLUXERR_x / FLUX_x

(`MAG_PSF` errors use `2.5/ln 10` for 1.0857.) Calibrated magnitude:

    MAG_x_CAL    = ZPSRC - 2.5 log10(FLUX_x) = MAG_x + ZPSRC - ZPINST
    MAGERR_x_CAL = sqrt(MAGERR_x^2 + ZPERR^2)

with `ZPSRC_PSF` and `ZPPSFERR` for `x = PSF`. Hence, exactly (f4 rounding, < 1e-5 mag):

    MAG_x = MAG_x_CAL - ZPSRC + ZPINST              FLUX_x = 10^(-0.4 (MAG_x_CAL - ZPSRC))

`ZPSRC` itself follows from the header, for any position and colour:

    ZPSRC = ZP + S + C
    xs = (X_IMAGE - 1 - IMNAXIS1/2) / (IMNAXIS1/2)    ys = (Y_IMAGE - 1 - IMNAXIS2/2) / (IMNAXIS2/2)
    S  = 0                                                              (ZPSURFO = 0)
    S  = ZPSF00 xs + ZPSF01 ys                                          (ZPSURFO = 1)
    S  = ZPSF00 xs + ZPSF01 ys + ZPSF02 xs^2 + ZPSF03 xs ys + ZPSF04 ys^2   (ZPSURFO = 2)
    C  = ZPCOLB (BP_RP_ZP - ZPCOLC0)   when BP_RP_ZP is finite, else 0

and `ZPSRC_PSF` the same with `ZPPSF`, `ZPPSnn`, `ZPPCOLB`, `ZPPCOLC0`. A source without a Gaia
colour therefore gets no colour term: it is calibrated as if it had the colour `ZPCOLC0`.

No column includes an aperture correction, extinction or airmass term (each frame's `ZP` absorbs
the atmosphere). One zero point, fitted on the `ZPAPER` magnitudes, calibrates AUTO and every
aperture, so `MAG_APER_CAL_n` is the flux inside aperture `n` on that scale, not a total
magnitude. A zero point per second is `ZP - 2.5 log10(EXPTIME)`.

**Aperture correction.** The zero point is fitted against Gaia total magnitudes, so the `ZPAPER`
magnitudes are on the total scale. For a point source, aperture `n` is put on it by

    MAG_APER_TOT_n    = MAG_APER_CAL_n + APCORn
    MAGERR_APER_TOT_n = sqrt(MAGERR_APER_CAL_n^2 + APCOREn^2)

(`MAG_APER_n + APCORn` likewise for instrumental magnitudes, also on uncalibrated frames).
`APCORn` is negative for apertures smaller than `ZPAPER`, positive for larger ones and 0 for
`ZPAPER` itself. It is kept only in the header, so it is removable: not adding it (or
`MAG_APER_CAL_n = MAG_APER_TOT_n - APCORn`) gives the delivered values exactly. It does not
apply to extended sources, and it is one value per frame (no variation across the detector).

* `APCORMT = empirical`: sigma-clipped median of `mag_ZPAPER - MAG_APER_n` over isolated (no
  other detection within the largest aperture radius), unflagged point sources (`|SPREAD_PSF|`
  < 0.1, else compact in `FLUX_RADIUS`) with S/N > 50 in `ZPAPER`; restricted to Gaia matches
  when at least `photometry.apcor_min_stars` of them qualify.
* `psf_cog` (fewer stars than that): `2.5 log10(EE_n / EE_ZPAPER)` of the PSF model at the
  field centre; no `APCOREn`; an aperture larger than the model has no `APCORn`.
* `none`: no `APCORn` cards. Do not assume 0.

With `ZPAPER = AUTO` the reference magnitude is `MAG_AUTO` (no `APCORn` is exactly 0, and there
is no `psf_cog`). `MAG_PSF_CAL` needs no aperture correction: `ZPPSF` is fitted on the PSF
fluxes against total magnitudes. `MAG_AUTO_CAL` is not corrected.

## 5b. Polarimetry product

`polarimetry/*_pol.fits`, one per waveplate sequence (`robo43.polarimetry`): an empty primary HDU
and the binary tables `POLSRC`, `POLAPER`, `POLFRAME`, `POLPOS`. Pixel coordinates are 0-based;
`q`, `u`, `v`, `p` are fractions; angles are degrees.

### Primary header

| cards | meaning |
|---|---|
| `PRODUUID`, `PRODSUPR` | uuid4 of this version; the delivered version it replaced (absent for a first version; the replaced file is deleted or, if released, moved, §6.7) |
| `PROCSTAT`, `STATUS`, `FAILFLAG` | `ok`/`failed`, the same in capitals, §3 bits |
| `PIPENAME`, `PIPEMODE`, `PIPEVER`, `PIPEGIT` | as §4.0; `PIPEMODE` = `polarimetry` |
| `PIPETAG` | as §4.0, added at delivery |
| `PIPECFG`, `PIPEDATE`, `POLCFG` | as §4.1; `POLCFG` hashes `[polarimetry]` + `PIPECFG` |
| `INSTPROF`, `INSTPVER`, `TELESCOP`, `INSTRUME` | from the inputs |
| `INSTPSHA` | as §4.1, added at delivery |
| `NIGHT`, `OBJECT`, `FILTER`, `CHANNEL`, `RETARDER`, `EXPTIME`, `BINNING`, `RA`, `DEC` | sequence context (`EXPTIME`, `RA`, `DEC`: one frame's; per frame in `POLFRAME`) |
| `NPOS`, `POSLIST`, `NFRAMES`, `REFFRAME`, `NPAIRS` | positions, frames, reference frame, beam pairs |
| `BEAMDX`, `BEAMDY`, `BEAMSCAT`, `OFFMETH`, `OFFREF`, `TARGETID`, `KMIN`, `KMAX` | beam offset, how it was found, target pair, range of `k` |
| `EBEAM` | which beam (`upper`/`lower`) is taken as extraordinary; swapping it flips `q`, `u`, `v` |
| `FLUXUNIT` | `electron` or `adu`, from the inputs' `BUNIT`; absent when they disagree (the sequence fails) |
| `QINST`, `UINST`, `THETA0`, `POLSIGN` | instrumental polarisation and angle convention applied; written even when 0 |
| `QINSTERR`, `UINSTERR`, `TH0ERR` | their 1-sigma uncertainties; absent = unknown |
| `QUREF`, `TH0REF` | where `QINST`/`UINST` and `THETA0` come from: the configured text (`polarimetry.qu_ref`, `theta0_ref`), else `config` (a value or uncertainty was configured) or `default` |

The raw files are listed per frame (`POLFRAME.rawfile`) instead of a `RAWFILE` card; the file's
own sha256 is in the manifest.

### Tables

* `POLSRC`, one row per beam pair at its best aperture: `id`, `x_lower`, `y_lower`, `x_upper`,
  `y_upper`, `ra`, `dec` (NaN without astrometry), `aper_px`, `q`, `u`, `v`, `sigma_q`,
  `sigma_u`, `sigma_v`, `p`, `p_err`, `p_debiased`, `theta`, `theta_err`, `k`, `n_pos`,
  `sigma_fit`, `sigma_photon`, `sigma_z_photon`, `flux_e`, `flux_o` (means over the positions),
  `snr`, `flags`, `r_centre`, `target`. The best aperture has the smallest
  `max(p_err without QINSTERR/UINSTERR, sigma_photon)` among those without edge, saturation or
  contamination flags (among all if every one is flagged).
* `POLAPER`: the same Stokes columns for every pair x aperture (`id`, `aper_px`).
* `POLFRAME`, one row per input frame: `position`, `psi`, `dx`, `dy`, `raw_name`, `product_path`,
  `rawfile` (`primary_table.FILENAME`, the input's `RAWFILE`), `product_uuid` (the input
  `_proc.fits` `PRODUUID`), `exptime` (s), `used`. In a delivered product `product_path` is the
  input's archive path (`_proc.fits.fz`); `raw_name` and `REFFRAME` stay the input's name without
  `_proc.fits`.
* `POLPOS`, one row per pair x aperture x measured frame: `id`, `aper_px`, `frame` (0-based row
  of `POLFRAME`), `position`, `psi`, `flux_e`, `err_e`, `flux_o`, `err_o` (sky-subtracted, unit
  `FLUXUNIT`, total per exposure), `z` (NaN where unusable), `in_k` (the position is one of those
  that determine `k`), `flags` (both beams), `sky_e`, `sky_o` (per pixel). `TUNIT` of the fluxes
  is `ct` for electrons (FITS has no electron unit) and `adu` for ADU.

There are no polarimetric magnitudes and no zero point: the fluxes are not calibrated.

### Recomputing the Stokes values

For one `id` and `aper_px`, take the `POLPOS` rows with finite fluxes and errors and
`flux_e, flux_o > 0` (`n_pos` of them; `z` is NaN elsewhere), with `k` of the `POLAPER` row:

    z_i = (flux_e - k flux_o) / (flux_e + k flux_o)
    X_i = (cos 4psi, sin 4psi)                              RETARDER = half
    X_i = (cos^2 2psi, sin 2psi cos 2psi, -sin 2psi)        RETARDER = quarter
    (q_raw, u_raw[, v]) = pinv(X) z                         (least squares)

`k` solves `k = (sum flux_e / sum flux_o) (1 - <m>) / (1 + <m>)` over the `in_k` rows, with
`m_i = X_i . (q_raw, u_raw[, v])` and `<m>` weighted by `flux_e / k + flux_o` (tolerance 1e-6 in
`ln k`). Errors:

    var_z_i  = (2k / (flux_e + k flux_o)^2)^2 ((flux_o err_e)^2 + (flux_e err_o)^2)
    C_photon = pinv(X) diag(var_z) pinv(X)^T
    dof      = n_pos - (2 or 3 parameters) - (1 if flags has INCOMPLETE_CYCLE (16) else 0)
    C        = sum((z - X . params)^2) / dof * pinv(X) pinv(X)^T      (C_photon when dof <= 0)
    sigma_q, sigma_u[, sigma_v] = sqrt(diag C)
    sigma_photon = sqrt((C_photon[0,0] + C_photon[1,1]) / 2)

Correction and derived values (`v` has no instrumental correction):

    q = q_raw - QINST                    u = u_raw - UINST
    p = hypot(q, u)
    s_q = hypot(sigma_q, QINSTERR or 0)  s_u = hypot(sigma_u, UINSTERR or 0)
    p_err = hypot(q s_q, u s_u) / p                       ((s_q + s_u)/2 when p = 0)
    p_debiased = sqrt(p^2 - p_err^2) if p > p_err else 0
    theta = (THETA0 + POLSIGN * atan2(u, q) / 2) mod 180  (atan2 in degrees)
    theta_err = 28.65 p_err / p if p > p_err else 51.96

`sigma_q`, `sigma_u` are statistical only; `p_err` (and so `p_debiased`, `theta_err`) includes the
instrumental uncertainties. `TH0ERR` is a rotation common to all angles and is not in
`theta_err`. Only `theta` is rotated: `q`, `u` stay in the instrument frame, and the measured
values are `q + QINST`, `u + UINST`.

A failed attempt never replaces a product whose `STATUS` is `OK` (§1, §2.3).

## 6. Delivery protocol

1. robo43 processes a night (or a `db run` selection) in the staging directory, writing products
   atomically (temp file + rename, with CHECKSUM/DATASUM).
2. When the night's last science stage (photometry or polarimetry) has finished, robo43 delivers
   it (§6.6): at the end of `db run`, or with `robo43 deliver <night>`. A run whose stages failed,
   or that did not reach photometry or polarimetry, stays in staging. Stages wanted in the same
   delivery must be in the same run: a polarimetry night is run with `polarimetry` in `--stages`.
3. robo43 writes the archive's `manifest.json` last (temp file + rename). A night directory
   without a manifest is incomplete and must not be loaded.
4. robo43 calls `load-processed <manifest>` once (when it exists), with the archive manifest;
   lnapgdb loads the whole batch in one transaction keyed by `manifest_uuid` (a re-sent manifest is
   idempotent). A later delivery of the same night writes a new manifest (new `manifest_uuid`)
   whose frames reference new PRODUUIDs and list the replaced ones under `superseded`.
5. **Stages change files only in staging.** Astrometry and photometry update the staged
   `_proc.fits` in place (same `PRODUUID`, new `sha256`) and write `<raw stem>_cat.fits` with a new
   `CATUUID`. With delivery on they refuse to change a file outside the staging root, and no stage
   reads or writes the archive.
6. **The delivery step.** Each `_proc.fits` becomes `_proc.fits.fz`: float images (`SCI`, `ERR`,
   `WEIGHT`) RICE_1, quantised with q = 16 (step = tile noise / 16) and `SUBTRACTIVE_DITHER_2`
   (zeros stay exact), dither seeded from the pixels, so equal input gives equal bytes; `DQ` RICE_1
   lossless; tables unchanged; all header cards kept. The parameters are the `Z*` cards of the
   compressed HDUs. Catalogues and polarimetry products move uncompressed. Every HDU of these gets
   a new `CHECKSUM`/`DATASUM`. Masters go byte for byte in the lossless fz form of §2.1 (checked
   against the working file when it is made). Each file is written beside its final name and read
   back (checksums; decompressed pixels within the quantisation step, integers and tables equal)
   before any is renamed into place; the staging copies are deleted after the manifest is written.
   The manifest's paths and `sha256` are those of the archive files. The stamps (§1.1) are then
   made from the delivered products, before the manifest is written.
7. **Re-runs after delivery start from the raw frame** in staging; a delivered file is never
   decompressed and modified. The new product has a new `PRODUUID` and `PRODSUPR` = the replaced
   one. Once the new version is delivered and verified the old file is DELETED, unless it belongs
   to a release: a version whose uuid (`PRODUUID` of a product or sequence, `CATUUID` of a
   catalogue) appears in either column of `processed_pinned` is MOVED to
   `<night>/superseded/<uuid>/<name>`, verified there by sha256 before its old name is taken, and
   listed with `file_state` `superseded` and `moved_to`. The view is read at delivery in every
   schema the night's manifests name as `source_schema` (else the configured one). **Fail
   closed:** when it cannot be read (no database configured, no `[db]` extra, connection error,
   missing view or privilege) EVERY replaced file is moved in the same way and nothing is deleted;
   the delivery logs an error and says so in the manifest's `warnings`. A file whose uuid cannot
   be told is moved too (to `superseded/unknown-<sha256, 16 digits>/`). Nothing under
   `superseded/` is ever deleted or overwritten by robo43. The manifest lists each replaced
   version under `superseded` (§2). The stamps of a
   replaced product are deleted or moved with it, under the same rules (`kind` `stamp`). **A new
   version that lost something the delivered one has is refused**: its catalogue, its zero point
   (`ZP` with `ZPMETH` not `none`) or its astrometric solution (`ASTRSOLV`). The delivered files
   stay, the new ones stay in staging with their masters, the rest of the night is delivered, the
   manifest lists them under `refused`, and `db run` / `robo43 deliver` log them and exit non-zero.
   A polarimetry sequence using a refused input is held back with it. `--force-replace` delivers
   them anyway (a version without a catalogue then deletes the old catalogue). A failed polarimetry
   attempt never replaces a product whose `STATUS` is `OK`. `db run` needs `--clobber` to redo a
   delivered frame and refuses a run without `reduce` on one. The loader updates the frame's rows
   to the new `PRODUUID`, `path` and `sha256`, and records the replaced `PRODUUID` as superseded,
   its file gone or moved. The masters of the night's last delivery are copied back into staging, unpacked
   and reused, so a re-run has the same calibrations and names the same files
   (`delivery.reuse_masters = false` builds them again).
8. **Reproducibility.** Each delivery keeps the settings that `PIPECFG` hashes as
   `configs/<PIPECFG>.toml` (a `--config` file) and the instrument profile file as
   `profiles/<INSTPSHA>.toml` (an `--instrument` file; the profile holds values, such as the T80S
   astrometry residual limit, that are not in `PIPECFG`). They are written once, must be identical
   when a later delivery has the same name, and are never deleted, also when the product is
   superseded. A per-run `--rms-max` is refused with delivery on. A superseded product can be made
   again from its raw frames, the code at its `PIPEGIT`, these two files and the archived masters.
9. **Frozen code.** robo43 delivers only when its source tree has no uncommitted change, every
   product was made by the running commit, and that commit is on a branch of `origin`. It then
   creates the annotated tag `deliver/<short sha>` (when absent) and pushes it, and delivers
   nothing if the push fails. The tag is then written as `PIPETAG` into every delivered product,
   catalogue and sequence (not masters), and into their manifest `metrics`. `--allow-unfrozen` (tests and development) delivers anyway, without a
   tag, and marks the manifest `"frozen": false`.
10. **Delivered files are final.** Each manifest's `path` and `sha256` describe a file exactly as
   it stays on disk until a later delivery replaces it (a moved file keeps its bytes). Anything else that changes a delivered file
   (compression, header edits) invalidates its sha256; `robo43 manifest` refuses the archive.
   (Pre-contract nights such as T80S 20261026, compressed by relphot's own scripts, are not
   deliveries under this contract.)
11. **What lnapgdb is asked to store**, per delivered product (frame, catalogue and sequence):
   the pipeline version row of §8a, and
   `PIPEGIT`, `PIPECFG` and the paths of its configuration and profile snapshots (`config`,
   `profile`, and `polarimetry_config` for sequences; a catalogue's are its frame product's),
   together with `path` and `sha256`. These are what allow a superseded product to be made again
   after its file is deleted. With the `processed_table` row also the frame's `stamps` (§1.1).
12. **Reprocess queue.** `db run --reprocess-queue` selects the `pending` rows of
   `processed_reproc` of the run's schema and `--instrume`, and processes what they need from raw
   (`reduce` must be in `--stages`; `--clobber` is implied; a version that lost calibration is
   still refused, §6.7). `frame`: the raw frame `rawpath`. `sequence`: every input frame of the
   sequence `uuid`, as the night's manifests list them, with the polarimetry stage added; none of
   them when one is unusable. `master`: the frames whose current product names the master `uuid`
   (every `OBJECT` frame of the night when no manifest names it); the master is not reused, so it
   is built again under a new `PRODUUID` and listed under `superseded` with `file_state` `kept`.
   A dark master takes the night's other darks with it. The other selection options narrow the
   queue (`--limit` counts requests; `--unprocessed` is refused). A request is skipped, and the
   reason logged, when its raw frame is not in the raw tables, is missing on disk or is in
   `raw_problem`, or when a manifest already lists its `uuid` as superseded (it is waiting to be
   loaded). robo43 does not change the table: the loader closes a request when a later manifest
   delivers a verified file.

## 7. What changes in robo43

* `robo43 db run` stops ingesting: it selects frames from lnadb, runs the stages, writes the
  manifest and (later) calls the loader. `robo43 db init`, `db ingest` and the tables robo43
  created for them are gone (1.8).
* Every frame the run was asked to process gets a manifest entry, including frames that fail before
  reduction (bits 0, 2, 5).
* Photometry: apertures become diameters 1.5-12″ (`photometry.aperture_diameters_arcsec`),
  the separate catalogue file is written for solved frames, PSF photometry is added, and the
  Gaia calibration (XP synthetic photometry, falling back to Gaia photometry) is on by default.

## 8. What robo43 reads

All in the schema of the raw tables; robo43 writes none of them.

| table | columns read | use | when it is not there |
|---|---|---|---|
| `primary_table`, instrument table | §2.2 identity, `FILTER`, `INSTMODE`, `raw_path` | frame selection | error |
| `processed_table` | `raw_id`, `config_hash`, `proc_status`, `is_current` | `--unprocessed` | nothing counts as processed (warning) |
| `processed_load` | `manifest_uuid`, `status` | `--unprocessed` | every manifest counts as not loaded |
| `raw_problem` | `raw_path`, `status` | `db list` / `db run` leave out `suspect` and `corrupted` raw files and log how many; every master built by `robo43 reduce` (run by `db run` or by hand) leaves out such bias, dark and flat frames when a database is configured (`db.url` or `ROBO43_DB_URL`; table in `db.schema_raw`), logging each one; masters already made are reused unchanged; `cleared` ones are selected and used | nothing is left out (warning; one INFO line when `reduce` has no database configured) |
| `processed_reproc` | `id`, `kind`, `rawpath`, `raw_id`, `uuid`, `night`, `instrume`, `requested_at`, `status` | `--reprocess-queue` (§6.12) | error |
| `processed_pinned` | `produuid`, `cat_uuid` | delivery (§6.7) | every replaced file is kept (error in the log) |

## 8a. Requested of lnapgdb (1.9): a pipeline-version table

lnapgdb designs the table; robo43 supplies every value in the manifest and the headers and never
writes it.

* One row per distinct (`PIPENAME`, `PIPEMODE`, `PIPEVER`, `PIPEGIT`, `PIPETAG`, `PIPECFG`,
  `POLCFG`, `INSTPSHA`): pipeline name, module, version, commit, delivery tag, config hash,
  polarimetry config hash (null except on sequences) and instrument profile sha.
* With it the snapshot paths: `<archive_root>/configs/<PIPECFG>.toml`,
  `<archive_root>/configs/pol-<POLCFG>.toml` and `<archive_root>/profiles/<INSTPSHA>.toml` (the
  entry's `config`, `polarimetry_config`, `profile`).
* The `processed_table`, catalogue, polarimetry-sequence and master rows point to it. Values:
  frames from `frames[].metrics`; a catalogue from its frame's `metrics` with module
  `photometry` (also in its own primary header); sequences from `sequences[].metrics`; masters
  from `masters[].metrics`, where the tag, config hashes and profile sha are null.
* Entries of products made before 1.9 have no `PIPENAME`, `PIPEMODE` or `PIPETAG`.
* lnapgdb's names (1.9.1, from lnapgdb; robo43 only reads them): table
  `<schema>.processed_pipeline` (`pipeline_id`, `pipename`, `pipemode`, `pipever`, `pipegit`,
  `pipetag`, `pipecfg`, `polcfg`, `instpsha`, `config_snapshot`, `polarimetry_config_snapshot`,
  `profile_snapshot`, `first_manifest_uuid`, `first_seen_at`), unique over the eight values with
  nulls not distinct; `pipeline_id` on `processed_table`, `processed_catalog`, `processed_master`
  and `processed_polseq` (null for a master built before 1.9). The stamps are
  `processed_table.thumb_{path,sha256,width,height}`, `preview_{…}`, `stamp_stretch`,
  `stamp_orientation`, `stamp_file_state`.
