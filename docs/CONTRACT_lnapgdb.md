# robo43 → lnapgdb processed-data contract

Version 1.6.2 (draft for implementation), 2026-12-29; 1.1 adds lnapgdb's review: `RA_deg`/`DEC_deg`,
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
list (§4.1, §5; no column changes). Decided by the user: robo43 delivers files;
lnapgdb loads them and is the only writer of processed, calibration and photometry rows. robo43
still reads `primary_table` to select frames. One batch = one delivered night (or run), closed by
its manifest; robo43 calls lnapgdb's loader (working name `load-processed <manifest>`) once,
after the manifest is written. Until that entry point exists robo43 only writes the manifest.

Paths in this document are absolute in the delivered files, like `primary_table.raw_path`.
`★` marks items that robo43 does not produce yet (to be built under this contract).

## 1. Layout of a delivered night

```
<outroot>/<YYYYMMDD>/
    manifest.json                 # written last, atomic rename; the batch is complete when it exists
    manifests/<manifest_uuid>.json  # every earlier manifest of the night, kept when a new run replaces manifest.json
    <raw stem>_proc.fits          # one processed product per raw frame (MEF)
    <raw stem>_cat.fits           # per-frame source catalogue (astrometry-solved frames only)
    calib/[cfg_<key>/]master_*.fits, mask.fits, coldpix_*.fits   # masters built or reused
    polarimetry/<object>_<filter>_<first raw stem>_pol.fits      # per-sequence polarimetry (§5b)
    polarimetry_status.csv        # one row per sequence of the last polarimetry run
    superseded/<PRODUUID>/<file>  # earlier versions replaced by a re-run of reduce (never deleted; §6.5)
    logs/<stage>.log
```

Each run's `manifest.json` lists only the frames that run processed; when a later run writes a new
one, the previous manifest is first copied to `manifests/<its manifest_uuid>.json`. A loader that
has fallen behind loads every manifest in `manifests/` it has not loaded yet, then `manifest.json`.

In a polarimetry file name `<object>` is the normalised object name (lower case, without spaces,
`_` or `-`), `<first raw stem>` is the name of the sequence's first input product without `_proc`
and the extension, and characters outside `A-Za-z0-9.+_-` are dropped.

A reprocessing never silently replaces a good product: the previous file moves to
`superseded/<its PRODUUID>/` before the new one is written, and a reprocessing that FAILS leaves
the existing good product in place (its manifest entry reports the failed attempt and points to
the product that stays current).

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
  "outdir": "/abs/<outroot>/20251107",
  "complete": true,
  "pipeline": {"name": "robo43", "version": "0.2.0.dev0", "git": "c344964",
               "config_hash": "99ad2f5a12cc2f2b", "instrument_profile": "t80s",
               "profile_version": "…"},
  "run": {"started_utc": "…", "finished_utc": "…", "host": "…",
          "stages": ["reduce", "astrometry", "photometry"], "command": "robo43 db run …"},
  "failflag_bits": {"0": "HEADER_UNREADABLE", "1": "PIXELS_UNREADABLE", "…": "…"},
  "masters": [ { …master entry, §2.1… } ],
  "frames":  [ { …frame entry, §2.2… } ],
  "sequences": [ { …polarimetry sequence entry, §2.3… } ],
  "superseded": [ {"uuid": "…", "path": "…/superseded/<uuid>/<file>", "kind": "product|catalog|master|sequence",
                   "superseded_by": "uuid"} ]
}
```

`pipeline.config_hash` is the most common `PIPECFG` among the run's products; each frame's own
`metrics.PIPECFG` is authoritative when they differ.

`source_schema` is the lnapgdb schema the raw frames were selected from (dev / cyc / prod;
`settings.db.schema_raw` of the run, `null` for a run that did not select from lnapgdb); the loader
writes into the matching schema.

### 2.1 Master entry
`uuid` (= the master's PRODUUID card), `cal_type` (bias|dark|flat|mask|dark_current), `path`,
`sha256`, `instrume`, `filter`, `flat_kind` (sky|dome|null), `exptime`, `ccd_temp`, `readout`
(readout-mode key), `config_key` (CALSUB), `night`, `source_nights` [YYYYMMDD…],
`reused` (an existing master copied instead of built), `n_combine`, `n_rejected`,
`comb_method`, `gain_e_adu`, `read_noise_e`, `oscan_level`, `n_cold`, `frac_cold`,
`inputs`: [{"rawfile": "<primary_table FILENAME>", "accepted": true}].
In the master's header, `IMCMBnnn` / `IMREJnnn` hold the input disk basenames; when the raw
header's `FILENAME` differs (Cam1/Cam2: the original observatory name), `ORCMBnnn` / `ORREJnnn`
carry that name, and `inputs[].rawfile` uses it.

### 2.2 Frame entry (one per raw frame the run was asked to process, failures included)
`rawfile` (exactly `primary_table.FILENAME`), `rawpath`, `instmode`
(PHOTOMETRY|POLARIMETRY|SPECTROSCOPY), `status` (ok|degraded|failed), `failflag` (int, §3),
`fail_bits` [names], `error` (text or null), `stages`: {"reduce": ok|degraded|failed,
"astrometry": solved|failed|skipped, "photometry": ok|failed|skipped},
`product`: {"path", "uuid", "sha256", "supersedes": uuid|null} or null,
`current_product_uuid` (the product that is current after this run; differs from
`product.uuid` only when this attempt failed and an older good product stays current),
`catalog`: {"path", "uuid", "sha256", "n_sources"} or null,
`masters`: {"bias": uuid|null, "dark": …, "flat": …, "mask": …},
`metrics`: the product's header metrics listed in §4 (flat key → value; null when absent).

### 2.3 Polarimetry sequence entry
One entry per sequence product under the night's `polarimetry/`, failed ones included, and one per
attempt that wrote nothing.

`uuid` (= the product's `PRODUUID`), `path`, `sha256`, `current_uuid` (the product current after
this run), `instrume`, `object`, `filter`, `channel` (int or null), `retarder` (half|quarter),
`positions` [int, one per frame in time order], `n_frames`,
`frames`: [{"rawfile", "product_uuid", "position", "psi_deg"}] (every input of the sequence; `used`
in `POLFRAME` says which were measured), `beam_dx`, `beam_dy`, `beam_scatter`, `n_pairs`,
`theta0_deg`, `status` (ok|failed), `failflag` (bits 24-31 of §3), `fail_bits`.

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

### 4.1 Every product (`_proc.fits` SCI header; mirrored on `_cat.fits` primary header)
Existing: `PIPEVER`, `PIPEGIT`, `PIPECFG`, `PIPEDATE`, `INSTPROF`, `INSTPVER`, reduction cards
(`MEDRAW`, `MEDBIAS`, `MEDDARK`, `MEDFLAT`, `GAINVAL`, `GAINSRC`, `GAINRN`, `OSCANLVL`,
`TRIMREG`, `DARKMETH`, `CRNPIX`, `CRFRAC`, `CALFBACK`, `BUNIT`, …), astrometry cards (§4.2).

New ★:

| card | type | meaning |
|---|---|---|
| `RAWFILE` | str | exactly `primary_table.FILENAME`: the raw header's `FILENAME` card (disk basename when absent) |
| `RAWPATH` | str | absolute raw path (long-string CONTINUE if needed) |
| `PRODUUID` | str | uuid4 of this product version |
| `PRODSUPR` | str | PRODUUID of the version this one supersedes (absent if none) |
| `PROCSTAT` | str | ok / degraded / failed |
| `FAILFLAG` | int | §3 bits |
| `BIASUUID`, `DARKUUID`, `FLATUUID`, `MASKUUID` | str | PRODUUID of each master used (`NONE` when not applied) |
| `BIASSHA`, `DARKSHA`, `FLATSHA`, `MASKSHA` | str | sha256 (hex) of each master file used |
| `BIASFIL`, `DARKFIL`, `FLATFIL`, `MASKFIL` | str | basename (existing), plus `CALSUB` (existing) for the config subdirectory |
| `NBADCOL` | int | number of the instrument profile's static defective-column segments flagged `BAD_COLUMN` (§5); absent when the profile lists none or the frame shape does not match it |

Masters carry `PRODUUID` and the existing `IMCMBnnn` / `IMREJnnn` input lists.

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
| `PRODUUID`, `PRODSUPR` | uuid4 of this version; the one it replaced (absent for a first version; kept under `superseded/<uuid>/`) |
| `PROCSTAT`, `STATUS`, `FAILFLAG` | `ok`/`failed`, the same in capitals, §3 bits |
| `PIPEVER`, `PIPEGIT`, `PIPECFG`, `PIPEDATE`, `POLCFG` | as §4.1; `POLCFG` hashes `[polarimetry]` + `PIPECFG` |
| `INSTPROF`, `INSTPVER`, `TELESCOP`, `INSTRUME` | from the inputs |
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
  `_proc.fits` `PRODUUID`), `exptime` (s), `used`.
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

1. robo43 processes a night (or a `db run` selection), writing products atomically (temp file +
   rename, with CHECKSUM/DATASUM).
2. robo43 writes `manifest.json` last (temp file + rename). A night directory without a manifest
   is incomplete and must not be loaded.
3. robo43 calls `load-processed <manifest>` once (when it exists); lnapgdb loads the whole batch
   in one transaction keyed by `manifest_uuid` (a re-sent manifest is idempotent).
4. A later reprocessing of the same night writes a new manifest (new `manifest_uuid`) whose
   frames reference new PRODUUIDs and list the replaced ones under `superseded`.
5. **In-place stages.** Re-running astrometry or photometry on an existing `_proc.fits` (e.g.
   `db run --stages astrometry`, `--stages photometry`) rewrites that file under the SAME `PRODUUID`
   with a new `sha256`, and overwrites `<raw stem>_cat.fits` with a new `CATUUID`. No copy goes to
   `superseded/` (the pixels are unchanged; only WCS/photometry cards and the catalogue change).
   Only a re-run of `reduce` creates a new `PRODUUID` (with `PRODSUPR` and a `superseded/` copy).
   `db run` removes `manifest.json` (archived to `manifests/`) before it starts and writes a new one
   when it ends, so the loader sees the new sha256/CATUUID under a new `manifest_uuid` and should
   update the product row for that `PRODUUID` and replace its catalogue. A stage run outside
   `db run` must be followed by `robo43 manifest <night>` before the night is loaded.
6. **Delivered files are final.** Each manifest's `path` and `sha256` describe a file exactly as
   it stays on disk. robo43 does not compress delivered products (no `.fz`). Anything that changes
   a delivered file afterwards (compression, header edits) invalidates its sha256 and requires a
   new manifest; until `robo43 manifest` supports `.fz` products, delivered products must not be
   compressed. (Pre-contract nights such as T80S 20261026, compressed by relphot's own scripts,
   are not deliveries under this contract.)

## 7. What changes in robo43

* `robo43 db run` stops ingesting: it selects frames from lnadb, runs the stages, writes the
  manifest and (later) calls the loader. `robo43 db ingest` and robo43's own `dev` tables are
  left in place but no longer used by `db run`.
* Every frame the run was asked to process gets a manifest entry, including frames that fail before
  reduction (bits 0, 2, 5).
* Photometry: apertures become diameters 1.5-12″ (`photometry.aperture_diameters_arcsec`),
  the separate catalogue file is written for solved frames, PSF photometry is added, and the
  Gaia calibration (XP synthetic photometry, falling back to Gaia photometry) is on by default.
