# `robo43 coadd` and `robo43 colour`: first run on real data (ROBO43, night 2025-08-22)

Date of the test: 2026-12-05 to 2026-12-07. Branch: `coadd-colour` (the two new stages). Bugs found
along the way are fixed on branch `pipeline-fixes` (§7). The products of a full rebuild are kept in
`/ssdsto1/data/ROBO43_reduced/20250822/` (§10).

**Purpose.** Check the new coadd and colour stages end to end on real frames before they are
merged. The data are **not for science**: Hα was flat-fielded with dome flats accepted through a
lowered flat-level threshold, and I was left without a flat. That is deliberate (§2).

## 1. Data

ROBO43, night 2025-08-22, 250 science frames, three OBJECT names on two pointings:

| OBJECT | Filters | Exposures |
|---|---|---|
| `NGC7293` (Helix) | U B V R I Hα | 5 × 30 s each; Hα 5 × 30 s + 1 × 120 s |
| `EtaCar` | U B V Hα | 0.1–5 s, mostly 4 s (U), 0.25 s (B), 0.1 s (V), 0.2 s (Hα) |
| `EtaCarNebula` | U B V R I Hα | 10–60 s |

`EtaCar` and `EtaCarNebula` are about 10′ apart. The default alias table
(`data/config.default.toml`, `"eta car" = ["etacar", "eta carinae", "etacarnebula"]`) merges
them into one target, so the coadd stacks both pointings on one grid as `ETACAR_*`.

## 2. Reduction, astrometry, photometry (existing stages)

All runs used transient systemd units (`MemoryMax=48G`) with scratch under
`/ssdsto1/data/mnt/robo43-coadd-test`.

* **Calibration.**
  * One master bias.
  * Dome flats for U, B, V and R.
  * Hα: dome flats too, via a profile overlay with `[calib] flat_min_level_frac = 0.04`, because
    the Hα dome flats are too faint for the default threshold.
  * I: no usable flat, so I is reduced without flat-fielding (`FLATFIL = NONE`). The I dome flats
    might pass with the same override; not tried.
  * Hα was reduced and processed only after the concurrent relphot job had finished, so the two
    did not compete for the machine.
* **Reduce.**
  * Non-Hα: 190 frames.
  * Hα: 60 frames, all `degraded` (expected: dome flat with the override), 0 failed; peak RSS 6.3 GB.
* **Astrometry.**
  * `rms_max_arcsec = 0.3` rejects many frames of this night; everything was solved or re-solved
    with `--rms-max 0.6`.
  * In total 229 / 250 frames have a WCS with RMS ≤ 0.6″.

  | Set | Solved | Failures |
  |---|---|---|
  | Non-Hα frames that failed at 0.3″, re-solved at 0.6″ | 82 / 90 | 5 with RMS 0.65–1.04″; 3 out of time budget |
  | Hα | 47 / 60 | EtaCar 21/34, EtaCarNebula 20/20, NGC7293 6/6; failures: 12 with RMS 0.60–0.91″, 1 with too few matches |

  * One blind solve of an EtaCar Hα 2 s frame ran for **41 485 s (11.5 h)** despite
    `frame_budget_s = 300`, and then failed anyway (16 matches < 20). See bug 1 in §7.
* **Photometry.** Ran on every frame, but measured only the solved ones: 47 / 60 Hα and 82 / 90 of
  the non-Hα re-solve set. Every unsolved frame crashed with
  `'list' object has no attribute 'ra'` (bug 2 in §7).

## 3. Coadd: all frames (first run)

```
robo43 coadd --instrument robo43 --astrom-rms-max 0.6 --plot --clobber \
  --outdir out/coadd --scratch-dir scratch out/*_proc.fits
```

* **Output:** 12 / 12 groups written: 2 objects × 6 filters.
* **Cost:** peak RSS 8.5 GB, about 1 h 43 min in total; the 40+-frame EtaCar groups dominate.
* **Skipped:** 13 unsolved Hα frames and 8 unsolved U/B frames.

| Group | N | TEXPTIME (s) | Exposures used |
|---|---|---|---|
| ETACAR B | 43 | 184 | 0.1, 0.5, 31 × 0.25, 3 × 2, 2 × 10, 5 × 30 |
| ETACAR Hα | 41 | 565 | 20 × 0.2, 1, 8 × 10, 8 × 30, 4 × 60 |
| ETACAR I | 8 | 180 | 3 × 10, 5 × 30 |
| ETACAR R | 16 | 160 | 16 × 10 |
| ETACAR U | 44 | 253 | 2, 3, 2 × 5, 37 × 4, 3 × 30 |
| ETACAR V | 46 | 123.5 | 33 × 0.1, 0.25, 12 × 10 |
| NGC7293 U B V R I | 5 each | 150 each | 30 s frames |
| NGC7293 Hα | 6 | 270 | 5 × 30, 120 |

**Quality.**

* **NGC7293 (clean case).**
  * The robust sky scatter (MAD) of each coadd is 1.03–1.25 × the median propagated `ERR`; the
    excess is expected from the correlation that resampling introduces.
  * DQ is non-zero on about 6–9 % of pixels.
  * The Hα coadd is excellent.
* **ETACAR (stress case).**
  * The MAD / ERR ratio is 1.1–9.8; the sky here is dominated by the nebula, so the ratio is not
    a noise test.
  * The Hα coadd is excellent.
  * U shows horizontal banding and a gradient.
  * B and V show a dark horizontal band at Dec ≈ −59°42.5′, the rows of Eta Car itself in the
    sub-second frames. The sigma clip cannot remove it, because every short frame carries it.
  * A strip at the right edge comes from the two pointings overlapping only partly.
* **CLIPPED (DQ bit 9).**

  | Group | Pixels with CLIPPED set |
  |---|---|
  | NGC7293 V | 6 % |
  | ETACAR V | 51 % |
  | ETACAR B | 83 % |
  | ETACAR U | 99.8 % |

  The bit means "at least one input was rejected here". With 0.1 s frames scaled × 100 against
  10–30 s frames this happens almost everywhere, so the bit carries little information on mixed
  stacks (§8).

## 4. Coadd: EtaCar without the short exposures (rerun)

```
robo43 coadd --instrument robo43 --astrom-rms-max 0.6 --exptime-min 1 --object "eta car" \
  --plot --clobber --outdir out/coadd_exp1 --scratch-dir scratch out/*_proc.fits
```

* **New option.** `--exptime-min SECONDS` was added for this run. It skips frames with
  `EXPTIME` below the limit, gives the reason in `coadd_status.csv`, and is recorded in
  `coadd_params.json`. It is a CLI option only, so `PIPECFG` does not change.
* **Frames dropped by the 1 s limit.** Every sub-second frame:

  | Filter | Frames dropped |
  |---|---|
  | B | 33 (0.1–0.5 s) |
  | V | 34 (0.1–0.25 s) |
  | Hα | 20 (0.2 s) |

  * U (≥ 2 s), R and I are unchanged.
  * Helix has only 30 s and longer frames and was not rerun.
* **Cost:** 6 groups in 58 min, peak RSS 8.0 GB; the two composites took 45 s each.

Statistics over the well-covered area (pixels with ≥ 90 % of the maximum `EXPMAP`):

| Group | N (all → ≥1 s) | TEXPTIME (s) | Sky rate (e/s) | MAD / ERR | CLIPPED (all → ≥1 s) |
|---|---|---|---|---|---|
| ETACAR B | 43 → 10 | 184.3 → 176.0 | 1.42 → 1.42 | 1.84 → 1.85 | 56.6 % → 34.3 % |
| ETACAR V | 46 → 12 | 123.5 → 120.0 | 2.83 → 2.82 | 2.01 → 2.01 | 42.8 % → 10.5 % |
| ETACAR Hα | 41 → 21 | 565.0 → 561.0 | 0.576 → 0.572 | 9.76 → 9.67 | 37.8 % → 17.0 % |
| ETACAR U / R / I | unchanged | 253 / 160 / 180 | | 1.13 / 3.41 / 2.18 | 99.1 % / 12.7 % / 3.1 % |

(§3 quotes CLIPPED over the whole image, which is why those percentages are higher.)

**Result.**

* The short frames contributed under 5 % of the exposure time (0.7–4.5 %) but most of the rejections.
* Dropping them leaves the sky level and the noise ratio unchanged.
* The dark band at Eta Car's declination is gone from the B and V coadds and from both
  composites (`ETACAR_HaVB_w`, `ETACAR_BVR`).
* The right-edge strip in V is now only a few columns wide.
* B now takes its grid from a 2 s EtaCar-pointing reference frame, which leaves a narrow strip at
  the left edge.
* Eta Car itself stays saturated with a hole at the core in V, as expected without the short
  frames.
* U keeps its banding: its frames are 2–5 s, mostly 4 s, so none fall under the 1 s limit. U's
  CLIPPED fraction stays at 99 %.
* **Conclusion:** for a mixed bright-target sequence, the sub-second acquisitions should not go
  into the deep stack.

## 5. Colour

```
robo43 colour --instrument robo43 --match-psf --clobber --outdir out/colour \
  --r <R coadd> --g <G coadd> --b <B coadd> --name <name> [--for-print] [--rgb-weights R G B]
```

Each composite took about 40 s with a peak RSS of 3.6 GB.

| Composite | Channels (R, G, B) | PSF FWHM matched (px) | Result |
|---|---|---|---|
| `NGC7293_BVR` | R, V, B | 4.4–4.5 | Natural colours: [O III]-green core, red Hα rim. |
| `NGC7293_HaVB` (+ print PNG) | Hα, V, B | 4.4–4.5 | Good nebula; stars look green (no colour balance between a narrow and two broad bands). |
| `ETACAR_HaVB` | Hα, V, B | 5.0–5.75 | Nebula weak. Hα sky rate 0.55 e/s against V 3.36 e/s, and the Lupton stretch is common to all channels. |
| `ETACAR_HaVB_w` | Hα, V, B, `--rgb-weights 5 1 1` | 5.0–5.75 | Nebula strong in red; stars green/cyan. The dark band and the edge strip of §3 remain. |
| `ETACAR_BVR` | R, V, B | 5.0–5.75 | Same band and strip as the B/V coadds. |

`--name` is normalised like an OBJECT (`NGC7293_HaVB` → `NGC7293HAVB` in the file name), which is
surprising for a free-form label (§8).

## 6. Resource use

| Step | Peak RSS | Wall time |
|---|---|---|
| reduce (Hα, 60 frames) | 6.3 GB | — |
| photometry (60 frames) | 0.2 GB | ~1 min |
| coadd, 12 groups, 250 inputs | 8.5 GB | 1 h 43 min |
| coadd, 6 EtaCar groups, `--exptime-min 1` | 8.0 GB | 58 min |
| colour, one composite | 3.6 GB | ~40 s |

## 7. Bugs found in the existing pipeline (fixed on `pipeline-fixes`)

1. **`frame_budget_s` was not enforced inside a solve** (`astrometry/solve.py`).
   * The budget was checked only between rungs of the fallback ladder.
   * The `astrometry` package cannot interrupt `Solver.solve`: its log-odds callback fires only
     when a match is found, so a hopeless blind solve runs to exhaustion (11.5 h here).
   * **Fix:** every solve attempt now runs in a forked child, which inherits the loaded index
     files copy-on-write and is killed when the remaining budget runs out. The frame is then
     reported unsolved with a `frame_budget_s` reason, or the best rejected match is kept if
     there was one.
   * **Tests:** a slow solve is killed within the budget, and a child's result or error comes
     back to the parent. The real mini-sample end-to-end solve still passes, in 1.5 s.
2. **Photometry crashed on unsolved frames** (`photometry/catalog.py`).
   * `WCS(header)` on a header without `CTYPE` returns a non-celestial WCS object, not `None`.
   * Its `sky_centroid` is a list, which gave `'list' object has no attribute 'ra'`. The pixel
     scale derived from it would also have been 3600″/px.
   * **Fix:** `measure_sources` treats a non-celestial WCS as no WCS. RA/Dec come out NaN, and the
     pixel scale falls back to `ASTRSCL` or the instrument profile.
   * **Test:** a regression test reproduces the original error.
3. **Product names lost the exposure time and the sequence number** (`cli/reduce.py`).
   * `path.stem.rsplit(".", 1)[0]` also stripped the inner dot of ROBO43 raw names, so
     `…_B-Bessel_2.00s_0000.fits` became `…_B-Bessel_2_proc.fits`.
   * Two frames started in the same second with the same filter would have overwritten each other.
   * It also broke the mapping from raw names to product names in this test.
   * **Fix:** `proc_filename()` strips only a FITS extension (`.fits`, `.fit`, `.fts`, plus
     `.fz` / `.gz`). Names now come out as `…_2.00s_0000_proc.fits`.
   * Products reduced earlier keep their old names. Re-reducing a night writes the new names next
     to the old ones rather than over them.

## 8. Open design points (not changed)

* **Grouping by name only.** EtaCar and EtaCarNebula (two pointings) are merged by the alias
  table. Options:
  * split the alias;
  * or group by OBJECT *and* pointing (e.g. cluster by reference-frame overlap).

  The coadd's `OBJECT` card is copied from the reference frame (`EtaCarNebula`), while the file
  name uses the alias key (`ETACAR`).
* **CLIPPED on mixed stacks.** Replace the bit with a count of rejected inputs per pixel (an extra
  plane), or set it only above a fraction of the inputs.
* **Narrow-band channels in `colour`.** With equal weights an Hα channel is swamped by broad
  bands. Options:
  * an automatic balance (e.g. scale each channel by its sky noise or by a star-colour reference);
  * or at least document `--rgb-weights` for narrow-band composites.
* **`--name`** should be kept verbatim (only sanitised for the file system).
* **Short exposures.** `--exptime-min` (new on `coadd-colour`, §4) is opt-in. A default could be
  derived from the group, e.g. drop frames shorter than 1/10 of the group's longest exposure.
* `docs/INTERFACE_CONTRACT.md` still lacks the coadd and colour product layout.

## 9. Reproduction

Scripts used (kept only until this report was written; the scratch directory was then removed):

```
# coadd, all frames
python3 -m robo43.cli.main coadd --instrument robo43 --astrom-rms-max 0.6 --plot --clobber \
  --outdir $O/coadd --scratch-dir $S/scratch $O/*_proc.fits
# coadd, EtaCar, no sub-second frames
python3 -m robo43.cli.main coadd --instrument robo43 --astrom-rms-max 0.6 --exptime-min 1 \
  --object "eta car" --plot --clobber --outdir $O/coadd_exp1 --scratch-dir $S/scratch $O/*_proc.fits
# colour
python3 -m robo43.cli.main colour --instrument robo43 --match-psf --clobber --outdir $O/colour \
  --r $C/ETACAR_HALPHA_coadd.fits --g $C/ETACAR_V_coadd.fits --b $C/ETACAR_B_coadd.fits \
  --name ETACAR_HaVB_w --rgb-weights 5 1 1
```

Hα reduction used a config overlay, `robo43 reduce --instrument robo43 --config robo43_ha.toml`:

```toml
[calib]
flat_min_level_frac = 0.04
```

Astrometry (re-)solves: `robo43 astrometry --instrument robo43 --index-dir ~/Documents/.astrometry
--in-place --max-sources 400 --rms-max 0.6 --np 8`; photometry: `robo43 photometry --instrument
robo43 --in-place --catalog-csv --np 8`.

## 10. Rebuild with kept products (2026-12-07)

The products of §§2–5 were removed with the scratch directory, so the whole chain was rebuilt from
the raw frames with the fixed code. Unlike the test, these products are **kept**, for now, in
`/ssdsto1/data/ROBO43_reduced/20250822/`:

| Subdir | Contents | Size |
|---|---|---|
| `processed/` | 250 `*_proc.fits` (new names, WCS in place), `calib/` and `calib_ha/` masters, `proc_status_{main,ha}.csv`, `astrometry_status.csv`, logs | 59 GB |
| `coadded/` | 12 coadds (`<OBJECT>_<FILTER>_coadd.fits` + PNG), `coadd_status.csv`, `coadd_params.json`, `coadd.log` | 3.5 GB |
| `coloured/` | `NGC7293BVR`, `NGC7293HAVB` (+ 300 dpi `_print.png`), `ETACARBVR`, `ETACARHAVB`, `ETACARHAVBW`: PNG, RGB FITS cube, JSON | 0.9 GB |
| `logs/` | `rebuild.sh`, `rerun_coadd_colour.sh` and their output | — |

`robo43_halpha_domeflat.toml` (the §9 Hα overlay) sits next to them.

**Code.** Reduce and astrometry ran from `pipeline-fixes`, coadd and colour from `coadd-colour`.
Coadd ran with `--astrom-rms-max 0.6 --exptime-min 1` for every group, so the EtaCar stacks are the
§4 ones; NGC7293 has no frame under 30 s and is unchanged. Photometry was not run (not needed for
coadd or colour).

**Results.**
* Reduce: 190 + 60 frames, all `degraded` (no darks, no mask; I-Bessel also without a flat), 0 failed.
* Astrometry: 229 / 250 solved in 14 min. The unsolved 21 are the same frames as in §2 (13 short Hα,
  8 U/B). Four of them were stopped by the 300 s `frame_budget_s` — the §7.1 fix working on real
  data; the slowest frame took 309 s, against 11.5 h before the fix.
* Coadd: 12 / 12 groups, 61 min, peak RSS 8.2 GB. N and TEXPTIME match §4 exactly
  (EtaCar B 10 / 176 s, V 12 / 120 s, Hα 21 / 561 s).
* Colour: 5 / 5 composites, 3.5 min. They look as in §§4–5: no dark band on EtaCar.

**Bug 4 (fixed on `coadd-colour`).** The first rebuild attempt wrote 0 / 12 coadds:
`coadd_frames` passed `--scratch-dir` to `tempfile.TemporaryDirectory(dir=...)`, which does not
create a missing directory (`FileNotFoundError`). `coadd_frames` now creates `scratch_dir` (with
parents) first; colour goes through the same function. Regression test
`test_missing_scratch_dir_is_created` fails with the original error without the fix. Full suite:
855 passed.
