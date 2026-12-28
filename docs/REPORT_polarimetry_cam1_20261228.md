# Report: first dual-beam polarimetry with robo43 — OPD Cam1, 2026-12-28

Branch `polarimetry` (not committed). Design: `docs/PLAN_polarimetry.md`. This report covers phase 1:
the Cam1 groundwork in the reduction pipeline, the new `robo43.polarimetry` package, the
`robo43 polarimetry` stage, and the first live runs on three standard-star nights.

## 1. What was built

**Reduction groundwork for Cam1** (BC060 0.6 m + IAGPOL, `INSTRUME = Cam1`):

* Instrument profile `data/instruments/cam1.toml`, resolved from TELESCOP/INSTRUME. No overscan
  (`layout.detect_overscan = false`). Gain and read noise come from each frame's header
  (`gain_keyword = GAIN`, `read_noise_keyword = RDNOISE`, `GAINSRC = header`; setting
  `calib.gain_from_header`), with no PTC measurement. Readout mode is built from
  OUTPTAMP/PREAMP/RDNOISE, so the amplifiers (Conventional 1×/2.5×/5.1×, EM 1×/5.1×, iKon) are
  kept apart. Pixel scale is `derive` (`PLATESCL` is not trustworthy). Pooling: bias ±10 nights,
  flats ±30 nights, no `flat_master_roots`.
* Masters are built per camera configuration in `<calibdir>/cfg_<config>/`, and products carry
  `CALSUB`. Without this one master bias would be applied across amplifiers, and mixed-amplifier
  flats abort the flat build. A dark is not used in a configuration without a bias.
* Kinetics cubes (about 10 % of Cam1 frames, NAXIS3 = 30-100) are collapsed by the mean in the
  reader (`NCOLLAPS`, `COLLMETH`). Saturation is tested on the per-pixel maximum over the planes,
  and photon and read-noise variance are divided by N. Cosmic-ray rejection is skipped for
  collapsed cubes: in a first run it clipped the cores of HR 3708.
* `POLAR` / `PHOTOPOLARIMETRY` / `POLARIMETRY` map to instmode `POLARIMETRY` (`PHOT` → `PHOTOMETRY`).
* The two-sided flat level check (0.20-0.70 × saturation on the bias-subtracted median) was
  already enforced; tests were added for saturated (65535) and bias-level (~415 ADU) "flats".

**Polarimetry package** `src/robo43/polarimetry/` (7 modules, 56 synthetic tests):

* `sequences`: `pol_frame_from_header` for Cam1 (`LAMINA` L0-LF / `LAM-POS`, ψ = 22.5°·position)
  and SPARC4 (`WPSEL` L2/L4, `WPPOS`, `WPANG`, `NSEQ`, `SEQINDEX`, `CYCLIND`, `CHANNEL`, `CALW`).
  `group_cam1` uses heuristic grouping: it drops acquisition/test frames, keys on night, object,
  filter, configuration and exposure, splits on gaps and repeated positions, and accepts mid-cycle
  starts, retries and truncated cycles. `group_sparc4` groups explicitly from the database keywords.
* `beams`: the beam offset is the peak of the pairwise-displacement histogram, with a
  chance-alignment test; `pair_beams` pairs the two images.
* `photometry`: both beams in 10 apertures, local sky with all other beams masked, recentring,
  and a per-frame shift.
* `stokes`: half-wave (z = Q cos 4ψ + U sin 4ψ) and quarter-wave (with V) fits, with k solved
  jointly. Errors come from both the residuals and the photon noise. P, debiased P, θ with
  configurable θ0/sign and instrumental Q/U. The best aperture is chosen per star.
* `product`: one MEF per sequence (`POLSRC`, `POLAPER`, `POLFRAME`).

**Stage** `robo43 polarimetry --outdir DIR <reduced products>`. It groups and processes
sequences in parallel (`--np`) and writes `<night>/polarimetry/<object>_<filter>_<first raw
stem>_pol.fits` and `polarimetry_status.csv`. A failing sequence is recorded (status failed plus
flag bits) and never stops the run. It is registered in `db run` as stage `polarimetry`. Settings
live in section `[polarimetry]`. There are no robo43 database tables: by the user's decision of
2026-12-28, lnapgdb loads robo43's files from the per-night manifest (`docs/CONTRACT_lnapgdb.md`).

Tests: 992 passed, 1 skipped (916 before this work); ruff clean on all new and changed files.

## 2. The data (from lnapgdb and a read of all 19,441 Cam1 polarimetry headers)

* Cam1 `PHOTOPOLARIMETRY` in lnadb `dev`: 9,051 OBJECT frames over 38 nights (2026-02-13 to
  12-12), 5,950 FLAT, 3,855 ZERO and 585 DARK. All are iXon serial 4335 (1024²); the iKon frames
  are not polarimetry.
* The grouping rule found 643 sequences of at least 4 positions (7,564 frames) in 2026: 302 of
  positions 0-15, 192 of 0-7, 115 of 0-3 + 8-11, and 34 irregular.
* Beam offset, unbinned: F1 (61.8, 60.6) px … F4 (57.8, 57.0) px on most nights; mirrored in x on
  2026-02-13; different on 2026-03-16; half that at 2×2 binning. It is measured per sequence.
* SPARC4 polarimetry (70k OBJECT frames from 2026-09-19) cannot be read until its hosts are back
  (2027-02), so the SPARC4 code is tested on synthetic headers only.

## 3. Live runs

Units `cam1-*` (transient systemd), on frames from `/mnt/sto01/bc060`; outputs are in
`/ssdsto1/data/mnt/cam1-test` (1.2 GB). These runs used `--np 4` and started before the user's
resource rule of the same afternoon (load gate and `--np 2`). Memory peaked at about 1.3 GB.

### 3.1 Reduction

| night | sequence(s) | configuration | masters applied | status |
|---|---|---|---|---|
| 2026-06-28 | HD 110984 F2, 16 positions, 8 s | Conventional 5.1×, gain 0.7, RN 5.7 | bias (50 frames, 405 ADU), F2 flat (51 accepted, 0 rejected), mask; no dark | 16 `reduced_degraded` (no dark) |
| 2026-07-17 | HD 176425 F2, 16 positions, 0.3 s | Conventional 5.1× | bias, F2 flat, mask; no dark | 18 `reduced_degraded` (no dark) |
| 2026-02-13 | HR 3708 F1-F4, 8 positions each, 30-plane cubes | EM 5.1×, gain 3.6, RN 17.2 (3.14 effective after collapsing) | no bias (none for this amplifier within ±10 nights or 30 days back), no dark, no mask; flats F2/F3/F4 (one cube each; F4 pooled from frame 88); F1 flat rejected (12,829 ADU) | 32 `reduced_degraded` |

Median ERR matches √(S + RN²) on 2026-06-28 and √((S + RN²)/30) for the 2026-02-13 cubes. The
2026-02-13 frames keep the bias pedestal (about 1640 e⁻), so their ERR is roughly 2.5× too high
and their flat also divides the pedestal.

### 3.2 Polarimetry

θ is instrumental: θ0 = 0, sign +1, the upper beam treated as extraordinary, instrumental Q/U = 0.
σ is the larger of the residual and photon-noise errors.

| target | filter, night | positions | P ± σ (%) | θ (°) | k | σ_fit / σ_z,photon | aperture (px) | pairs | beam offset (px) | expected |
|---|---|---|---|---|---|---|---|---|---|---|
| HD 110984 | F2, 06-28 | 16 | **5.544 ± 0.032** | 177.9 | 1.011 | 0.00089 / 0.00091 | 14 | 29 | (60.73, 59.05) | ≈ 5.5-5.6 % |
| HD 176425 (unpolarised) | F2, 07-17 | 16 | **0.080 ± 0.037** | 83 | 0.999 | 0.00105 / 0.00106 | 14 | 3 | (60.54, 59.08) | < 0.1 % |
| HR 3708 | F1, 02-13 | 0-3, 8-11 | 2.87 ± 0.02 | 146.6 | 0.985 | 0.00045 / 0.00009 | 16 | 8 | (−62.59, 60.58) | 3.1-3.8 % (raw probe) |
| HR 3708 | F2, 02-13 | 0-3, 8-11 | 1.8 ± 1.0 (**saturated**) | 150 | 0.979 | 0.0203 / 0.0001 | 16 | 8 | (−60.62, 58.91) | — |
| HR 3708 | F3, 02-13 | 0-3, 8-11 | 0.2 ± 1.2 (**saturated**) | 93 | 0.972 | 0.0240 / 0.0001 | 16 | 10 | (−59.66, 57.99) | — |
| HR 3708 | F4, 02-13 | 0-3, 8-11 | 1.1 ± 1.2 (**saturated**) | 146 | 0.948 | 0.0244 / 0.0001 | 16 | 12 | (−58.52, 56.56) | — |

Each sequence took 5-10 s. Every offset came from the field itself (`offset_method = field`);
the HD 176425 field is sparse, with only 3 pairs.

* **HD 110984 and HD 176425 behave as expected.** The residual scatter equals the photon noise,
  k ≈ 1, and the unpolarised standard is consistent with zero at 2σ. HD 110984 agrees with the
  raw-data probe of the same night (5.62 %) and of 07-17 (5.47 %).
* **HR 3708 F2-F4 are unusable:** the target saturates (65535 ADU), the stage marks the sequence
  "target pair saturated", and σ_fit is about 200× the photon noise.
* **HR 3708 F1 (2.87 %) is lower than expected.** The field stars give 3.2-3.7 %. Candidate
  causes, none verified: no bias (the pedestal enters both beams and dilutes z), peaks of 37-42k
  ADU possibly in the non-linear range of the EM amplifier, and the 8-position set. It stays open.

### 3.3 Observations

* **Aperture size matters.** P falls with radius until the aperture holds the whole star:
  HD 110984 goes from 6.9 % at r = 3 px to 5.5 % at r = 14-16 px, and HD 176425 from 2.4 % to
  0.08 %. The smallest-σ choice picked the large apertures here, but faint stars, where large
  apertures are noisy, may still be biased. Possible fixes: an aperture chosen as a multiple of
  the FWHM, or a P-versus-radius stability criterion.
* **Target identification is heuristic:** the brightest pair weighted by exp(−(r/150 px)²) from
  the image centre. There is no WCS, so header RA/Dec cannot be placed on the pixels. It found
  HD 110984 (not the brightest pair; r = 51 px), HD 176425 (r = 149 px) and HR 3708 (about 100×
  brighter than the rest).
* **Field stars** in the HD 110984 field (unflagged, SNR > 500) have a median P of 2.8 % at
  θ ≈ 10°, which looks like interstellar polarisation in the field.

## 4. Open items

1. **θ zero point and sign** per period, from polarised standards with known angles, plus a
   curated standards list (Cam1 COMMENT markers are unreliable). Instrumental Q/U from the
   unpolarised standards.
2. **Questions for the observers:** the passbands of F1-F4; whether a quarter-wave plate was ever
   used with Cam1; which beam is ordinary; the analyser orientation per period (the offset turned
   between February and March and differs on 03-16); the true plate scale with and without the
   focal reducer.
3. **HR 3708 F1:** retry with a bias (none exists for EM 5.1× near 2026-02-13; perhaps the
   `OBSTYPE = DARK`, `OBJECT = 'bias'` frames of that night, which are 0.6 s exposures and are
   currently treated as darks), and check EM non-linearity.
4. **Flat bounds for Cam1** (0.20-0.70 × saturation) reject plausible flats at 12.8k and 57.7k
   ADU and the Conventional 1× flats at 4.6-5.7k. Cam1 needs its own limits.
5. **In progress:**
   * the polarimetry settings no longer feed PIPECFG (they changed every product's hash); a
     separate `POLCFG`;
   * flat pooling that skips unusable "flats" before counting them toward the target.
6. **Not yet exercised:** the sparse-field fallbacks (`sparse_checked`, `borrowed`) on real data;
   SPARC4 and quarter-wave on real data; `db run --stages reduce,polarimetry` end to end;
   astrometry of doubled fields; iKon and 2×2-binned frames; Cam1 flats are labelled `_dome` by
   default (`FLATKIND`), which may be wrong.
7. **Manifest:** polarimetry sequences go into the manifest as §2.3 entries of the contract once
   the contract branch is merged.

## 5. Test data

`/ssdsto1/data/mnt/cam1-test` (1.2 GB) holds the reduced frames, masters, polarimetry products,
status files and logs of these runs. The user decided on 2026-12-28 to keep it for now; the contract and PSF
work may reuse it for an integration test.
