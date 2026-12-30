# Plan: dual-beam polarimetry in robo43 (Cam1 first, SPARC4 ready)

Status: design, 2026-12-28. Decisions by the user: the Stokes computation is native to robo43;
phase 1 builds and tests the whole chain on OPD Cam1 data (local) while writing the SPARC4 parts
against its database keywords; the legacy QNAP archive waits until lnapgdb has synced it.

Sources: an lnapgdb inventory of schema `dev` (2026-12-28), a read of all 19,441 Cam1
`PHOTOPOLARIMETRY` headers, a pixel probe of eight nights, and the SPARC4 header ICD
(`lnapgdb/docs/dms/20261210_PE160_ICD_SPARC4-Header-Keywords_v01.md`).

## 1. The data

| | SPARC4 (PE160, 1.6 m) | Cam1 + IAGPOL (BC060, 0.6 m) |
|---|---|---|
| lnadb mode | `sparc4.INSTMODE='POLAR'` | `cam1.INSTMODE='PHOTOPOLARIMETRY'` |
| frames in dev | 70k OBJECT, 75k FLAT, 20k ZERO, 26 nights from 2026-09-19 | 9.1k OBJECT, 6.0k FLAT, 3.9k ZERO, 585 DARK, 38 nights in 2026 |
| reachable now | **no**: `/mnt/sparc4` hosts are off until 2027-02 | yes: `/mnt/sto01/bc060/YYYYMMDD` |
| file | single HDU 1024², one file per channel (CHANNEL 1-4 = g, r, i, z) | single HDU, 1024² iXon (serial 4335); ~10% are kinetics cubes (NAXIS3 30-100) |
| retarder | `WPSEL` L2 (half-wave) / L4 (quarter-wave) | no card; half-wave fits the standards |
| position | `WPPOS` 1-16, `WPANG` = 22.5°·(WPPOS−1) | header only: `LAMINA` L0-LF = `LAM-POS` 0-15 (absent on 4 nights) |
| grouping | `NSEQ`, `SEQINDEX`, `NCYCLES`, `CYCLIND` | none: inferred (§3.2) |
| calibration element | `CALW` CLEAR / POLARIZER / DEPOLARIZER, `CALWANG` | none |
| analyser | `ANALANG` 28.79° | not recorded; the beam offset changed between Feb and Mar 2026 and on 0316 |

Beam geometry measured on Cam1 (unbinned): the two images of a star are 81-87 px apart,
e.g. F1 (61.8, 60.6), F4 (57.8, 57.0) px on most nights, mirrored in x on 2026-02-13, different
on 2026-03-16, half that at 2×2 binning. **The offset is measured per sequence, never
hard-coded.** A quick half-wave fit on the raw probe data already gave HR 3708 P ≈ 3.1-3.8 %,
HD 176425 (unpolarised) 0.02-0.06 %, and HD 110984 5.6/5.5 % on two nights.

## 2. Phase 1 scope

1. **Cam1 instrument profile** (`data/instruments/cam1.toml`): no overscan; gain and read noise
   from the header (`GAIN`, `RDNOISE`, per amplifier); readout mode from the amplifier
   (PREAMP/RDNOISE); plate scale derived from the astrometric solution (`PLATESCL` is not
   trustworthy); filters F1-F4 kept by name until their passbands are confirmed.
2. **Kinetics cubes**: collapse a cube to one 2-D frame before reduction and master building
   (mean of the planes, EXPTIME and read noise scaled accordingly, saturation tested per plane).
3. **Mode aliases**: `POLAR` and `PHOTOPOLARIMETRY` (and legacy `POLARIMETRY`) map to
   `processed_table.instmode = 'POLARIMETRY'`.
4. **Flat quality**: both level bounds enforced for Cam1 (many frames labelled FLAT are
   saturated or at bias level).
5. **Polarimetry stage** `robo43 polarimetry` (new package `robo43.polarimetry`), working on
   the reduced frames of one night: group into sequences → measure the beam offset → pair the
   beams → measure both beams in several apertures at every position → fit Stokes parameters
   per star → write one product per sequence.
6. **Database**: three new tables (§5) and `db run --stages reduce,polarimetry`.
7. **Live test** on Cam1 nights with standards (2026-02-13 HR 3708; 06-28 and 07-17 HD 110984;
   HD 176425 unpolarised; HD 183143, HD 126593, HD 155197), with a REPORT.

Not in phase 1: SPARC4 live runs (code and synthetic tests only), the legacy archive, θ0 and
instrumental-polarisation calibration beyond configurable per-configuration values, and
astrometry of doubled fields (optional; see §3.6).

## 3. Algorithm

### 3.1 Reduction
The existing `reduce` stage, unchanged apart from §2.1-2.4: bias, dark when needed, flat by
filter (pooled within ±30 nights when the night has none), mask, gain to electrons, cosmic
rays. The flat is second order for dual-beam polarimetry (each beam stays on the same pixels and
the per-star `k` absorbs the beam ratio), so a missing flat degrades the frame but does not
block the polarimetry stage.

### 3.2 Sequences
A `SequenceAdapter` per instrument returns ordered groups of frames with a position per frame.

* **SPARC4**: explicit. Key (night, CHANNEL, WPSEL, NSEQ, CALW, exposure), positions from
  `WPPOS` (ψ from `WPANG` after checking it against WPPOS), split by `SEQINDEX` restarting and by
  `CYCLIND`.
* **Cam1**: heuristic, measured on all 2026 headers (643 groups of ≥ 4 positions, 7,564 frames):
  drop acquisition/test frames (`IMAGE` starting `acq`, `test`, `teste`, `calag`, `foco`);
  key (night, normalised OBJECT, FILTER, amplifier/gain, size, binning, EXPTIME); split when a
  position recurs out of order or the gap exceeds 600 s + exposure. Accept starts in mid-cycle,
  skipped and repeated positions, truncated cycles; require ≥ 4 distinct positions (configurable).
  Patterns seen: 0-15, 0-7, 0-3 + 8-11.

### 3.3 Beam offset and pairing
Detect sources on the deepest frame of the sequence (existing photutils detection), histogram
all pairwise displacement vectors inside an annulus of plausible separations (configurable per
profile, e.g. 20-120 px), and take the dominant peak, refined by the flux-matched pairs. Report
the offset, the number of pairs and its scatter in the product. Each pair is (lower-y beam,
upper-y beam); which one is "ordinary" is a per-profile setting (unknown for Cam1; it only flips
the sign of Q and U and is absorbed by θ0).

### 3.4 Photometry of the beams
Positions are fixed by the reference frame and the per-frame shift (cross-correlation or
centroid of the brightest pairs); each beam is recentred per frame. Aperture sums in N radii
(pixels or FWHM multiples, default 10 radii), local sky in an annulus with the partner beam and
neighbours masked, errors from the ERR plane (photon + read noise + sky). Reuse the aperture
and local-background code of `photometry/forced.py`, factored into a pixel-position function.

### 3.5 Stokes fit (IAGPOL / pccdpack; Magalhães et al. 1984, 1996; Pereyra 2000)
For each star and aperture, with ψᵢ the waveplate angle of frame i:

* zᵢ = (Fe,ᵢ − k·Fo,ᵢ) / (Fe,ᵢ + k·Fo,ᵢ), k = ΣFe/ΣFo over complete modulation cycles.
* Half-wave: zᵢ = Q cos 4ψᵢ + U sin 4ψᵢ. Quarter-wave: zᵢ = Q cos² 2ψᵢ + U sin 2ψᵢ cos 2ψᵢ − V sin 2ψᵢ
  (k solved iteratively, because ⟨z⟩ ≠ 0).
* Linear least squares; σ from the residuals and, separately, the photon-noise floor
  (σ_fit ≫ σ_photon is flagged).
* P = √(Q²+U²), θ = θ0 + s·½ atan2(U, Q) with s = ±1 and θ0 per instrument configuration
  (settings, from standards), σθ = 28.65°·σP/P, debiased P = √(P²−σP²) when P > σP, else 0.
* Instrumental Q, U (from unpolarised standards) subtracted when configured.
* The best aperture per star is the one with the smallest σP; all apertures are kept.

### 3.6 Astrometry
Optional. A field of doubled stars confuses the solver, so the solve (when wanted) uses one beam
of each pair as the source list; the WCS is then shared by the whole sequence. Without a
solution the product carries pixel positions and the header RA/Dec only.

## 4. Products

One FITS file per sequence, `<night>/<object>_<filter>_<first-raw-stem>_pol.fits`:

* primary header: instrument, night, object, filter/channel, retarder model, positions, frame
  list (raw names), beam offset and its scatter, θ0 and instrumental values applied, k range,
  PIPEVER/PIPEGIT/PIPECFG, status and flags.
* `POLSRC` table, one row per star: pair id; x/y of both beams; RA/Dec when solved; best
  aperture radius; Q, U, (V), σ each; P, σP, P_debiased; θ, σθ; k; N positions; σ_fit and
  σ_photon; flux and SNR; flags (saturated, edge, partner contaminated, incomplete cycle).
* `POLAPER` table: the same per star × aperture (for re-selection).
* `POLFRAME` table: per frame position, ψ, shift, and the raw/processed file names.

## 5. Database (schema `settings.db.schema_reduced`, created by `db init`)

*Removed with contract v1.8 (2026-12-30): robo43 creates and writes no table; lnapgdb loads the
sequences from the manifest.*

* `polarimetry_sequence`: id, run_id, instrume, night, object, filter/channel, retarder
  (`half`/`quarter`), n_positions, positions, exptime, beam_dx/dy and scatter, n_pairs,
  theta0, product_path, checksum, config_hash, status, fail_flags, created_at; UNIQUE
  (product_path).
* `polarimetry_sequence_input`: sequence_id → polarimetry_sequence ON DELETE CASCADE,
  processed_id → processed_table ON DELETE CASCADE, raw_id, position, psi_deg.
* `polarimetry_source`: sequence_id ON DELETE CASCADE, source number, x/y of both beams,
  ra/dec, aperture, q, u, v and errors, p, p_err, p_debiased, theta, theta_err, k, n_pos,
  sigma_fit, sigma_photon, flux, snr, flags.

`processed_table` rows for the input frames keep `instmode = 'POLARIMETRY'`; the per-frame
`processed_polarimetry` stub stays as it is.

## 6. Open questions for the observers

1. The passbands of Cam1 filters F1-F4 (and FILTER '1', and the B/R/U/clear nights).
2. Was a quarter-wave plate ever used with Cam1 in 2026? (Half-wave fits every standard so far.)
3. Which beam is ordinary, and the analyser orientation per period (the offset turned between
   Feb and Mar 2026 and differs on 0316).
4. θ0 per period, from polarised standards, and the curated standards list (COMMENT markers are
   unreliable).
5. The Cam1 plate scale with and without the focal reducer.
