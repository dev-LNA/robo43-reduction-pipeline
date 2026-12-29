# Detection threshold and kernel: fake-star injection/recovery on T80S frames (2026-12-28)

Code: branch `lnapgdb-contract` at b3bd3df, harness `scripts/injection_test.py`. No config default was changed. relphot is not used as a reference.

## Recommendation

- Keep `photometry.detect_thresh = 1.5` and `detect_kernel_scale = 0` (SExtractor 3x3 `default.conv`), i.e. the current defaults.
- 1.5σ is 0.28-0.33 mag deeper (50 % detection) than 2σ, 0.68-0.80 mag deeper than 3σ and 1.18-1.39 mag deeper than 5σ, in all four frames.
- Noise-induced spurious detections are 0.04-0.25 % at 1.5σ. The threshold applies to the unfiltered sky RMS, so 1.5σ with this kernel plus 5 connected pixels is already about 4σ per filtered pixel.
- The threshold hardly affects the photometry of a given source (same fakes at 1.5, 2 and 3σ: medians within 0.05 mag). Bright-star 6" flux shifts by at most 0.018 mag between 1.5 and 5σ, closest to the PSF model's value at 1.5σ; the 3" aperture correction moves by at most 0.007 mag.
- Price: 610 s against 490 s per crowded full frame (+2 min, +24 %), 7.4 GB against 6.7 GB peak RSS.
- 2σ is the fallback if compute matters: 0.3 mag shallower, 19 % fewer sources on the crowded frame.
- The deeper catalogue gains mainly in PSF photometry. In a 6" aperture at S/N >= 5 the gain from 2σ to 1.5σ is only 0.00-0.15 mag.

Release-time filtering (not part of the catalogue stage):

- A PSF S/N >= 5 cut removes almost nothing: detection at 1.5σ already corresponds to optimal S/N 6-11 (crowded or not), and on the three well-filled frames 89-99 % of detections have PSF S/N >= 5 (G23: 53 %, the rest being mostly column artefacts).
- Use `FLAGS_PSF & 252 == 0`, and a bad-column mask (see "Column defects").
- Magnitudes at true S/N 5-10 are biased bright by 0.08-0.13 mag (PSF, uncrowded to moderately crowded) and 0.35 mag (very crowded), a selection effect of being detected at all. Release products that need unbiased magnitudes should cut at S/N >= 10-20.

## Method

- Frames (read only, `/mnt/sto01/T80S/reduced`, night 20261026 not used). 3000 x 3000 px central cutouts, 1/9.45 of the frame area. Full-frame source counts are 9.45-9.83 times the cutout counts on the frame where both were measured, and the seeing estimate is 3.51 px (full) against 3.53 px (cutout).

| label | frame (night/file) | filter | exp s | PSF FWHM px (") | noise e- | m5 | fakes / detections |
|---|---|---|---|---|---|---|---|
| R35 | 20251104/TOO-20251105-030559 | R | 90 | 4.01 (2.22) | 53.5 | 11.83 | 1500 / 30735 |
| R24 | 20260109/TOO-20260110-061800 | R | 90 | 2.81 (1.56) | 22.8 | 13.14 | 1500 / 58457 |
| G23 | 20250629/TOO-20250630-001939 | G | 33 | 2.86 (1.58) | 12.0 | 13.86 | 1500 / 1216 |
| G36 | 20250418/TOO-20250419-004611 | G | 20 | 4.18 (2.32) | 9.4 | 13.79 | 1500 / 6475 |

`m5` is the instrumental magnitude (zero point 20) of the 5σ optimal-extraction limit: flux = 5 x median ERR x sqrt(n_eff) of the PSF. For the R35 frame, calibrated PSF magnitude = instrumental + 8.231 (ZPPSF 28.231), so the 1.5σ 50 % limit of 11.28 is about 19.5 mag.

- Fakes: the cutout's own PSFEx model at random sub-pixel positions, Poisson noise added to SCI and ERR; 3 realisations of 1500 per frame, identical across thresholds. 80 % uniform in [m5-2.25, m5+1.0], 20 % in [m5-5, m5-2.25]. Positions are >= 1.5 FWHM from detections with S/N >= 3, >= 6 FWHM from each other and >= 3" from bad pixels.
- Added density: 2.6 % (R24) and 4.9 % (R35) of the detections; 23 % (G36) and 123 % (G23) in the sparser fields, where the area covered by fakes is still about 1 %.
- Measurement: the pipeline's own `measure_sources`, `measure_psf` (which builds its PSF model from the injected image) and `aperture_correction`.
- Matching: nearest, one-to-one, within max(1 px, 0.3 FWHM). Chance matches with the uninjected image's detections are removed from the completeness.
- Completeness: 0.25 mag bins (about 280 fakes per faint bin, about ±3 %), non-increasing fit, interpolated 50 % and 90 % crossings.
- Spurious rate: identical detection on the negated image (2 x background - SCI).
- Re-detection: fraction of detections found in the next exposure of the same field, corrected for chance matches. It is a lower limit on the real fraction, since the second exposure is incomplete too.

## Completeness

Instrumental magnitude at 50 % and 90 % completeness; in brackets the true optimal-extraction S/N there. Larger magnitude = deeper. "aper" requires a 6" aperture S/N >= 5, "PSF" a PSF-fit S/N >= 5. "bright" is detection completeness at true S/N > 20.

| frame | σ | det 50 % | det 90 % | aper 50 % | aper 90 % | PSF 50 % | PSF 90 % | bright |
|---|---|---|---|---|---|---|---|---|
| R35 | 1.5 | 11.28 (8.3) | 10.97 (11.1) | 11.04 (10.3) | 10.64 (15.0) | 11.27 (8.4) | 10.97 (11.1) | 0.995 |
| R35 | 2 | 10.98 (11.0) | 10.72 (13.9) | 10.91 (11.7) | 10.59 (15.7) | 10.98 (11.0) | 10.72 (13.9) | 0.996 |
| R35 | 3 | 10.57 (16.0) | 10.33 (20.0) | 10.57 (16.0) | 10.32 (20.2) | 10.57 (16.0) | 10.32 (20.1) | 0.997 |
| R35 | 5 | 10.04 (26.1) | 9.78 (33.0) | 10.04 (26.1) | 9.78 (33.3) | 10.04 (26.1) | 9.78 (33.0) | 0.807 |
| R24 | 1.5 | 12.29 (10.9) | 11.81 (17.1) | 12.08 (13.3) | 11.53 (22.1) | 12.29 (10.9) | 11.81 (17.1) | 0.963 |
| R24 | 2 | 12.00 (14.3) | 11.63 (20.2) | 11.93 (15.3) | 11.54 (21.8) | 12.00 (14.3) | 11.63 (20.2) | 0.971 |
| R24 | 3 | 11.61 (20.5) | 11.32 (26.7) | 11.61 (20.6) | 11.32 (26.8) | 11.61 (20.5) | 11.32 (26.7) | 0.930 |
| R24 | 5 | 11.11 (32.5) | 10.84 (41.6) | 11.11 (32.5) | 10.84 (41.6) | 11.11 (32.5) | 10.84 (41.6) | 0.651 |
| G23 | 1.5 | 13.59 (6.4) | 13.29 (8.5) | 12.94 (11.7) | 12.57 (16.4) | 13.59 (6.4) | 13.29 (8.5) | 0.996 |
| G23 | 2 | 13.26 (8.7) | 13.01 (11.0) | 12.94 (11.8) | 12.56 (16.6) | 13.26 (8.7) | 13.01 (11.0) | 0.998 |
| G23 | 3 | 12.79 (13.4) | 12.54 (16.9) | 12.74 (14.0) | 12.48 (17.8) | 12.79 (13.4) | 12.54 (16.9) | 0.998 |
| G23 | 5 | 12.20 (23.1) | 12.02 (27.3) | 12.20 (23.1) | 12.02 (27.4) | 12.20 (23.1) | 12.02 (27.3) | 0.902 |
| G36 | 1.5 | 13.41 (7.1) | 13.12 (9.3) | 13.12 (9.3) | 12.72 (13.4) | 13.41 (7.1) | 13.09 (9.5) | 0.984 |
| G36 | 2 | 13.13 (9.1) | 12.90 (11.3) | 13.03 (10.0) | 12.71 (13.5) | 13.13 (9.1) | 12.90 (11.3) | 0.984 |
| G36 | 3 | 12.67 (14.0) | 12.44 (17.3) | 12.67 (14.0) | 12.44 (17.3) | 12.67 (14.0) | 12.44 (17.3) | 0.988 |
| G36 | 5 | 12.12 (23.2) | 11.94 (27.5) | 12.12 (23.2) | 11.94 (27.5) | 12.12 (23.2) | 11.94 (27.5) | 0.900 |

- PSF S/N >= 5 completeness equals detection completeness: detection, not the PSF fit, sets the limit.
- "bright" drops at 5σ because that limit lies above S/N 20. On the very crowded R24 frame 3-4 % of bright fakes are lost even at 1.5-2σ (blends).

## Photometry of recovered fakes

Median bias / robust scatter (mag, recovered minus injected) by true S/N. PSF offset at S/N > 50 is 0.013 mag or less in every configuration and is already subtracted from the PSF columns. The 6" aperture columns are relative to the bright-star offset ("aper offset"), which the Gaia zero point absorbs. APCOR for the 6" aperture is 0 by definition (it is the reference aperture).

| frame | σ | PSF 5-10 | PSF 10-20 | PSF 20-50 | aper 5-10 | aper 10-20 | aper 20-50 | aper offset | common PSF 10-20 | common aper 10-20 |
|---|---|---|---|---|---|---|---|---|---|---|
| R35 | 1.5 | -0.13/0.19 | +0.02/0.13 | +0.00/0.06 | -0.00/0.46 | +0.11/0.31 | +0.04/0.14 | +0.191 | -0.03/0.11 | +0.00/0.25 |
| R35 | 2 | -0.24/0.25 | +0.01/0.12 | +0.01/0.06 | -0.23/0.36 | +0.09/0.30 | +0.04/0.14 | +0.194 | -0.02/0.12 | +0.02/0.25 |
| R35 | 3 | -- | +0.01/0.12 | +0.02/0.07 | -- | +0.02/0.25 | +0.05/0.15 | +0.197 | +0.01/0.12 | +0.03/0.25 |
| R35 | 5 | -- | -- | +0.02/0.07 | -- | -- | +0.04/0.14 | +0.203 | -- | -- |
| R24 | 1.5 | -0.35/0.30 | +0.00/0.17 | +0.02/0.09 | -0.55/0.61 | -0.09/0.48 | -0.03/0.24 | +0.174 | -0.14/0.16 | -0.36/0.33 |
| R24 | 2 | -0.52/0.19 | -0.03/0.17 | +0.03/0.09 | -0.77/0.37 | -0.19/0.43 | -0.04/0.24 | +0.176 | -0.14/0.16 | -0.37/0.35 |
| R24 | 3 | -- | -0.13/0.16 | +0.03/0.09 | -- | -0.42/0.34 | -0.08/0.24 | +0.178 | -0.13/0.16 | -0.41/0.35 |
| R24 | 5 | -- | -- | +0.02/0.09 | -- | -- | -0.10/0.22 | +0.178 | -- | -- |
| G23 | 1.5 | -0.09/0.14 | -0.02/0.11 | -0.01/0.05 | -0.09/0.46 | +0.02/0.26 | +0.03/0.14 | +0.126 | -0.03/0.09 | -0.00/0.21 |
| G23 | 2 | -0.14/0.12 | -0.02/0.11 | -0.01/0.05 | -0.05/0.44 | +0.02/0.26 | +0.03/0.13 | +0.131 | -0.03/0.09 | +0.01/0.20 |
| G23 | 3 | -- | -0.03/0.09 | -0.01/0.05 | -- | +0.03/0.20 | +0.03/0.14 | +0.136 | -0.03/0.09 | +0.03/0.20 |
| G23 | 5 | -- | -- | -0.01/0.05 | -- | -- | +0.04/0.13 | +0.144 | -- | -- |
| G36 | 1.5 | -0.08/0.16 | -0.02/0.10 | -0.01/0.05 | -0.00/0.31 | +0.04/0.20 | +0.01/0.09 | +0.141 | -0.04/0.09 | +0.01/0.18 |
| G36 | 2 | -0.12/0.13 | -0.02/0.10 | -0.01/0.05 | -0.02/0.28 | +0.05/0.20 | +0.01/0.10 | +0.143 | -0.04/0.09 | +0.02/0.18 |
| G36 | 3 | -- | -0.02/0.09 | -0.01/0.05 | -- | +0.04/0.18 | +0.02/0.09 | +0.145 | -0.02/0.08 | +0.04/0.17 |
| G36 | 5 | -- | -- | -0.01/0.05 | -- | -- | +0.03/0.09 | +0.150 | -- | -- |

- The aperture offset equals -2.5 log10 of the PSF model's 6" encircled energy (0.184, 0.174, 0.119, 0.139 mag for R35, R24, G23, G36) within 0.008 mag at 1.5σ. It grows by 0.012-0.018 mag towards 5σ: the local background excludes less of each star's wings when segments are smaller.
- "common" restricts to fakes recovered at 1.5, 2 and 3σ alike: the thresholds then agree, so differences in the other columns are selection, not measurement.
- On the very crowded R24 frame aperture scatter at S/N 10-20 is 0.34-0.48 mag against 0.16-0.17 mag for PSF. Use PSF photometry in crowded fields.
- The 5-10 bin at 2σ and above is empty or small and selection-dominated.

## Spurious detections and aperture correction

Counts per cutout, default kernel. "noise spurious" is the negated-image count over the positive count, both excluding positions within 4 px of a defect column.

| frame | σ | detections | negated, all | at defect columns (pos / neg) | noise spurious | PSF S/N>=5 | re-detected | 3" APCOR (n) |
|---|---|---|---|---|---|---|---|---|
| R35 | 1.5 | 30735 | 798 | 462 / 787 | 11 (0.04 %) | 30492 | 0.93 | -0.364 (474) |
| R35 | 2 | 25353 | 747 | 363 / 744 | 3 (0.01 %) | 25234 | 0.91 | -0.363 (595) |
| R35 | 3 | 14354 | 705 | 212 / 705 | 0 (0.00 %) | 14278 | 0.89 | -0.362 (835) |
| R35 | 5 | 7313 | 638 | 110 / 638 | 0 (0.00 %) | 7258 | 0.94 | -0.360 (1062) |
| R24 | 1.5 | 58457 | 191 | 436 / 132 | 59 (0.10 %) | 57619 | 0.84 | -0.177 (263) |
| R24 | 2 | 47430 | 152 | 380 / 115 | 37 (0.08 %) | 46857 | 0.83 | -0.175 (462) |
| R24 | 3 | 36309 | 109 | 295 / 78 | 31 (0.09 %) | 35865 | 0.82 | -0.172 (790) |
| R24 | 5 | 27662 | 64 | 217 / 42 | 22 (0.08 %) | 27305 | 0.83 | -0.170 (1139) |
| G23 | 1.5 | 1216 | 255 | 422 / 253 | 2 (0.25 %) | 640 | 0.92 | -0.185 (65) |
| G23 | 2 | 993 | 252 | 415 / 250 | 2 (0.35 %) | 520 | 0.91 | -0.185 (56) |
| G23 | 3 | 784 | 249 | 394 / 248 | 1 (0.26 %) | 389 | 0.93 | -0.181 (89) |
| G23 | 5 | 673 | 237 | 384 / 237 | 0 (0.00 %) | 294 | 0.96 | -0.178 (91) |
| G36 | 1.5 | 6475 | 221 | 653 / 208 | 13 (0.22 %) | 5760 | 0.92 | -0.377 (609) |
| G36 | 2 | 5497 | 199 | 626 / 199 | 0 (0.00 %) | 4942 | 0.93 | -0.376 (699) |
| G36 | 3 | 4460 | 192 | 593 / 192 | 0 (0.00 %) | 3946 | 0.95 | -0.375 (736) |
| G36 | 5 | 3461 | 185 | 561 / 185 | 0 (0.00 %) | 2965 | 0.95 | -0.373 (807) |

- Aperture correction stays empirical everywhere; fewer isolated stars at depth (n from 1139 to 263 on R24, 91 to 65 on G23), still far above `apcor_min_stars = 10`.
- Re-detection fractions vary little with threshold, so lower thresholds do not add a markedly less reliable population at PSF S/N >= 5.

### Column defects

- Most negated-image detections (and as many positive ones) lie along a few columns: full-frame x (0-based) about 3279, 4134, 4435, 4994 and 5594 inside the cutout. Most of them persist at 5σ, so they are not a threshold issue.
- On the sparse G23 frame they are about a third of the whole 1.5σ catalogue (422 of 1216), 10 % on G36, under 2 % on the crowded R frames.
- `FLAGS_PSF & 252` flags 97 % (G23), 94 % (G36), 72 % (R24) and 32 % (R35) of those within 2 px of the columns. G23 marks them `DQ.DEAD`; on R35 they carry only `DQ.COSMIC_RAY`.
- Follow-up: add these columns to the T80S bad-column mask (only the central 3000 columns were examined).

## Kernel: default.conv against a Gaussian of 1 x seeing FWHM

The threshold multiplies the unfiltered sky RMS, so the same number means a much higher significance for a wider kernel. Gaussian thresholds 0.75 and 1.0 were added to compare at similar spurious rates.

| frame | kernel, σ | det 50 % | det 90 % | noise spurious | at defect columns | PSF S/N>=5 x re-detected |
|---|---|---|---|---|---|---|
| R35 | default.conv 1.5 | 11.28 | 10.97 | 0.04 % | 462 | 28257 |
| R35 | Gauss 0.75 | 11.35 | 10.54 | 9.15 % | 378 | 27223 |
| R35 | Gauss 1.0 | 11.18 | 10.60 | 0.39 % | 340 | 24707 |
| R35 | Gauss 1.5 | 10.81 | 10.49 | 0.00 % | 256 | 18028 |
| R35 | Gauss 2.0 | 10.56 | 10.28 | 0.00 % | 182 | 12375 |
| R24 | default.conv 1.5 | 12.29 | 11.81 | 0.10 % | 436 | 48494 |
| R24 | Gauss 0.75 | 12.58 | 11.30 | 31.35 % | 651 | 59687 |
| R24 | Gauss 1.0 | 12.41 | 11.54 | 3.53 % | 598 | 53456 |
| R24 | Gauss 1.5 | 12.12 | 11.61 | 0.50 % | 528 | 41932 |
| R24 | Gauss 2.0 | 11.85 | 11.52 | 0.51 % | 470 | 34277 |
| G23 | default.conv 1.5 | 13.59 | 13.29 | 0.25 % | 422 | 588 |
| G23 | Gauss 0.75 | 14.15 | 13.73 | 29.09 % | 1775 | 653 |
| G23 | Gauss 1.0 | 13.85 | 13.46 | 0.75 % | 1720 | 649 |
| G23 | Gauss 1.5 | 13.38 | 13.09 | 0.29 % | 1629 | 530 |
| G23 | Gauss 2.0 | 13.05 | 12.79 | 0.39 % | 1557 | 441 |
| G36 | default.conv 1.5 | 13.41 | 13.12 | 0.22 % | 653 | 5294 |
| G36 | Gauss 0.75 | 13.67 | 13.21 | 4.83 % | 1460 | 5557 |
| G36 | Gauss 1.0 | 13.37 | 13.02 | 1.23 % | 1455 | 5026 |
| G36 | Gauss 1.5 | 12.97 | 12.69 | 0.00 % | 1451 | 4188 |
| G36 | Gauss 2.0 | 12.64 | 12.42 | 0.00 % | 1440 | 3625 |

- At equal nominal threshold (1.5 and 2σ) the Gaussian is 0.15-0.49 mag shallower.
- Gaussian at 1.0σ changes the 50 % limit by -0.10 to +0.26 mag, with 3-35 times the noise-spurious rate (0.39-3.5 %) and a brighter 90 % limit on three frames out of four.
- Gaussian 1.0σ yields about 10 % more confirmed sources on R24 and G23, and 5-13 % fewer on G36 and R35.
- Gaussian at 0.75σ is unusable (4.8-31 % noise spurious).
- The Gaussian also smears the column defects: 2-4 times as many artefacts on the G frames (1440-1780 against 422-653).
- Keep `default.conv`.

## Cost

Full 9216 x 9232 frame R35 (TOO-20251105-030559), one process, one thread, each threshold in a fresh process. Times exclude FITS writing and the Gaia zero point; the PSF time includes building the PSFEx model.

| σ | sources | detection + aperture s | PSF s | total s (with read) | peak RSS GB | 3" APCOR (n) |
|---|---|---|---|---|---|---|
| 1.5 | 294202 | 507 | 100 | 610 | 7.4 | -0.352 (4829) |
| 2 | 239571 | 411 | 78 | 490 | 6.7 | -0.351 (6089) |
| 3 | 138448 | 253 | 47 | 302 | 5.5 | -0.352 (8735) |
| 5 | 71859 | 142 | 27 | 171 | 4.6 | -0.350 (11430) |

The 970 s quoted below for the whole stage was not re-measured here.

## Earlier measurement: the detection fix, before and after

Frame TOO-20251105-030559 (night 20251104, T80S R). These numbers are from the earlier work, not from this test.

| quantity | before | after |
|---|---|---|
| detections | 74,595 | 294,202 |
| FWHMPIX (px) | 6.74 | 3.51 (PSFEx 3.99; same estimator on the PSF model image 3.53) |
| flag 64 (poor PSF fit) | 14.3 % | 4.8 % |
| sources with a neighbour < 4" | 0.16 % | 34.5 % |

- Old cause: the 120 brightest peaks used for the FWHM were all saturated or non-linear, giving a 6.74 px Gaussian kernel that merged close pairs.
- The flag-64 drop is mostly dilution by faint sources; on the same bright stars it went from 14.8 % to 18.5 %.
- Companions closer than 2" are still mostly unresolved.
- 89 % of the new detections are re-detected in the next frame (chance 7 %).
- Cost 970 s per frame (detection + aperture 542 s, PSF 110 s), peak RSS 8.6 GB.
- ZP 28.051 (1025 stars, rms 0.033), ZPPSF 28.231; MAG_PSF_CAL - MAG_APER_CAL(6") = -0.016 ± 0.031 (S/N > 50).

The new run of this frame finds the same 294,202 sources.

## Limitations

- Filters: only G and R reduced T80S frames exist; no narrow or blue S-PLUS band and no red band was tested. Seeing covers PSF FWHM 1.6-2.3".
- Fakes are rendered with the frame's own PSF model and measured with a model of the same family, so PSF bias and scatter are optimistic. Point sources only.
- Fakes avoid detected sources by 1.5 FWHM: blends, close pairs and deblending are not tested, and completeness in crowded fields is optimistic.
- Central cutouts only; field-edge PSF and background are not sampled.
- The negated image does not reproduce positive-only artefacts (cosmic-ray residuals, trails, ghosts) or spurious peaks in stellar wings.
- The G23 exposure pair has the same pointing, so fixed defects count as re-detected there.
- `detect_minarea`, deblending settings and thresholds below 1.5σ were not varied. The low spurious rate leaves room to try 1.2σ.
- One frame per condition; cost measured once, on one frame.

## Reproducing

Run each command in its own systemd unit, with `TMPDIR` on a data disk. Inputs are only read.

```
python scripts/injection_test.py seeing FRAME...
python scripts/injection_test.py run --workdir W --workers 3 \
    --frame LABEL=FRAME,NEXT_FRAME [--frame ...]
python scripts/injection_test.py run --workdir W --workers 3 --thresholds 1.5 \
    --gauss-thresholds 0.75,1.0 --frame ...      # adds the extra Gaussian runs
python scripts/injection_test.py analyze --workdir W
python scripts/injection_test.py cost FRAME --thresh 1.5
```

Second exposures used: 20251104 TOO-20251105-030809, 20260109 TOO-20260110-062026, 20250629 TOO-20250630-002059, 20250418 TOO-20250419-004800. Unit test: `tests/test_injection_test.py`.
