# T80S defective columns: diagnosis and fix (2026-12-29)

Follow-up to "Column defects" in `REPORT_detection_threshold_20261228.md`. Branch `t80s-badcolumns` (from ac9f9b1).

## Nature of the defects

- 24 column segments, all starting at the amplifier midline (row 4616 for the top half, row 4615 downwards for the bottom half) and ending sharply at a fixed row: the pattern of a charge trap, with every pixel that has to cross it on the way to the serial register affected.
- Stable: the main segments are in the cold-pixel masks of both the mode0 G flats (2025-06) and the mode5 R flats (2025-11/12), with the same end rows, and are bad in the science frames of 20 of 20 nights, 2025-04-07 to 2026-10-27.
- Neither plain hot nor plain dead: a few % low in the twilight flat, offset and very noisy in science frames (90th percentile |residual| up to 5e4 e-).

## Columns

x and rows are 0-based and inclusive, in the trimmed 9232 x 9216 frame (the list in `t80s.toml`).

| x | rows | x | rows | x | rows |
|---|---|---|---|---|---|
| 668 | 4616-6792 | 2043 | 4616-5018 | 4435 | 4616-6575 |
| 669 | 4616-6783 | 2534 | 4616-7234 | 4994 | 4616-7294 |
| 815 | 4616-5235 | 3278 | 4616-8243 | 5594 | 4616-5874 |
| 1067 | 4616-6720 | 3279 | 4616-8244 | 6417 | 1903-4615 |
| 1667 | 4616-5215 | 3963 | 4616-6012 | 6738 | 4616-7269 |
| 1684 | 4616-6481 | 4050 | 4616-4746 | 6877 | 4616-7120 |
| 1685 | 4616-6482 | 4134 | 1553-4615 | 7477 | 4374-4615 |
| 1892 | 4616-4954 | 4135 | 1553-4615 | 9167 | 4616-8016 |

- 669, 1667, 2043, 2534, 3278, 3963, 4135 and 7477 are weaker: they show only in part of the frames, mostly in mode0 data.
- 47,088 pixels, 0.055 % of the frame.
- Columns 0 and 9215 (sensor edges) also deviate and are not listed.

## Root cause

1. `detect_bad_columns` never sees a flat in `robo43 reduce`: `_compose_static_mask` passes `build_mask` only the dark-current map and the cold-pixel mask, and T80S has no darks.
2. It could not find them anyway: it compares whole-column medians with a 10 % threshold, and these segments change the column median of a master flat by 0.5-5 % (no column flagged on the G master of 20250629 or the R master of 20251104).
3. Where `mask.fits` exists, the cold mask already flags most of these pixels `DQ.DEAD`, and detection masks `DEAD`. But the masked values stayed in the image that is convolved with `default.conv`, which spread them into the neighbouring columns: detections next to the column.
4. 20251104, 20251105, 20251106, 20251107 and 20251112 (281 frames) were reduced without any `mask.fits`: there the columns carry no static bit at all.

## Fix

- Static list `[instrument.calib] bad_columns` / `bad_column_shape` in `t80s.toml`; `reduce_frame` sets `DQ.BAD_COLUMN` in every frame of that shape, with or without `mask.fits` (header card `NBADCOL`). A static list rather than a tuned detector: the segments are fixed sensor properties with known end rows, several are too weak for a threshold on one night's flats, and nights without a mask are covered.
- `measure_sources`: `BAD_COLUMN` pixels are interpolated along the row before detection and photometry and then removed from the segments, so nothing leaks sideways and a star on a column stays one source. `IMAFLAGS_ISO` / `NIMAFLAGS_ISO` also see a column one pixel outside a segment's bounding box. Stamps on a bad column are not used for the seeing estimate.
- Frames without `BAD_COLUMN` pixels are processed as before. Other instruments change only where their dark-current map flags bad columns, where the same leak applied.
- No `config.default.toml` / PIPECFG default changed.

## Validation

Raw frames copied to a test directory and reduced with copies of the night's calibrations (mask.fits composed from the cold-pixel file for 20251104), then `robo43 photometry`, with main (ac9f9b1) and with the fix. "Control" is the same count in windows shifted by 35 and 60 px, the number expected by chance.

| frame, run | detections | within 2 px of a segment | control | of those `BAD_COLUMN` in IMAFLAGS_ISO |
|---|---|---|---|---|
| G23, existing product (older code) | 6339 | 381 | 7 | 0 |
| G23, main | 9003 | 1846 | 15 | 0 |
| G23, fix | 7161 | 8 | 15 | 8 |
| R35, existing product (no mask, older code) | 74595 | 62 | 122 | 0 |
| R35, main | 295629 | 1491 | 496 | 0 |
| R35, fix | 294586 | 391 | 496 | 391 |

- The existing products were measured with an older detection setup, so compare "fix" with "main".
- G23: 20 % of the main-code catalogue was spurious. With the fix what is left near the segments is at the chance level.
- R35: about 1000 excess detections removed. The 391 left (below the control) are all flagged.
- Sources more than 6 px from a segment, main against fix: G23 7117 of 7117 recovered, 1 new; R35 293192 of 293212 recovered, 45 new. Median flux ratio 1.000000.
- Flux changes above 1 % away from the columns: 0.3 % (G23) and 0.6 % (R35) of the sources, most of them 6-15 px from a segment, where Kron apertures and local-background annuli now read interpolated values instead of column garbage. Beyond 40 px: 0.1 %.
- Masked pixels: `BAD_COLUMN` 0.0553 %, of which not already `DEAD` in mask.fits 0.0064 % (G23) and 0.0188 % (R35).

## Limits

- Existing products keep their old DQ planes and catalogues until the night is re-reduced. Running photometry alone on an old product does not add the bit.
- Segments were checked on 2025-2026 data only; the 2021 nights were not.
- Forced photometry, the astrometry star finder and the polarimetry detector are unchanged. Forced apertures over a column still sum its raw values (flagged in `IMAFLAGS_ISO`).
- The PSF stage was not rerun: it already excludes `BAD_COLUMN` pixels and flags stars within 1 FWHM.
- The validation frames had no astrometric solution step; the counts are in pixel coordinates.

## Tests

`tests/test_bad_columns.py` (8 cases). Full suite: 1147 collected, 1146 passed, 1 skipped, 0 failed.
