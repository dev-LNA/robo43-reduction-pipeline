# PNG quick-view stamps — 2026-12-30

User decisions: stamps for delivered processed science frames only (no masters, sequences or raw
frames); two bare sizes, thumbnail (longest side <= 256 px) and preview (<= 1024 px); north up
when the astrometry is solved; asinh stretch; made at delivery from the final `.fits.fz`, archived
next to it, listed per frame in the manifest (`frames[].stamps`), contract v1.9 (§1.1).

Code: `src/robo43/products/stamps.py`, hooked into `products/delivery.py`; `[delivery] stamps =
true` (not in PIPECFG). Stretch `asinh sky-1sigma..max(p99.8,sky+20sigma), soft 2sigma` on the
3σ-clipped sky; integer block mean, `NO_DATA` and `BAD_COLUMN` pixels left out; orientation by
90° turns/flips from the CD matrix only; byte-deterministic PNGs with tEXt PRODUUID, PIPENAME,
PIPEVER, PIPEGIT, PIPETAG, STRETCH, ORIENTATION. A failed stamp gives a warning, `stamps: null`,
and does not stop the delivery.

## Check on real frames

Copies (under `/ssdsto1/data/tmp`, removed afterwards) of two existing products, stamps made in a
transient systemd unit (MemoryMax 8G):

| frame | size | thumb | preview | orientation |
|---|---|---|---|---|
| T80S `TOO-20250610-234054_proc.fits.fz` | 9216 x 9232 | 250 x 250, 37 kB | 922 x 924, 646 kB | north-up |
| ROBO43 `2025-09-12-01-52-44_..._0000_proc.fits` | 4788 x 3194 | 252 x 169, 31 kB | 958 x 639, 549 kB | north-up |

- Synthetic 9232 x 9216 frame (RESEARCHER run): both stamps in 1.1 s, peak RSS 761 MB.
- Stretch: sky dark grey, faint stars visible, bright stars not burnt into large discs; the T80S
  amplifier-quadrant pedestal and the scattered-light patch are visible as they are in the data.
- Orientation checked independently with astropy WCS: in both frames increasing row is south and
  increasing column is west, so north up / east left needs one vertical flip; the stamps show the
  T80S defective columns (raw rows >= 4616) in the lower half, as expected.
- The T80S product predates the static bad-column mask (contract v1.6.2), so its defective columns
  show as bright streaks; products reduced with the mask flag them `BAD_COLUMN` and the stamps
  leave them out.
- Fixed during the check: an uncompressed `.fits` product gave `<stem>_proc.fits_thumb.png`; now
  `<stem>_proc_thumb.png` for both `.fits` and `.fits.fz` (deliveries only use `.fits.fz`).

Tests: full suite 1297 passed, 0 failures, 1 skipped; ruff baseline 229 unchanged; default PIPECFG
`01b48d103e163bfe` unchanged.

Not verified: a real delivery (archive write, manifest, superseded stamps), the lnapgdb loader's
handling of `kind: "stamp"` entries (they share the product's uuid).
