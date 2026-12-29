#!/usr/bin/env python
"""Fake-star injection/recovery test of robo43's source detection on reduced frames.

The measurement is the pipeline's own: :func:`measure_sources`, :func:`measure_psf` and
:func:`aperture_correction`, with ``detect_thresh``/``detect_kernel_scale`` overridden.
Fakes are rendered with the PSFEx model of the frame cutout, with Poisson noise, at random
positions away from detected sources.  No absolute zero point is used: magnitudes are
instrumental and limits are quoted as optimal-extraction S/N of the injected flux.

Subcommands (images are processed: run each inside its own systemd unit)::

    seeing  FRAME...                       seeing FWHM and noise of a central cutout
    run     --workdir D --frame L=PATH[,PAIR]...   cutouts, baselines, injections
    analyze --workdir D                    completeness, photometry, spurious tables
    cost    FRAME --thresh T               full-frame wall time and peak RSS

``PAIR`` is another exposure of the same field, used to estimate the fraction of real
detections from re-detection.  Input frames are only read.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import mad_std
from astropy.wcs import WCS, FITSFixedWarning
from scipy.spatial import cKDTree

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

from robo43.config import load_settings  # noqa: E402
from robo43.instruments.profile import resolve_profile  # noqa: E402
from robo43.photometry import catalog  # noqa: E402
from robo43.photometry.apcor import aperture_correction  # noqa: E402
from robo43.photometry.psf import F_FAIL, F_NONPOS  # noqa: E402
from robo43.photometry.psf_stage import measure_psf  # noqa: E402
from robo43.photometry.psfex import build_psf_model  # noqa: E402
from robo43.products.dq import DQ, DQ_DTYPE  # noqa: E402

#: Fakes are not placed within the largest measured aperture of one of these pixels.
BAD_BITS = int(DQ.SATURATED | DQ.NONLINEAR | DQ.NO_DATA | DQ.DEAD | DQ.HOT | DQ.BAD_COLUMN)
#: Aperture used for the photometry comparison, diameter in arcsec.
APERTURE_ARCSEC = 6.0
#: Magnitude range of the fakes, relative to the 5-sigma optimal-extraction limit.
FAINT_RANGE = (-2.25, 1.0)
BRIGHT_RANGE = (-5.0, -2.25)
FAINT_FRACTION = 0.8
BIN_MAG = 0.25
SNR_BINS = ((3.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 50.0), (50.0, np.inf))
_MARGIN = 30


# --------------------------------------------------------------------------- injection logic
def draw_magnitudes(n: int, m5: float, rng: np.random.Generator) -> np.ndarray:
    """``n`` magnitudes: most around the detection limit, the rest bright."""
    faint = rng.random(n) < FAINT_FRACTION
    return np.where(
        faint,
        m5 + rng.uniform(*FAINT_RANGE, n),
        m5 + rng.uniform(*BRIGHT_RANGE, n),
    )


def place_positions(
    shape: tuple[int, int],
    n: int,
    sources_xy: np.ndarray,
    bad: np.ndarray,
    *,
    rng: np.random.Generator,
    min_sep_source: float,
    min_sep_fake: float,
    margin: int,
    bad_radius: float,
) -> np.ndarray:
    """Up to ``n`` random sub-pixel 0-based ``(x, y)`` away from sources, fakes and bad pixels."""
    ny, nx = shape
    tree = cKDTree(sources_xy) if len(sources_xy) else None
    r = int(np.ceil(bad_radius))
    accepted: list[tuple[float, float]] = []
    cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    cell = max(min_sep_fake, 1.0)
    for _ in range(50):
        if len(accepted) >= n:
            break
        xs = rng.uniform(margin, nx - 1 - margin, 4 * n)
        ys = rng.uniform(margin, ny - 1 - margin, 4 * n)
        xy = np.column_stack([xs, ys])
        free = np.ones(len(xy), dtype=bool)
        if tree is not None:
            free = tree.query(xy, k=1)[0] >= min_sep_source
        for x, y in xy[free]:
            if len(accepted) >= n:
                break
            xi, yi = round(float(x)), round(float(y))
            if bad[max(yi - r, 0) : yi + r + 1, max(xi - r, 0) : xi + r + 1].any():
                continue
            i, j = int(x // cell), int(y // cell)
            near = (
                p for di in (-1, 0, 1) for dj in (-1, 0, 1) for p in cells.get((i + di, j + dj), ())
            )
            if any((x - px) ** 2 + (y - py) ** 2 < min_sep_fake**2 for px, py in near):
                continue
            accepted.append((float(x), float(y)))
            cells.setdefault((i, j), []).append((float(x), float(y)))
    return np.array(accepted, dtype=float).reshape(-1, 2)


def inject(sci, err, model, xy, flux, rng):
    """Copies of ``sci``/``err`` (electrons) with Poisson-noised PSF stars added."""
    sci = np.array(sci, dtype=np.float32)
    var = np.array(err, dtype=np.float64) ** 2
    ny, nx = sci.shape
    for (x, y), total in zip(xy, flux, strict=True):
        stamp = np.clip(model.stamp(x, y), 0.0, None)
        expected = total * stamp / stamp.sum()
        h = stamp.shape[0] // 2
        xi, yi = round(float(x)), round(float(y))
        x0, x1 = max(xi - h, 0), min(xi + h + 1, nx)
        y0, y1 = max(yi - h, 0), min(yi + h + 1, ny)
        part = expected[y0 - (yi - h) : y1 - (yi - h), x0 - (xi - h) : x1 - (xi - h)]
        sci[y0:y1, x0:x1] += rng.poisson(part).astype(np.float32)
        var[y0:y1, x0:x1] += part
    return sci, np.sqrt(var).astype(np.float32)


def match_positions(true_xy: np.ndarray, det_xy: np.ndarray, radius: float) -> np.ndarray:
    """One-to-one nearest matching: detection index per true position, -1 if unmatched."""
    out = np.full(len(true_xy), -1, dtype=np.int64)
    if not len(true_xy) or not len(det_xy):
        return out
    finite = np.flatnonzero(np.isfinite(det_xy).all(axis=1))
    if not finite.size:
        return out
    pairs = cKDTree(true_xy).sparse_distance_matrix(
        cKDTree(det_xy[finite]), radius, output_type="ndarray"
    )
    used: set[int] = set()
    for i, j, _ in np.sort(pairs, order="v"):
        if out[i] < 0 and j not in used:
            out[i] = finite[j]
            used.add(int(j))
    return out


def corrected_fraction(fraction: float, chance: float) -> float:
    """``fraction`` with chance matches removed."""
    if not chance < 1.0:
        return float("nan")
    return float(np.clip((fraction - chance) / (1.0 - chance), 0.0, 1.0))


def decreasing_fit(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-increasing) fit by pooling adjacent violators."""
    blocks: list[list[float]] = []  # value, weight, length
    for value, weight in zip(values, weights, strict=True):
        blocks.append([float(value), float(weight), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([np.full(int(n), v) for v, _, n in blocks])


def completeness_level(mags: np.ndarray, completeness: np.ndarray, level: float) -> float:
    """Magnitude where a non-increasing ``completeness`` (bright to faint) crosses ``level``.

    NaN when the brightest bin is already below ``level`` or it is never crossed.
    """
    below = np.flatnonzero(completeness < level)
    if not below.size or below[0] == 0:
        return float("nan")
    i = int(below[0])
    c0, c1 = completeness[i - 1], completeness[i]
    return float(mags[i - 1] + (c0 - level) / (c0 - c1) * (mags[i] - mags[i - 1]))


def artefact_columns(x: np.ndarray, *, min_count: int = 15) -> np.ndarray:
    """Pixel columns holding ``min_count`` or more detections within 1 px: column defects."""
    x = x[np.isfinite(x)]
    if not x.size:
        return np.zeros(0, dtype=np.int64)
    counts = np.bincount(np.clip(np.rint(x), 0, None).astype(np.int64))
    near = np.convolve(counts, np.ones(3, dtype=np.int64), mode="same")
    return np.flatnonzero(near >= min_count)


def off_columns(x: np.ndarray, columns: np.ndarray, *, margin: int = 4) -> np.ndarray:
    """True for positions further than ``margin`` px from every column of ``columns``."""
    if not columns.size:
        return np.ones(x.shape, dtype=bool)
    return np.abs(x[:, None] - columns[None, :]).min(axis=1) > margin


# --------------------------------------------------------------------------- frames and jobs
def _settings(thresh: float, kernel: float):
    base = load_settings()
    ps = dataclasses.replace(base.photometry, detect_thresh=thresh, detect_kernel_scale=kernel)
    return base.replace(photometry=ps)


def read_cutout(path: str, size: int | None, center_sky=None) -> dict:
    """SCI/ERR/DQ of a ``size`` square cutout (whole frame when ``size`` is None)."""
    with fits.open(path) as hdul:
        header = hdul["SCI"].header.copy()
        ny, nx = hdul["SCI"].shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header)
        if size is None:
            x0, y0, w, h = 0, 0, nx, ny
        else:
            if center_sky is None:
                cx, cy = nx / 2.0, ny / 2.0
            else:
                cx, cy = (float(v) for v in wcs.all_world2pix(*center_sky, 0))
            w = h = size
            x0 = int(np.clip(round(cx - size / 2), 0, nx - size))
            y0 = int(np.clip(round(cy - size / 2), 0, ny - size))
        window = (slice(y0, y0 + h), slice(x0, x0 + w))
        planes = {}
        for name, key, dtype in (
            ("SCI", "sci", np.float32),
            ("ERR", "err", np.float32),
            ("DQ", "dq", DQ_DTYPE),
        ):
            hdu = hdul[name]
            data = hdu.data[window] if size is None else hdu.section[window]
            planes[key] = np.array(data, dtype=dtype)
    return {**planes, "header": header, "x0": x0, "y0": y0, "wcs": wcs, "path": path}


def measure(frame: dict, sci, err, *, thresh: float, kernel: float, psf: bool) -> dict:
    """The pipeline's detection, aperture and (optionally) PSF measurement of one image."""
    settings = _settings(thresh, kernel)
    profile = resolve_profile(name="t80s")
    ps = settings.photometry
    t0 = time.perf_counter()
    result = catalog.measure_sources(
        sci, err, frame["dq"], header=frame["header"], settings=settings, profile=profile
    )
    t1 = time.perf_counter()
    table = result.table
    scale = catalog.pixel_scale_arcsec(frame["header"], None, profile)
    k = list(ps.aperture_diameters_arcsec).index(APERTURE_ARCSEC)
    meta = {
        "n": len(table),
        "fwhm_px": result.fwhm_px,
        "sky_rms": result.sky_rms,
        "scale": scale,
        "t_detect": t1 - t0,
    }
    stage = None
    if psf:
        stage = measure_psf(
            sci, err, frame["dq"], table, scale=scale, ps=ps, name=Path(frame["path"]).name
        )
        meta["t_psf"] = time.perf_counter() - t1
        meta["psf_failed"] = stage.failed
        table = stage.table
        apcor = aperture_correction(
            table,
            diameters=ps.aperture_diameters_arcsec,
            reference=ps.gaia_zp_aperture_arcsec,
            scale=scale,
            min_stars=ps.apcor_min_stars,
            sigma=ps.zp_sigma_clip,
            psf_energy=stage.encircled_energy,
        )
        meta.update(apcor_method=apcor.method, apcor_n=apcor.n, apcor=list(apcor.values))
    n = len(table)
    columns = {
        "x": np.asarray(table["X_IMAGE"], dtype=float) - 1.0,
        "y": np.asarray(table["Y_IMAGE"], dtype=float) - 1.0,
        "flux_aper": np.asarray(table["FLUX_APER"], dtype=float)[:, k],
        "fluxerr_aper": np.asarray(table["FLUXERR_APER"], dtype=float)[:, k],
        "snr_auto": np.asarray(table["SNR"], dtype=float),
        "flags": np.asarray(table["FLAGS"], dtype=np.int64),
    }
    for name, column in (
        ("flux_psf", "FLUX_PSF"),
        ("fluxerr_psf", "FLUXERR_PSF"),
        ("flags_psf", "FLAGS_PSF"),
    ):
        columns[name] = np.asarray(table[column]) if stage is not None else np.full(n, np.nan)
    return {"columns": columns, "meta": meta}


def _save(path: Path, out: dict) -> None:
    np.savez_compressed(path, meta=json.dumps(out["meta"]), **out["columns"])


def _load(path: Path) -> tuple[dict, dict]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files if k != "meta"}, json.loads(str(data["meta"]))


def _load_frame(workdir: Path, label: str, which: str = "cut") -> dict:
    with (workdir / f"{label}_{which}.pkl").open("rb") as handle:
        return pickle.load(handle)


def _tag(label: str, kind: str, thresh: float, kernel: float, real: int | None = None) -> str:
    tail = "" if real is None else f"_r{real}"
    return f"{label}_{kind}_t{thresh:g}_k{kernel:g}{tail}"


def _job(job: dict) -> str:
    workdir = Path(job["workdir"])
    label, kind = job["label"], job["kind"]
    thresh, kernel = job["thresh"], job["kernel"]
    out_path = workdir / f"{_tag(label, kind, thresh, kernel, job.get('real'))}.npz"
    if out_path.exists():
        return f"skip {out_path.name}"
    start = time.perf_counter()
    frame = _load_frame(workdir, label, "pair" if kind == "pair" else "cut")
    sci, err, psf = frame["sci"], frame["err"], kind in ("base", "inj")
    if kind == "neg":
        bad = (frame["dq"].astype(np.int64) & catalog._BAD_PIXEL_FLAGS) != 0
        ps = _settings(thresh, kernel).photometry
        background = catalog.estimate_sky_background(sci, bad, ps).background
        sci = (2.0 * background - sci).astype(np.float32)
        # No stars in a negated image: keep the positive image's seeing.
        catalog.estimate_seeing_fwhm = lambda *_, **__: frame["fwhm_px"]
    elif kind == "inj":
        with np.load(workdir / f"{label}_fakes_r{job['real']}.npz") as fakes:
            rng = np.random.default_rng(int(fakes["seed"]))
            with (workdir / f"{label}_model.pkl").open("rb") as handle:
                model = pickle.load(handle)
            sci, err = inject(sci, err, model, fakes["xy"], fakes["flux"], rng)
    real_fwhm = catalog.estimate_seeing_fwhm
    _save(out_path, measure(frame, sci, err, thresh=thresh, kernel=kernel, psf=psf))
    catalog.estimate_seeing_fwhm = real_fwhm
    return f"done {out_path.name} {time.perf_counter() - start:.0f}s"


def _run_jobs(jobs: list[dict], workers: int) -> None:
    # A fresh process per job keeps the negated-image patch and memory local.
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        for line in pool.map(_job, jobs):
            print(time.strftime("%H:%M:%S"), line, flush=True)


def _prepare(workdir: Path, label: str, path: str, pair: str | None, size: int) -> None:
    out = workdir / f"{label}_cut.pkl"
    if out.exists():
        return
    zp = load_settings().photometry.instrumental_zp
    frame = read_cutout(path, size)
    profile = resolve_profile(name="t80s")
    scale = catalog.pixel_scale_arcsec(frame["header"], None, profile)
    med, sd = catalog.estimate_background(frame["sci"])
    frame["fwhm_px"] = catalog.estimate_seeing_fwhm(
        frame["sci"], frame["dq"], med, sd, fallback_px=4.0 / scale
    )
    model = build_psf_model(frame["sci"], frame["dq"], pixel_scale_arcsec=scale)
    with (workdir / f"{label}_model.pkl").open("wb") as handle:
        pickle.dump(model, handle)
    centre = model.image((size - 1) / 2.0, (size - 1) / 2.0)
    n_eff = 1.0 / float((centre**2).sum())
    noise = float(np.median(frame["err"][(frame["dq"] & BAD_BITS) == 0]))
    flux5 = 5.0 * noise * np.sqrt(n_eff)
    frame["info"] = {
        "path": path,
        "pair": pair,
        "filter": frame["header"].get("FILTER"),
        "object": frame["header"].get("OBJECT"),
        "exptime": float(frame["header"].get("EXPTIME", 0.0)),
        "scale": scale,
        "fwhm_px": frame["fwhm_px"],
        "psf_fwhm_px": model.fwhm_px,
        "noise_e": noise,
        "n_eff_px": n_eff,
        "flux5": flux5,
        "m5": float(zp - 2.5 * np.log10(flux5)),
        "ee_aper": float(model.encircled_energy(APERTURE_ARCSEC / 2.0 / scale)),
        "size": size,
    }
    with out.open("wb") as handle:
        pickle.dump(frame, handle)
    if pair:
        ra, dec = frame["wcs"].all_pix2world(frame["x0"] + size / 2, frame["y0"] + size / 2, 0)
        other = read_cutout(pair, size, center_sky=(float(ra), float(dec)))
        other["fwhm_px"] = frame["fwhm_px"]
        with (workdir / f"{label}_pair.pkl").open("wb") as handle:
            pickle.dump(other, handle)
    print(label, json.dumps(frame["info"]), flush=True)


def _make_fakes(workdir: Path, label: str, index: int, args) -> None:
    frame = _load_frame(workdir, label)
    info = frame["info"]
    zp = load_settings().photometry.instrumental_zp
    columns, meta = _load(workdir / f"{_tag(label, 'base', min(args.thresholds), 0.0)}.npz")
    real_sources = columns["snr_auto"] >= 3.0
    sources = np.column_stack([columns["x"], columns["y"]])[real_sources]
    sources = sources[np.isfinite(sources).all(axis=1)]
    bad = (frame["dq"].astype(np.int64) & BAD_BITS) != 0
    for real in range(args.realisations):
        path = workdir / f"{label}_fakes_r{real}.npz"
        if path.exists():
            continue
        seed = 1000 * (index + 1) + real
        rng = np.random.default_rng(seed)
        xy = place_positions(
            frame["sci"].shape,
            args.nfake,
            sources,
            bad,
            rng=rng,
            min_sep_source=1.5 * info["psf_fwhm_px"],
            min_sep_fake=6.0 * info["psf_fwhm_px"],
            margin=_MARGIN,
            bad_radius=APERTURE_ARCSEC / 2.0 / info["scale"],
        )
        mags = draw_magnitudes(len(xy), info["m5"], rng)
        np.savez(path, xy=xy, mag=mags, flux=10.0 ** (-0.4 * (mags - zp)), seed=seed + 500000)
        print(label, f"realisation {real}: {len(xy)} fakes, {meta['n']} detections", flush=True)


def cmd_run(args) -> None:
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for spec in args.frame:
        label, paths = spec.split("=", 1)
        path, _, pair = paths.partition(",")
        frames[label] = (path, pair or None)
    for label, (path, pair) in frames.items():
        _prepare(workdir, label, path, pair, args.size)
    configs = [(t, 0.0) for t in args.thresholds]
    configs += [(t, args.gauss) for t in args.gauss_thresholds]

    def job(label, kind, thresh, kernel, **extra):
        return dict(
            workdir=str(workdir), label=label, kind=kind, thresh=thresh, kernel=kernel, **extra
        )

    jobs = [job(label, "base", t, k) for label in frames for t, k in configs]
    jobs += [job(label, "neg", t, k) for label in frames for t, k in configs]
    jobs += [job(label, "pair", t, k) for label, (_, p) in frames.items() if p for t, k in configs]
    _run_jobs(jobs, args.workers)
    for index, label in enumerate(frames):
        _make_fakes(workdir, label, index, args)
    jobs = [
        job(label, "inj", t, k, real=r)
        for r in range(args.realisations)
        for label in frames
        for t, k in configs
    ]
    _run_jobs(jobs, args.workers)


# --------------------------------------------------------------------------- analysis
def _psf_ok(columns: dict) -> np.ndarray:
    flags = np.nan_to_num(columns["flags_psf"], nan=F_FAIL).astype(np.int64)
    with np.errstate(invalid="ignore"):
        return ((flags & (F_FAIL | F_NONPOS)) == 0) & (columns["flux_psf"] > 0)


def _stats(values: np.ndarray) -> dict:
    if values.size < 8:
        return {"n": int(values.size), "bias": None, "scatter": None}
    return {
        "n": int(values.size),
        "bias": float(np.median(values)),
        "scatter": float(mad_std(values)),
    }


def _injected(workdir: Path, label: str, thresh: float, kernel: float, info: dict) -> dict:
    """Per-fake results of one configuration, pooled over realisations."""
    zp = load_settings().photometry.instrumental_zp
    radius = max(1.0, 0.3 * info["psf_fwhm_px"])
    base, _ = _load(workdir / f"{_tag(label, 'base', thresh, kernel)}.npz")
    base_xy = np.column_stack([base["x"], base["y"]])
    pooled: dict[str, list] = {}
    real = 0
    while (path := workdir / f"{_tag(label, 'inj', thresh, kernel, real)}.npz").exists():
        columns, _ = _load(path)
        with np.load(workdir / f"{label}_fakes_r{real}.npz") as fakes:
            xy, mag, flux = fakes["xy"], fakes["mag"], fakes["flux"]
        match = match_positions(xy, np.column_stack([columns["x"], columns["y"]]), radius)
        chance = match_positions(xy, base_xy, radius) >= 0
        found = match >= 0
        row = {"mag": mag, "snr_true": 5.0 * flux / info["flux5"], "det": found, "chance": chance}
        ap = np.full(len(xy), np.nan)
        ap_snr = np.zeros(len(xy))
        psf = np.full(len(xy), np.nan)
        psf_snr = np.zeros(len(xy))
        i = match[found]
        flux_ap, err_ap = columns["flux_aper"][i], columns["fluxerr_aper"][i]
        with np.errstate(invalid="ignore", divide="ignore"):
            ap[found] = np.where(flux_ap > 0, zp - 2.5 * np.log10(flux_ap) - mag[found], np.nan)
            ap_snr[found] = np.nan_to_num(flux_ap / err_ap)
            good = _psf_ok(columns)[i]
            flux_psf, err_psf = columns["flux_psf"][i], columns["fluxerr_psf"][i]
            psf[found] = np.where(good, zp - 2.5 * np.log10(flux_psf) - mag[found], np.nan)
            psf_snr[found] = np.where(good, np.nan_to_num(flux_psf / err_psf), 0.0)
        row.update(ap=ap, ap_snr=ap_snr, psf=psf, psf_snr=psf_snr)
        for name, values in row.items():
            pooled.setdefault(name, []).append(values)
        real += 1
    return {name: np.concatenate(values) for name, values in pooled.items()}


def _completeness(fakes: dict, ok: np.ndarray, info: dict) -> dict:
    m5 = info["m5"]
    edges = m5 + np.arange(BRIGHT_RANGE[0], FAINT_RANGE[1] + BIN_MAG / 2, BIN_MAG)
    centres, values, counts = [], [], []
    for low, high in pairwise(edges):
        inside = (fakes["mag"] >= low) & (fakes["mag"] < high)
        if inside.sum() < 10:
            continue
        centres.append((low + high) / 2.0)
        counts.append(int(inside.sum()))
        chance = float(fakes["chance"][inside].mean())
        values.append(corrected_fraction(float(ok[inside].mean()), chance))
    centres = np.array(centres)
    fit = decreasing_fit(np.array(values), np.array(counts))
    out = {"bins_mag_minus_m5": list(centres - m5), "raw": values, "counts": counts}
    for level in (0.5, 0.9):
        mag = completeness_level(centres, fit, level)
        key = f"c{int(level * 100)}"
        out[f"{key}_mag"] = mag
        out[f"{key}_snr"] = float(5.0 * 10.0 ** (-0.4 * (mag - m5)))
    bright = fakes["snr_true"] > 20
    out["bright"] = float(ok[bright].mean())
    return out


def _photometry(fakes: dict, key: str, keep: np.ndarray) -> dict:
    values, snr = fakes[key], fakes["snr_true"]
    keep = keep & np.isfinite(values)
    reference = keep & (snr > 50) & (np.abs(np.nan_to_num(values, nan=99.0)) < 0.75)
    offset = float(np.median(values[reference]))
    out = {"offset_bright": offset, "bins": {}}
    for low, high in SNR_BINS:
        inside = keep & (snr >= low) & (snr < high)
        out["bins"][f"{low:g}-{high:g}"] = _stats(values[inside] - offset)
    return out


def _detections(workdir: Path, label: str, thresh: float, kernel: float, frame: dict) -> dict:
    """Spurious rate from the negated image and re-detection in the pair exposure."""
    base, meta = _load(workdir / f"{_tag(label, 'base', thresh, kernel)}.npz")
    neg, neg_meta = _load(workdir / f"{_tag(label, 'neg', thresh, kernel)}.npz")
    with np.errstate(invalid="ignore", divide="ignore"):
        psf_snr = np.where(
            _psf_ok(base), np.nan_to_num(base["flux_psf"] / base["fluxerr_psf"]), 0.0
        )
    out = {
        "n": meta["n"],
        "n_neg": neg_meta["n"],
        "n_psf_snr5": int((psf_snr >= 5).sum()),
        "n_auto_snr5": int((base["snr_auto"] >= 5).sum()),
        "t_detect": meta["t_detect"],
        "t_psf": meta.get("t_psf"),
        "apcor_method": meta.get("apcor_method"),
        "apcor_n": meta.get("apcor_n"),
        "apcor": meta.get("apcor"),
        "snr_bins": {},
    }
    # Column defects: found in the negated image at its highest threshold, where no
    # noise detection survives, and removed from both signs for the noise-only rate.
    highest = max(
        float(p.stem.split("_t")[-1].split("_k")[0]) for p in workdir.glob(f"{label}_neg_*_k0.npz")
    )
    defects, _ = _load(workdir / f"{_tag(label, 'neg', highest, 0.0)}.npz")
    columns = artefact_columns(defects["x"])
    out["artefact_columns"] = [int(c) + frame["x0"] for c in columns]
    out["n_clean"] = int(off_columns(base["x"], columns).sum())
    out["n_neg_clean"] = int(off_columns(neg["x"], columns).sum())
    snr_bins = ((-np.inf, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, np.inf))
    for low, high in snr_bins:
        key = f"{low:g}-{high:g}"
        out["snr_bins"][key] = {
            "n": int(((base["snr_auto"] >= low) & (base["snr_auto"] < high)).sum()),
            "n_neg": int(((neg["snr_auto"] >= low) & (neg["snr_auto"] < high)).sum()),
        }
    pair_path = workdir / f"{_tag(label, 'pair', thresh, kernel)}.npz"
    if not pair_path.exists():
        return out
    other, _ = _load(pair_path)
    pair = _load_frame(workdir, label, "pair")
    finite = np.isfinite(base["x"]) & np.isfinite(base["y"])
    ra, dec = frame["wcs"].all_pix2world(
        base["x"][finite] + frame["x0"], base["y"][finite] + frame["y0"], 0
    )
    x, y = pair["wcs"].all_world2pix(ra, dec, 0, quiet=True)
    xy = np.column_stack([x - pair["x0"], y - pair["y0"]])
    size = frame["info"]["size"]
    inside = ((xy > _MARGIN) & (xy < size - _MARGIN)).all(axis=1)
    other_xy = np.column_stack([other["x"], other["y"]])
    radius = max(1.5, 0.5 * frame["info"]["psf_fwhm_px"])
    found = match_positions(xy[inside], other_xy, radius) >= 0
    chance = match_positions(xy[inside] + 25.0, other_xy, radius) >= 0
    auto = base["snr_auto"][finite][inside]
    for low, high in snr_bins:
        sel = (auto >= low) & (auto < high)
        if sel.any():
            out["snr_bins"][f"{low:g}-{high:g}"].update(
                redetected=float(found[sel].mean()),
                chance=float(chance[sel].mean()),
                real_fraction=corrected_fraction(
                    float(found[sel].mean()), float(chance[sel].mean())
                ),
            )
    good = psf_snr[finite][inside] >= 5
    out["psf_snr5_real_fraction"] = corrected_fraction(
        float(found[good].mean()), float(chance[good].mean())
    )
    return out


def cmd_analyze(args) -> None:
    workdir = Path(args.workdir)
    summary: dict = {}
    for cut in sorted(workdir.glob("*_cut.pkl")):
        label = cut.name.removesuffix("_cut.pkl")
        frame = _load_frame(workdir, label)
        info = frame["info"]
        configs = sorted(
            (float(p.stem.split("_t")[-1].split("_k")[0]), float(p.stem.split("_k")[-1]))
            for p in workdir.glob(f"{label}_base_*.npz")
        )
        per_config = {(t, k): _injected(workdir, label, t, k, info) for t, k in configs}
        # Fakes recovered by every default-kernel threshold below 5 sigma.
        common = None
        for (t, k), fakes in per_config.items():
            if k == 0 and t <= 3:
                common = fakes["det"] if common is None else common & fakes["det"]
        entry = {"info": info, "configs": {}}
        for (t, k), fakes in per_config.items():
            det = fakes["det"]
            comp = {
                "det": _completeness(fakes, det, info),
                "aper_snr5": _completeness(fakes, det & (fakes["ap_snr"] >= 5), info),
                "psf_snr5": _completeness(fakes, det & (fakes["psf_snr"] >= 5), info),
                "psf_measured": _completeness(fakes, det & np.isfinite(fakes["psf"]), info),
            }
            entry["configs"][f"t{t:g}_k{k:g}"] = {
                "thresh": t,
                "kernel": k,
                "n_fakes": int(det.size),
                "completeness": comp,
                "aper": _photometry(fakes, "ap", det),
                "psf": _photometry(fakes, "psf", det),
                "aper_common": _photometry(fakes, "ap", det & common),
                "psf_common": _photometry(fakes, "psf", det & common),
                "detections": _detections(workdir, label, t, k, frame),
            }
        summary[label] = entry
    Path(args.out or workdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print_tables(summary)


def _f(value, fmt: str = ".3f") -> str:
    return "--" if value is None or not np.isfinite(value) else format(value, fmt)


def print_tables(summary: dict) -> None:
    for label, entry in summary.items():
        info = entry["info"]
        print(f"\n## {label}: {json.dumps(info)}\n")
        print(
            "| thresh | kernel | det c50 | det c90 | aper5 c50 | aper5 c90 | psf5 c50 | psf5 c90 "
            "| det bright |\n|" + "---|" * 9
        )
        for cfg in entry["configs"].values():
            comp = cfg["completeness"]
            cells = [
                f"{_f(comp[n][f'{c}_mag'], '.2f')} ({_f(comp[n][f'{c}_snr'], '.1f')})"
                for n in ("det", "aper_snr5", "psf_snr5")
                for c in ("c50", "c90")
            ]
            print(
                f"| {cfg['thresh']:g} | {cfg['kernel']:g} | "
                + " | ".join(cells)
                + f" | {_f(comp['det']['bright'])} |"
            )
        for key in ("aper", "psf", "aper_common", "psf_common"):
            bins = [f"{lo:g}-{hi:g}" for lo, hi in SNR_BINS]
            print(f"\n{key}: bias/scatter (mag) by true S/N\n")
            print("| thresh | kernel | offset | " + " | ".join(bins) + " |\n|" + "---|" * 8)
            for cfg in entry["configs"].values():
                cells = [
                    f"{_f(cfg[key]['bins'][b]['bias'])}/{_f(cfg[key]['bins'][b]['scatter'])}"
                    for b in bins
                ]
                print(
                    f"| {cfg['thresh']:g} | {cfg['kernel']:g} | {_f(cfg[key]['offset_bright'])} | "
                    + " | ".join(cells)
                    + " |"
                )
        print(
            "\n| thresh | kernel | n | n_neg | neg/pos | n psf S/N>=5 | real frac psf5 "
            "| real S/N<3 | 3-5 | 5-10 | >10 | neg 3-5 | neg >=5 | apcor | neg off columns "
            "| neg/pos off columns |\n|" + "---|" * 16
        )
        for cfg in entry["configs"].values():
            d = cfg["detections"]
            bins = d["snr_bins"]
            real = [_f(b.get("real_fraction"), ".2f") + f" ({b['n']})" for b in bins.values()]
            neg5 = bins["5-10"]["n_neg"] + bins["10-inf"]["n_neg"]
            apcor = d["apcor"] or []
            print(
                f"| {cfg['thresh']:g} | {cfg['kernel']:g} | {d['n']} | {d['n_neg']} | "
                f"{d['n_neg'] / max(d['n'], 1):.4f} | {d['n_psf_snr5']} | "
                f"{_f(d.get('psf_snr5_real_fraction'), '.2f')} | "
                + " | ".join(real)
                + f" | {bins['3-5']['n_neg']} | {neg5} | {d['apcor_method']} n={d['apcor_n']} "
                f'3"={_f(apcor[1] if len(apcor) > 1 else None)} | {d["n_neg_clean"]} | '
                f"{d['n_neg_clean'] / max(d['n_clean'], 1):.4f} |"
            )


# --------------------------------------------------------------------------- cost and seeing
def cmd_cost(args) -> None:
    start = time.perf_counter()
    frame = read_cutout(args.frame, None)
    t_read = time.perf_counter() - start
    out = measure(
        frame, frame["sci"], frame["err"], thresh=args.thresh, kernel=args.kernel, psf=True
    )
    meta = out["meta"]
    meta.update(
        thresh=args.thresh,
        kernel=args.kernel,
        t_read=t_read,
        t_total=time.perf_counter() - start,
        rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        child_rss_gb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2,
    )
    print("COST", json.dumps(meta), flush=True)


def cmd_seeing(args) -> None:
    for path in args.frames:
        frame = read_cutout(path, args.size)
        med, sd = catalog.estimate_background(frame["sci"])
        fwhm = catalog.estimate_seeing_fwhm(frame["sci"], frame["dq"], med, sd, fallback_px=np.nan)
        print(
            f"SEEING {path} filter={frame['header'].get('FILTER')} fwhm_px={fwhm:.2f} "
            f"sky={med:.0f} sd={sd:.1f}",
            flush=True,
        )


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("seeing")
    p.add_argument("frames", nargs="+")
    p.add_argument("--size", type=int, default=2000)
    p.set_defaults(func=cmd_seeing)
    p = sub.add_parser("run")
    p.add_argument("--workdir", required=True)
    p.add_argument("--frame", action="append", required=True, help="LABEL=PATH[,PAIRPATH]")
    p.add_argument("--size", type=int, default=3000)
    p.add_argument("--thresholds", type=_floats, default=[1.5, 2.0, 3.0, 5.0])
    p.add_argument("--gauss", type=float, default=1.0, help="Gaussian kernel, x seeing FWHM")
    p.add_argument("--gauss-thresholds", type=_floats, default=[1.5, 2.0])
    p.add_argument("--realisations", type=int, default=3)
    p.add_argument("--nfake", type=int, default=1500)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("analyze")
    p.add_argument("--workdir", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_analyze)
    p = sub.add_parser("cost")
    p.add_argument("frame")
    p.add_argument("--thresh", type=float, required=True)
    p.add_argument("--kernel", type=float, default=0.0)
    p.set_defaults(func=cmd_cost)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
