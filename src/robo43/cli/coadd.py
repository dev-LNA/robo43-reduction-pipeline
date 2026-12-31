"""``robo43 coadd`` -- stack reduced ``_proc.fits`` products per (object, filter).

Run after ``robo43 astrometry``.  Frames are grouped by normalised ``(OBJECT, FILTER)``;
unsolved frames and frames above the astrometric RMS limit are skipped (and logged); each group
is coadded onto the WCS of its best-RMS frame (or ``--reference``) with
:func:`robo43.products.coadd.coadd_frames`.  Outputs, in ``--outdir`` (default: the directory of
the first input):

* ``<OBJECT>_<FILTER>_coadd.fits`` per group: ``SCI``/``ERR``/``DQ``/``WEIGHT``/``EXPMAP``
  with ``NCOMBINE``/``TEXPTIME`` -- a valid input to ``robo43 photometry``, which appends the
  ``CATALOG`` extension (its pattern is ``*_proc.fits``, so pass the coadd file explicitly);
* ``coadd_status.csv``: one row per frame (used or skipped and why, scale, noise factor);
* ``coadd_params.json``: effective settings, options, the config hash, and the members of
  every product.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits

import robo43
from robo43.cli.common import configure_from_args
from robo43.cli.registry import Subcommand, register
from robo43.config import COADD_COMBINES, COADD_SCALINGS
from robo43.io.fits_io import iter_fits_files
from robo43.logging_setup import log_listener, worker_log_config
from robo43.memory import (
    STAGE_BYTES_PER_PIXEL,
    log_peak_rss_summary,
    read_peak_rss_mb,
    release_memory,
    safe_worker_count,
)
from robo43.products.coadd import (
    CLIP_FLOOR_FRAC,
    FrameInfo,
    GroupPlan,
    choose_reference,
    coadd_frames,
    output_name,
    plan_groups,
    profile_rms_max,
    read_frame_info,
    rms_limit,
)

if TYPE_CHECKING:
    from robo43.config import Settings

__all__ = ["SUBCOMMAND"]

logger = logging.getLogger(__name__)

STATUS_CSV_NAME = "coadd_status.csv"
PARAMS_JSON_NAME = "coadd_params.json"

STATUS_FIELDNAMES: tuple[str, ...] = (
    "path",
    "raw_name",
    "object",
    "filter",
    "exptime",
    "astrometry_rms",
    "used",
    "reference",
    "scale",
    "scale_source",
    "noise_scale",
    "output",
    "error",
)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("inputs", nargs="+", help="_proc.fits files or directories")
    parser.add_argument(
        "--outdir", default=None, help="output directory (default: the first input's directory)"
    )
    parser.add_argument(
        "--object",
        default=None,
        dest="object_name",
        help="coadd only this OBJECT (compared after name normalisation)",
    )
    parser.add_argument(
        "--filter",
        default=None,
        dest="filter_name",
        help="coadd only this FILTER (B, B-Bessel and B-Bessell are the same)",
    )
    parser.add_argument(
        "--reference",
        default=None,
        metavar="FILE",
        help="frame whose WCS defines the output grid (default: best astrometric RMS)",
    )
    parser.add_argument(
        "--cutout",
        nargs=4,
        type=float,
        default=None,
        metavar=("RA", "DEC", "WIDTH", "HEIGHT"),
        help="coadd only a cutout: centre RA/DEC in degrees, size in pixels",
    )
    parser.add_argument(
        "--scale-by",
        choices=COADD_SCALINGS,
        default=None,
        dest="scale_by",
        help="override coadd.scale_by",
    )
    parser.add_argument(
        "--sky-subtract",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="sky_subtract",
        help="subtract a source-masked Background2D from each frame "
        "(default: coadd.sky_subtract, off)",
    )
    parser.add_argument(
        "--reject-sigma",
        type=float,
        default=None,
        dest="reject_sigma",
        help="override coadd.reject_sigma",
    )
    parser.add_argument(
        "--combine", choices=COADD_COMBINES, default=None, help="override coadd.combine"
    )
    parser.add_argument(
        "--min-frames", type=int, default=None, dest="min_frames", help="override coadd.min_frames"
    )
    parser.add_argument(
        "--astrom-rms-max",
        type=float,
        default=None,
        dest="astrom_rms_max",
        help="astrometric RMS limit, arcsec (default: coadd.astrom_rms_max_arcsec, "
        "else astrometry.rms_max_arcsec or the instrument profile's)",
    )
    parser.add_argument(
        "--clip-floor",
        type=float,
        default=CLIP_FLOOR_FRAC,
        dest="clip_floor",
        help="relative systematic floor of the outlier test (default %(default)s)",
    )
    parser.add_argument(
        "--exptime-min",
        type=float,
        default=None,
        dest="exptime_min",
        metavar="SECONDS",
        help="skip frames with EXPTIME below this (e.g. sub-second frames of a bright target)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        dest="max_frames",
        help="use only the first N usable frames of each group",
    )
    parser.add_argument(
        "--scratch-dir",
        default=None,
        dest="scratch_dir",
        help="where the reprojected planes are staged (default: $TMPDIR)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=False,
        help="also write a quick-look PNG next to each product",
    )


def _settings_with_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    mapping = {
        "scale_by": args.scale_by,
        "sky_subtract": args.sky_subtract,
        "reject_sigma": args.reject_sigma,
        "combine": args.combine,
        "min_frames": args.min_frames,
        "astrom_rms_max_arcsec": args.astrom_rms_max,
    }
    overrides = {k: v for k, v in mapping.items() if v is not None}
    if not overrides:
        return settings
    return settings.replace(coadd=dataclasses.replace(settings.coadd, **overrides))


@dataclasses.dataclass(slots=True)
class _GroupJob:
    object_key: str
    filter_key: str
    paths: list[str]
    reference: str | None
    out_path: str
    settings: Settings
    cutout: tuple[float, ...] | None
    clip_floor: float
    scratch_dir: str | None
    overwrite: bool
    dry_run: bool
    plot: bool


def _quicklook(path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.wcs import WCS

    with fits.open(path) as hdul:
        data = np.array(hdul["SCI"].data, dtype=np.float32)
        header = hdul["SCI"].header
        wcs = WCS(header, hdul)
        label = f"N={header.get('NCOMBINE', '?')}  TEXPTIME={header.get('TEXPTIME', '?')} s"
    lo, hi = np.nanpercentile(data, (5, 95))
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection=wcs)
    ax.imshow(data, origin="lower", cmap="gray", vmin=lo, vmax=hi)
    ax.set_xlabel("RA")
    ax.set_ylabel("Dec")
    ax.set_title(f"{path.stem}\n{label}")
    ax.grid(color="white", ls="dotted")
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def _process_group(job: _GroupJob) -> dict[str, Any]:
    """Coadd one group; never raises (a failed group must not abort the others)."""
    out = Path(job.out_path)
    result: dict[str, Any] = {
        "object": job.object_key,
        "filter": job.filter_key,
        "output": str(out),
        "n_frames": len(job.paths),
        "written": False,
        "error": None,
        "members": [],
    }
    start = time.monotonic()
    try:
        if out.exists() and not job.overwrite and not job.dry_run:
            result["error"] = f"{out.name} exists (pass --clobber to replace it)"
            logger.error("%s", result["error"])
            return result
        infos = [read_frame_info(p, job.settings) for p in job.paths]
        reference = choose_reference(infos, job.reference if _in(job.reference, infos) else None)
        result["reference"] = str(reference.path)
        if job.reference is not None and not _in(job.reference, infos):
            logger.info(
                "%s/%s: --reference not in this group; using %s",
                job.object_key,
                job.filter_key,
                reference.path.name,
            )
        if job.dry_run:
            logger.info(
                "dry-run: %d frame(s) of %s/%s would be coadded into %s",
                len(infos),
                job.object_key,
                job.filter_key,
                out,
            )
            return result
        res = coadd_frames(
            infos,
            job.settings,
            reference=reference,
            cutout=job.cutout,
            clip_floor=job.clip_floor,
            scratch_dir=job.scratch_dir,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        res.write(out, overwrite=job.overwrite)
        if job.plot:
            _quicklook(out)
        result.update(
            written=True,
            n_combine=res.n_combine,
            texptime=res.total_exptime,
            exposure_ref=res.exposure_ref,
            rejected_fraction=res.rejected_fraction,
            shape=list(res.product.sci.shape),
            members=[dataclasses.asdict(m) for m in res.members],
            skipped_no_overlap=res.skipped_no_overlap,
        )
        logger.info(
            "coadd: wrote %s (N=%d, TEXPTIME=%.1f s)", out, res.n_combine, res.total_exptime
        )
    except Exception as exc:  # one group's failure must not abort the run
        logger.error("coadd of %s/%s failed: %s", job.object_key, job.filter_key, exc)
        result["error"] = str(exc)
    result["duration_s"] = time.monotonic() - start
    result["peak_rss_mb"] = read_peak_rss_mb()
    return result


def _in(reference: str | None, infos: list[FrameInfo]) -> bool:
    if reference is None:
        return False
    wanted = Path(reference).resolve()
    return any(i.path.resolve() == wanted for i in infos)


def _call_group(job: _GroupJob) -> dict[str, Any]:
    return _process_group(job)


def _status_rows(
    plans: list[GroupPlan],
    results: dict[tuple[str, str], dict[str, Any]],
    unreadable: list[tuple[Path, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def base(info: FrameInfo) -> dict[str, Any]:
        row: dict[str, Any] = dict.fromkeys(STATUS_FIELDNAMES)
        row.update(
            path=str(info.path),
            raw_name=info.path.name,
            object=info.object_key,
            filter=info.filter_key,
            exptime=info.exptime,
            astrometry_rms=info.rms_arcsec if math.isfinite(info.rms_arcsec) else "",
            used=False,
        )
        return row

    for plan in plans:
        group = results.get((plan.object_key, plan.filter_key), {})
        members = {m["path"]: m for m in group.get("members", [])}
        for info in plan.accepted:
            row = base(info)
            row["output"] = group.get("output")
            member = members.get(str(info.path))
            if member is not None:
                row.update(
                    used=True,
                    reference=member["is_reference"],
                    scale=member["scale"],
                    scale_source=member["scale_source"],
                    noise_scale=member["noise_scale"],
                )
            else:
                row["error"] = group.get("error") or (
                    "no valid pixel on the output grid"
                    if str(info.path) in group.get("skipped_no_overlap", [])
                    else "not coadded"
                )
            rows.append(row)
        for info, reason in plan.skipped:
            row = base(info)
            row["error"] = reason
            rows.append(row)
    for path, reason in unreadable:
        row = dict.fromkeys(STATUS_FIELDNAMES)
        row.update(path=str(path), raw_name=path.name, used=False, error=reason)
        rows.append(row)
    return rows


def _write_status(outdir: Path, rows: list[dict[str, Any]]) -> None:
    with (outdir / STATUS_CSV_NAME).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _run(args: argparse.Namespace) -> int:
    settings = configure_from_args(args)
    settings = _settings_with_overrides(settings, args)

    paths = list(iter_fits_files(args.inputs, patterns=["*_proc.fits"], recursive=False))
    if not paths:
        logger.error("no _proc.fits files found among %s", args.inputs)
        return 2
    outdir = Path(args.outdir) if args.outdir else paths[0].parent

    infos: list[FrameInfo] = []
    unreadable: list[tuple[Path, str]] = []
    for path in paths:
        try:
            infos.append(read_frame_info(path, settings))
        except Exception as exc:
            logger.error("cannot read the header of %s: %s", path, exc)
            unreadable.append((path, f"unreadable: {exc}"))
    rms_max = rms_limit(
        settings, profile_rms_max(infos[0].path, args.instrument) if infos else None
    )
    plans = plan_groups(
        infos,
        settings,
        object_name=args.object_name,
        filter_name=args.filter_name,
        rms_max=rms_max,
        max_frames=args.max_frames,
        exptime_min=args.exptime_min,
    )
    if not plans:
        logger.error("no frame matches --object %s --filter %s", args.object_name, args.filter_name)
        return 2
    if args.reference is not None and not any(_in(args.reference, plan.accepted) for plan in plans):
        logger.error("--reference %s is not among the usable frames of any group", args.reference)
        return 2

    jobs: list[_GroupJob] = []
    results: dict[tuple[str, str], dict[str, Any]] = {}
    for plan in plans:
        n = len(plan.accepted)
        if n < settings.coadd.min_frames:
            msg = f"{n} usable frame(s), fewer than coadd.min_frames = {settings.coadd.min_frames}"
            logger.warning("%s/%s: %s", plan.object_key, plan.filter_key, msg)
            results[(plan.object_key, plan.filter_key)] = {
                "object": plan.object_key,
                "filter": plan.filter_key,
                "written": False,
                "error": msg,
                "members": [],
                "output": None,
                "n_frames": n,
            }
            continue
        jobs.append(
            _GroupJob(
                object_key=plan.object_key,
                filter_key=plan.filter_key,
                paths=[str(i.path) for i in plan.accepted],
                reference=args.reference,
                out_path=str(outdir / output_name(plan.object_key, plan.filter_key)),
                settings=settings,
                cutout=tuple(args.cutout) if args.cutout else None,
                clip_floor=args.clip_floor,
                scratch_dir=args.scratch_dir,
                overwrite=settings.runtime.clobber,
                dry_run=settings.runtime.dry_run,
                plot=args.plot,
            )
        )

    outdir.mkdir(parents=True, exist_ok=True)
    nprocs_req = max(1, settings.runtime.nprocs)
    sample = max((i.shape[0] * i.shape[1] for p in plans for i in p.accepted), default=0)
    per_worker_mb = (
        sample * STAGE_BYTES_PER_PIXEL["coadd"] / (1024.0 * 1024.0) + settings.calib.max_memory_mb
        if sample
        else 0.0
    )
    nprocs = safe_worker_count(
        min(nprocs_req, max(1, len(jobs))),
        per_worker_mb,
        settings.runtime.memory_reserve_mb,
        stage="coadd",
    )
    logger.info("coadd: %d group(s), %d worker(s)", len(jobs), nprocs)

    if settings.runtime.release_memory:
        release_memory("coadd.before_run", level=logging.INFO)
    done: list[dict[str, Any]] = []
    if nprocs > 1 and len(jobs) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        mp_queue: multiprocessing.Queue = mp_ctx.Queue()
        listener = log_listener(mp_queue)
        try:
            with ProcessPoolExecutor(
                max_workers=nprocs,
                mp_context=mp_ctx,
                max_tasks_per_child=1,
                initializer=worker_log_config,
                initargs=(mp_queue, settings.runtime.loglevel),
            ) as pool:
                done = list(pool.map(_call_group, jobs))
        finally:
            listener.stop()
    else:
        for job in jobs:
            done.append(_process_group(job))
            if settings.runtime.release_memory:
                release_memory("coadd.group")
    for res in done:
        results[(res["object"], res["filter"])] = res

    rows = _status_rows(plans, results, unreadable)
    _write_status(outdir, rows)
    params = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "robo43_version": robo43.pipeline_version(),
        "config_hash": settings.config_hash(),
        "coadd_settings": dataclasses.asdict(settings.coadd),
        "astrometry_rms_max_arcsec": rms_max,
        "options": {
            "object": args.object_name,
            "filter": args.filter_name,
            "reference": args.reference,
            "cutout": args.cutout,
            "clip_floor": args.clip_floor,
            "max_frames": args.max_frames,
            "exptime_min": args.exptime_min,
            "dry_run": settings.runtime.dry_run,
            "clobber": settings.runtime.clobber,
        },
        "groups": list(results.values()),
    }
    (outdir / PARAMS_JSON_NAME).write_text(json.dumps(params, indent=2, default=str))

    n_ok = sum(1 for r in results.values() if r.get("written"))
    log_peak_rss_summary("coadd")
    if settings.runtime.dry_run:
        return 0
    logger.info("coadd complete: %d/%d group(s) written", n_ok, len(results))
    return 0 if n_ok else 1


SUBCOMMAND = Subcommand(
    name="coadd",
    help="Coadd solved _proc.fits products per (object, filter) onto a common WCS.",
    add_arguments=_add_arguments,
    run=_run,
)
register(SUBCOMMAND)
