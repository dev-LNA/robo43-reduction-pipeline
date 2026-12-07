"""Tests for robo43.products.coadd on small synthetic products (no real frames)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from astropy.io import fits

from robo43.calib import combine as combine_mod
from robo43.config import load_settings
from robo43.exceptions import ProductError
from robo43.products import coadd as coadd_mod
from robo43.products.coadd import (
    CoaddResult,
    choose_reference,
    coadd_frames,
    combine_blocks,
    cutout_grid,
    normalise_filter,
    normalise_object,
    plan_groups,
    read_frame_info,
    select_frames,
)
from robo43.products.dq import DQ
from robo43.products.mef import ReducedProduct
from tests.fixtures.synthetic_proc import (
    NOISE,
    SHAPE,
    SKY,
    make_wcs,
    noisy_frame,
    star_field,
    write_proc,
)

STARS = [(20, 20, 2000.0), (60, 30, 1500.0), (40, 60, 3000.0), (75, 65, 1000.0), (30, 45, 2500.0)]


@pytest.fixture
def settings():
    return load_settings(use_user_config=False, env={})


def _no_rejection(settings):
    return settings.replace(coadd=dataclasses.replace(settings.coadd, reject_sigma=1e9))


def _frames(tmp_path, settings, specs):
    """``specs``: list of dicts of ``write_proc`` kwargs plus ``seed``/``stars``/... -> infos."""
    infos = []
    for i, spec in enumerate(specs):
        spec = dict(spec)
        sci = spec.pop("sci", None)
        if sci is None:
            sci = noisy_frame(spec.pop("seed", i), spec.pop("stars", STARS))
        spec.setdefault("rms", 0.2 + 0.01 * i)
        path = write_proc(tmp_path / f"f{i}_proc.fits", sci, **spec)
        infos.append(read_frame_info(path, settings))
    return infos


# ------------------------------------------------------------------ names and selection


@pytest.mark.parametrize(
    "raw", ["B-Bessel", "B-Bessell", "B", "b", " B_bessell ", "B-Johnson", "bBessell"]
)
def test_filter_variants_group_together(raw):
    assert normalise_filter(raw) == "B"


def test_filter_normalisation_keeps_distinct_filters_apart():
    assert normalise_filter("V-Bessell") == "V"
    assert normalise_filter("r-SDSS") == "R"
    assert normalise_filter("rSDSS") == "R"
    assert normalise_filter("J0378") == "J0378"
    assert normalise_filter("B") != normalise_filter("V")
    for missing in (None, "", "  ", "None"):
        assert normalise_filter(missing) == "UNKNOWN"


def test_object_normalisation_tolerates_missing_and_applies_aliases(settings):
    assert normalise_object(None, settings) == "unknown"
    assert normalise_object("  ", settings) == "unknown"
    assert normalise_object("Eta_Car", settings) == "eta car"
    assert normalise_object("ETACAR", settings) == "eta car"
    assert normalise_object("My  Target", settings) == "my target"


def test_missing_object_card_is_tolerated(tmp_path, settings):
    path = write_proc(tmp_path / "a_proc.fits", noisy_frame(0), obj=None)
    info = read_frame_info(path, settings)
    assert info.object_key == "unknown"
    assert info.object_raw is None
    plans = plan_groups([info], settings, rms_max=0.3)
    assert [(p.object_key, p.filter_key) for p in plans] == [("unknown", "R")]


def test_unsolved_and_high_rms_frames_are_skipped_with_reasons(tmp_path, settings, caplog):
    infos = _frames(
        tmp_path,
        settings,
        [
            {"rms": 0.2},
            {"rms": 0.25},
            {"rms": 0.2, "solved": False},
            {"rms": 0.9},
            {"rms": None},
            {"rms": 0.2, "exptime": None},
        ],
    )
    with caplog.at_level("WARNING"):
        accepted, skipped = select_frames(infos, rms_max=0.3)
    assert [i.path.name for i in accepted] == ["f0_proc.fits", "f1_proc.fits"]
    reasons = {i.path.name: why for i, why in skipped}
    assert "not solved" in reasons["f2_proc.fits"]
    assert "above the limit" in reasons["f3_proc.fits"]
    assert "ASTRRMS" in reasons["f4_proc.fits"]
    assert "EXPTIME" in reasons["f5_proc.fits"]
    assert "not solved" in caplog.text


def test_select_frames_exptime_min(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{"exptime": 0.1}, {"exptime": 1.0}, {"exptime": 30.0}])
    accepted, skipped = select_frames(infos, rms_max=0.3, exptime_min=1.0)
    assert [i.exptime for i in accepted] == [1.0, 30.0]
    assert len(skipped) == 1 and "below the minimum 1 s" in skipped[0][1]
    plans = plan_groups(infos, settings, rms_max=0.3, exptime_min=1.0)
    assert sum(len(p.accepted) for p in plans) == 2


def test_groups_by_normalised_object_and_filter(tmp_path, settings):
    specs = [
        {"filt": "B-Bessel", "obj": "Target"},
        {"filt": "B-Bessell", "obj": "TARGET"},
        {"filt": "B", "obj": "target"},
        {"filt": "R", "obj": "Target"},
        {"filt": "B", "obj": "Other"},
    ]
    infos = _frames(tmp_path, settings, specs)
    plans = plan_groups(infos, settings, rms_max=0.3)
    sizes = {(p.object_key, p.filter_key): len(p.accepted) for p in plans}
    assert sizes == {("other", "B"): 1, ("target", "B"): 3, ("target", "R"): 1}
    only = plan_groups(infos, settings, object_name="TARGET", filter_name="b-bessel", rms_max=0.3)
    assert [(p.object_key, p.filter_key, len(p.accepted)) for p in only] == [("target", "B", 3)]
    capped = plan_groups(infos, settings, rms_max=0.3, max_frames=2)
    assert max(len(p.accepted) for p in capped) == 2


def test_reference_is_best_rms_or_explicit(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{"rms": 0.25}, {"rms": 0.1}, {"rms": 0.2}])
    assert choose_reference(infos).path.name == "f1_proc.fits"
    assert choose_reference(infos, infos[2].path).path.name == "f2_proc.fits"
    with pytest.raises(ProductError, match="not among"):
        choose_reference(infos, tmp_path / "elsewhere_proc.fits")
    with pytest.raises(ProductError):
        choose_reference([])


# ------------------------------------------------------------------ the combination


def test_weighted_mean_equals_the_analytic_inverse_variance_result():
    rng = np.random.default_rng(3)
    n, ny, nx = 4, 10, 12
    x = rng.normal(50.0, 5.0, size=(n, ny, nx)).astype(np.float32)
    sigma = np.array([1.0, 2.0, 4.0, 8.0])[:, None, None] * (1 + rng.random((n, ny, nx)))
    sigma = sigma.astype(np.float32)
    scales = np.array([1.0, 2.0, 0.5, 1.5])
    noise = np.array([1.0, 1.1, 0.9, 1.0])
    times = np.array([10.0, 20.0, 30.0, 40.0])
    out = combine_blocks(
        x, sigma, scales=scales, noise_scales=noise, exptimes=times, reject_sigma=math.inf
    )
    xs = x.astype(np.float64) * scales[:, None, None]
    ss = sigma.astype(np.float64) * (scales * noise)[:, None, None]
    w = 1.0 / ss**2
    np.testing.assert_allclose(out.data, (w * xs).sum(0) / w.sum(0), rtol=1e-5)
    np.testing.assert_allclose(out.err, np.sqrt(1.0 / w.sum(0)), rtol=1e-5)
    np.testing.assert_allclose(out.weight, w.sum(0), rtol=1e-5)
    np.testing.assert_allclose(out.expmap, times.sum())
    assert (out.n_used == n).all()
    assert not out.clipped.any()


def test_combine_blocks_is_blockwise_and_independent_of_the_block_size(monkeypatch, tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(100.0, 3.0, size=(5, 40, 30)).astype(np.float32)
    x[2, 7, 9] += 500.0
    sig = np.full(x.shape, 3.0, dtype=np.float32)
    mm = np.lib.format.open_memmap(tmp_path / "x.npy", mode="w+", dtype=np.float32, shape=x.shape)
    mm[:] = x
    blocks = []
    real = combine_mod.row_block_size

    def spy(shape, n_frames, max_memory_mb):
        blocks.append(real(shape, n_frames, max_memory_mb))
        return blocks[-1]

    monkeypatch.setattr(coadd_mod, "row_block_size", spy)
    kwargs = {"scales": np.ones(5), "noise_scales": np.ones(5), "exptimes": np.ones(5)}
    tiny = combine_blocks(mm, sig, max_memory_mb=0.05, **kwargs)
    whole = combine_blocks(x, sig, max_memory_mb=1e6, **kwargs)
    assert blocks[0] < 40 <= blocks[1]  # the small budget really split the rows
    np.testing.assert_array_equal(tiny.data, whole.data)
    np.testing.assert_array_equal(tiny.n_used, whole.n_used)
    assert tiny.clipped[7, 9]


def test_outlier_along_the_stack_axis_is_rejected_and_flagged():
    rng = np.random.default_rng(5)
    x = rng.normal(100.0, 2.0, size=(3, 20, 20))
    x[1, 5, 5] += 400.0  # a cosmic ray in one of only THREE frames
    sig = np.full(x.shape, 2.0)
    kw = {"scales": np.ones(3), "noise_scales": np.ones(3), "exptimes": np.ones(3)}
    out = combine_blocks(x, sig, reject_sigma=3.0, **kw)
    assert out.clipped[5, 5]
    assert out.n_used[5, 5] == 2
    assert abs(out.data[5, 5] - 100.0) < 6.0
    assert combine_blocks(x, sig, reject_sigma=1e9, **kw).data[5, 5] > 130.0


def test_two_frames_cannot_tell_which_one_is_the_outlier():
    x = np.full((2, 4, 4), 10.0)
    x[1] = 500.0
    out = combine_blocks(
        x, np.ones_like(x), scales=np.ones(2), noise_scales=np.ones(2), exptimes=np.ones(2)
    )
    assert not out.clipped.any()
    assert (out.n_used == 2).all()


def test_median_combine_and_unknown_method():
    x = np.stack([np.full((3, 3), v) for v in (1.0, 2.0, 100.0)])
    kw = {
        "scales": np.ones(3),
        "noise_scales": np.ones(3),
        "exptimes": np.ones(3),
        "reject_sigma": 1e9,
    }
    out = combine_blocks(x, np.ones_like(x), method="median", **kw)
    np.testing.assert_allclose(out.data, 2.0)
    with pytest.raises(ProductError, match="unknown combine method"):
        combine_blocks(x, np.ones_like(x), method="mode", **kw)


# ------------------------------------------------------------------ the coadd of frames


def test_identical_frames_leave_values_unchanged_and_count_the_reference_once(
    tmp_path, settings, monkeypatch
):
    sci = noisy_frame(0, STARS)
    infos = _frames(tmp_path, settings, [{"sci": sci}] * 4)
    calls = []
    real = coadd_mod.reproject_interp

    def spy(*args, **kwargs):
        calls.append(kwargs.get("order"))
        return real(*args, **kwargs)

    monkeypatch.setattr(coadd_mod, "reproject_interp", spy)
    res = coadd_frames(infos, settings, reference=choose_reference(infos))

    assert calls.count("bilinear") == 4  # every frame, the reference included, exactly once
    assert calls.count("nearest-neighbor") == 4
    np.testing.assert_allclose(res.product.sci, sci.astype(np.float32), rtol=1e-5, atol=1e-3)
    assert res.n_combine == 4
    assert res.total_exptime == 240.0
    assert [m.is_reference for m in res.members].count(True) == 1
    assert len({m.path for m in res.members}) == 4
    header = res.product.header
    assert header["NCOMBINE"] == 4
    assert header["TEXPTIME"] == 240.0
    assert header["EXPREF"] == 60.0
    assert "EXPTIME" not in header
    assert header["COADDREF"] == infos[0].path.name
    assert sum(str(c).startswith("coadd member") for c in header["HISTORY"]) == 4
    assert not (res.product.dq & int(DQ.CLIPPED)).any()
    assert (res.product.dq == 0).all()


def test_texptime_sums_every_member_exptime(tmp_path, settings):
    infos = _frames(
        tmp_path,
        settings,
        [{"exptime": 30.0}, {"exptime": 60.0}, {"exptime": 90.0}, {"exptime": 120.0}],
    )
    res = coadd_frames(infos, settings, reference=infos[0])
    assert res.total_exptime == 300.0
    assert res.product.header["TEXPTIME"] == 300.0
    assert res.product.header["NCOMBINE"] == 4
    assert res.members[0].is_reference


def test_missing_scratch_dir_is_created(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{}, {}, {}])
    scratch = tmp_path / "not" / "yet" / "there"
    res = coadd_frames(infos, settings, reference=infos[0], scratch_dir=scratch)
    assert res.product.header["NCOMBINE"] == 3
    assert scratch.is_dir() and not any(scratch.iterdir())


def test_weighted_mean_end_to_end_matches_analytic_with_the_recorded_noise_factors(
    tmp_path, settings
):
    noises = (2.0, 4.0, 8.0)
    frames = [noisy_frame(i, STARS, noise=n) for i, n in enumerate(noises)]
    specs = [
        {"sci": f, "err": n, "rms": 0.1 + 0.01 * i}
        for i, (f, n) in enumerate(zip(frames, noises, strict=True))
    ]
    infos = _frames(tmp_path, settings, specs)
    res = coadd_frames(infos, _no_rejection(settings), reference=infos[0])
    w = np.array([1.0 / (n * m.noise_scale) ** 2 for n, m in zip(noises, res.members, strict=True)])
    expected = sum(wi * f for wi, f in zip(w, frames, strict=True)) / w.sum()
    np.testing.assert_allclose(res.product.sci, expected, rtol=1e-4, atol=2e-3)
    np.testing.assert_allclose(res.product.err, math.sqrt(1.0 / w.sum()), rtol=1e-4)
    np.testing.assert_allclose(res.product.weight, w.sum(), rtol=1e-4)
    # the frame noise really is measured from the background: close to the declared ERR
    assert all(0.85 < m.noise_scale < 1.15 for m in res.members)


def test_noise_factor_recovers_an_underestimated_err(tmp_path, settings):
    frames = [noisy_frame(i, STARS, noise=NOISE) for i in range(3)]
    infos = _frames(
        tmp_path,
        settings,
        [{"sci": frames[0], "err": NOISE / 2}] + [{"sci": f} for f in frames[1:]],
    )
    res = coadd_frames(infos, _no_rejection(settings), reference=infos[0])
    assert 1.8 < res.members[0].noise_scale < 2.2
    assert 0.85 < res.members[1].noise_scale < 1.15


def test_cosmic_ray_and_trail_are_rejected_and_flagged_clipped(tmp_path, settings):
    frames = [noisy_frame(i, STARS) for i in range(6)]
    frames[2][40, 30] += 5000.0  # cosmic ray
    frames[4][5, 10:60] += 800.0  # satellite trail (clear of the stars)
    infos = _frames(tmp_path, settings, [{"sci": f} for f in frames])
    clean = coadd_frames(infos, settings, reference=infos[0])
    raw = coadd_frames(infos, _no_rejection(settings), reference=infos[0])

    err = float(np.median(clean.product.err))
    assert abs(clean.product.sci[40, 30] - SKY) < 5 * err
    assert raw.product.sci[40, 30] > SKY + 500
    flagged = (clean.product.dq & int(DQ.CLIPPED)) != 0
    assert flagged[40, 30]
    assert flagged[5, 10:60].mean() > 0.9
    assert np.abs(clean.product.sci[5, 10:60] - SKY).max() < 6 * err
    assert not (raw.product.dq & int(DQ.CLIPPED)).any()
    assert 0.0 < clean.rejected_fraction < 0.01
    assert clean.product.header["TEXPTIME"] == 360.0  # rejected pixels do not change membership


def test_exptime_scaling_brings_every_frame_to_the_reference_exposure(tmp_path, settings):
    specs = []
    for i, (t, rms) in enumerate(((60.0, 0.1), (30.0, 0.2), (120.0, 0.2))):
        f = t / 60.0
        specs.append(
            {
                "sci": noisy_frame(i, STARS, noise=NOISE * f, gain_factor=f),
                "err": NOISE * f,
                "exptime": t,
                "rms": rms,
            }
        )
    infos = _frames(tmp_path, settings, specs)
    res = coadd_frames(infos, _no_rejection(settings), reference=infos[0])
    assert [m.scale for m in res.members] == pytest.approx([1.0, 2.0, 0.5])
    assert {m.scale_source for m in res.members} == {"exptime"}
    assert res.exposure_ref == 60.0
    assert res.product.header["EXPREF"] == 60.0
    assert res.total_exptime == 210.0
    assert abs(np.median(res.product.sci) - SKY) < 0.5
    clean = star_field(STARS)
    star = res.product.sci[45, 30] - SKY  # peak of the 2500 star
    assert abs(star - clean[45, 30]) < 25


def test_starflux_scaling_uses_the_median_flux_ratio_of_common_stars(tmp_path, settings):
    specs = []
    for i, f in enumerate((1.0, 0.6, 0.8)):  # transparency changes at equal EXPTIME
        specs.append(
            {
                "sci": noisy_frame(i, STARS, noise=NOISE * f, gain_factor=f),
                "err": NOISE * f,
                "rms": 0.1 + 0.05 * i,
            }
        )
    infos = _frames(tmp_path, settings, specs)
    res = coadd_frames(infos, _no_rejection(settings), reference=infos[0], scale_by="starflux")
    assert [m.scale for m in res.members] == pytest.approx([1.0, 1 / 0.6, 1 / 0.8], rel=0.03)
    assert {m.scale_source for m in res.members} == {"starflux"}
    assert res.exposure_ref == 60.0
    peak = res.product.sci[45, 30] - SKY
    assert abs(peak - star_field(STARS)[45, 30]) < 40


def test_starflux_falls_back_to_exptime_without_common_stars(tmp_path, settings, caplog):
    infos = _frames(
        tmp_path,
        settings,
        [
            {"stars": [], "exptime": 60.0},
            {"stars": [], "exptime": 30.0},
            {"stars": [], "exptime": 60.0},
        ],
    )
    with caplog.at_level("WARNING"):
        res = coadd_frames(infos, settings, reference=infos[0], scale_by="starflux")
    assert [m.scale_source for m in res.members][1] == "exptime-fallback"
    assert res.members[1].scale == pytest.approx(2.0)
    assert "common stars" in caplog.text


def test_scale_none_writes_no_exposure_reference(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{"exptime": 30.0}, {"exptime": 60.0}])
    res = coadd_frames(infos, settings, reference=infos[0], scale_by="none")
    assert res.exposure_ref is None
    assert "EXPREF" not in res.product.header
    assert res.product.header["TEXPTIME"] == 90.0
    assert [m.scale for m in res.members] == [1.0, 1.0]


def test_shifted_frame_is_reprojected_onto_the_reference_grid(tmp_path, settings):
    star = [(40.0, 40.0, 3000.0)]
    ref = noisy_frame(0, star)
    # the same sky seen through a WCS shifted by (+3, -2): the star sits at (43, 38) there
    moved = noisy_frame(1, [(43.0, 38.0, 3000.0)])
    infos = _frames(
        tmp_path,
        settings,
        [{"sci": ref, "rms": 0.1}, {"sci": moved, "wcs": make_wcs(shift=(3.0, -2.0))}],
    )
    res = coadd_frames(infos, _no_rejection(settings), reference=infos[0])
    sci = res.product.sci - SKY
    window = sci[35:46, 35:46]
    yy, xx = np.mgrid[35:46, 35:46]
    cx = float((window * xx).sum() / window.sum())
    cy = float((window * yy).sum() / window.sum())
    assert (cx, cy) == pytest.approx((40.0, 40.0), abs=0.15)
    assert np.unravel_index(np.argmax(res.product.sci), sci.shape) == (40, 40)
    # the shifted frame does not cover the right-hand edge: half the weight there
    assert res.product.weight[40, 94] < 0.7 * res.product.weight[40, 40]
    assert res.product.weight[40, 94] > 0.0
    assert res.wcs.wcs.crpix[0] == pytest.approx(make_wcs().wcs.crpix[0])


def test_cutout_grid_and_cutout_coadd(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{}, {}, {}])
    wcs = make_wcs()
    ra, dec = (float(v) for v in wcs.pixel_to_world_values(40.0, 60.0))  # the 3000 e star
    _, cut_shape = cutout_grid(wcs, SHAPE, (ra, dec, 30, 20))
    assert cut_shape == (20, 30)
    res = coadd_frames(infos, settings, reference=infos[0], cutout=(ra, dec, 30, 20))
    assert res.product.sci.shape == (20, 30)
    with fits.open(res.write(tmp_path / "cut_coadd.fits")) as hdul:
        assert hdul["SCI"].header["NAXIS1"] == 30
        assert hdul["SCI"].header["NAXIS2"] == 20
    centre = res.wcs.pixel_to_world_values(14.5, 9.5)
    assert tuple(float(v) for v in centre) == pytest.approx((ra, dec), abs=2e-4)
    # the cutout is the matching window of the full coadd, and the star sits where its WCS says
    full = coadd_frames(infos, settings, reference=infos[0])
    dx = round(float(full.wcs.wcs.crpix[0] - res.wcs.wcs.crpix[0]))
    dy = round(float(full.wcs.wcs.crpix[1] - res.wcs.wcs.crpix[1]))
    window = full.product.sci[dy : dy + 20, dx : dx + 30]
    assert np.abs(res.product.sci - window).max() < 5 * float(np.median(full.product.err))
    x, y = (float(v) for v in res.wcs.world_to_pixel_values(ra, dec))
    assert np.unravel_index(np.argmax(res.product.sci), (20, 30)) == (round(y), round(x))
    with pytest.raises(ProductError, match="outside"):
        cutout_grid(wcs, SHAPE, (ra + 5.0, dec, 30, 20))


def test_sky_subtraction_is_opt_in_and_source_masked(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{}, {}, {}])
    default = coadd_frames(infos, settings, reference=infos[0])
    assert abs(np.median(default.product.sci) - SKY) < 1.0
    assert default.product.header["SKYSUB"] is False
    assert all(m.sky is None for m in default.members)
    sub = coadd_frames(infos, settings, reference=infos[0], sky_subtract=True)
    assert abs(np.median(sub.product.sci)) < 1.0
    assert sub.product.header["SKYSUB"] is True
    assert all(m.sky == pytest.approx(SKY, abs=2.0) for m in sub.members)
    # a star is not swallowed by the sky model
    assert sub.product.sci[60, 40] > 2000.0


def test_dq_propagation_footprint_and_bitwise(tmp_path, settings):
    dqs = []
    for i in range(3):
        dq = np.zeros(SHAPE, dtype=np.int32)
        dq[10, 10] = int(DQ.SATURATED)  # saturated in every frame
        dq[20, 20] = int(DQ.COSMIC_RAY) if i == 0 else 0  # in one frame only
        dqs.append(dq)
    infos = _frames(tmp_path, settings, [{"dq": d} for d in dqs])
    big = (100, 120)
    res = coadd_frames(infos, settings, reference=infos[0], grid=(make_wcs(big), big))
    dq = res.product.dq
    # grid is 12 columns / 10 rows larger, the frames sit at (+12, +10) in it
    assert dq[0, 0] & int(DQ.NO_DATA)
    assert res.product.weight[0, 0] == 0.0
    assert not dq[50, 60] & int(DQ.NO_DATA)
    assert dq[10 + 10, 10 + 12] & int(DQ.SATURATED)
    assert res.product.weight[20, 22] == 0.0
    assert dq[20 + 10, 20 + 12] == 0  # a single frame's flag does not poison the stack
    assert res.product.weight[30, 32] > 0.0
    assert res.product.err.min() > 0 and np.isfinite(res.product.sci).all()


def test_frame_without_overlap_is_left_out_of_the_header_counts(tmp_path, settings):
    far = make_wcs(crval=(160.0, 5.0))
    infos = _frames(tmp_path, settings, [{}, {}, {"wcs": far}])
    res = coadd_frames(infos, settings, reference=infos[0])
    assert res.n_combine == 2
    assert res.total_exptime == 120.0
    assert res.skipped_no_overlap == [str(infos[2].path)]


def test_coadd_refuses_too_few_frames_and_foreign_reference(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{}, {}])
    one = settings.replace(coadd=dataclasses.replace(settings.coadd, min_frames=3))
    with pytest.raises(ProductError, match="min_frames"):
        coadd_frames(infos, one, reference=infos[0])
    stranger = _frames(tmp_path / "..", settings, [{}])[0]
    with pytest.raises(ProductError, match="reference"):
        coadd_frames(infos, settings, reference=dataclasses.replace(stranger, path=tmp_path / "x"))
    bad = dataclasses.replace(infos[1], exptime=None)
    with pytest.raises(ProductError, match="EXPTIME"):
        coadd_frames([infos[0], bad], settings, reference=infos[0])


def test_write_honours_overwrite_and_roundtrips(tmp_path, settings):
    infos = _frames(tmp_path, settings, [{}, {}, {}])
    res = coadd_frames(infos, settings, reference=infos[0])
    assert isinstance(res, CoaddResult)
    out = tmp_path / "TARGET_R_coadd.fits"
    res.write(out)
    with pytest.raises(FileExistsError):
        res.write(out)
    res.write(out, overwrite=True)
    with fits.open(out) as hdul:
        assert [h.name for h in hdul] == ["SCI", "ERR", "DQ", "WEIGHT", "EXPMAP"]
        assert hdul["EXPMAP"].data.max() == pytest.approx(180.0)
        assert "CTYPE1" in hdul["ERR"].header  # WCS mirrored into every plane
    back = ReducedProduct.read(out)
    assert back.header["NCOMBINE"] == 3
    np.testing.assert_array_equal(back.sci, res.product.sci)
    assert back.weight is not None
