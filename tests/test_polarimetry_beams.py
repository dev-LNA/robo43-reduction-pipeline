import numpy as np
import pytest

from robo43.polarimetry import frame_shift, measure_beam_offset, measure_beams, pair_beams
from robo43.polarimetry.flags import SourceFlag
from robo43.products.dq import DQ


def field(offset=(61.8, 60.6), *, size=1024, n_pairs=60, n_single=20, seed=0):
    rng = np.random.default_rng(seed)
    lower = rng.uniform(20, size - 80, (n_pairs, 2))
    flux = 10 ** rng.uniform(3, 5, n_pairs)
    pos = np.concatenate([lower, lower + offset, rng.uniform(0, size, (n_single, 2))])
    flux = np.concatenate(
        [flux, flux * rng.uniform(0.9, 1.1, n_pairs), 10 ** rng.uniform(3, 5, n_single)]
    )
    pos = pos + rng.normal(0, 0.3, pos.shape)
    return pos[:, 0], pos[:, 1], flux


@pytest.mark.parametrize(
    ("offset", "size", "limits"),
    [((61.8, 60.6), 1024, (20, 120)), ((30.9, 30.3), 512, (10, 60)),
     ((-61.8, 60.6), 1024, (20, 120)), ((85.0, 0.0), 1024, (20, 120))],
)
def test_offset_and_pairs(offset, size, limits):
    x, y, flux = field(offset, size=size)
    found = measure_beam_offset(x, y, flux, min_sep_px=limits[0], max_sep_px=limits[1])
    assert found is not None
    assert np.hypot(found.dx - offset[0], found.dy - offset[1]) < 0.3 or (
        offset[1] == 0 and np.hypot(abs(found.dx) - offset[0], found.dy) < 0.3
    )
    assert found.n_pairs >= 50 and found.scatter_px < 1.0
    pairs = pair_beams(x, y, flux, found)
    assert sum(j == i + 60 for i, j in pairs) >= 50
    used = [i for pair in pairs for i in pair]
    assert len(used) == len(set(used))


def test_mirrored_offset_is_oriented_upwards():
    x, y, flux = field((-61.8, -60.6))
    found = measure_beam_offset(x, y, flux, min_sep_px=20, max_sep_px=120)
    assert (found.dx, found.dy) == pytest.approx((61.8, 60.6), abs=0.3)


@pytest.mark.parametrize("seed", range(20))
def test_random_field_gives_none(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 1024, (2, 140))
    flux = 10 ** rng.uniform(3, 4, 140)
    assert measure_beam_offset(x, y, flux, min_sep_px=20, max_sep_px=120) is None


def test_sparse_field():
    x, y = np.array([100.0, 160.0]), np.array([100.0, 160.0])
    flux = np.array([1000.0, 1000.0])
    assert measure_beam_offset(x, y, flux, min_sep_px=20, max_sep_px=120) is None
    found = measure_beam_offset(
        x, y, flux, min_sep_px=20, max_sep_px=120, min_pairs=1, max_fap=None
    )
    assert (found.dx, found.dy, found.n_pairs) == (60.0, 60.0, 1)


def test_frame_shift_ignores_beam_alias():
    x, y, flux = field(n_pairs=15, n_single=3)
    order = np.argsort(flux)[::-1]
    ref = np.column_stack([x, y])[order]
    noise = np.random.default_rng(1).normal(0, 0.1, ref.shape)
    moved = ref + np.array([5.3, -7.1]) + noise
    shift = frame_shift(ref, moved)
    assert (shift.dx, shift.dy) == pytest.approx((5.3, -7.1), abs=0.1)
    assert shift.n_match >= 30
    single = frame_shift([[100, 100], [160, 160]], [[103, 101], [163, 161]])
    assert (single.dx, single.dy, single.n_match) == (3.0, 1.0, 2)
    assert frame_shift(ref, np.empty((0, 2))) is None


def star_image(stars, *, shape=(160, 200), sigma=2.0, sky=100.0, noise=0.0, seed=0):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.full(shape, sky, float)
    for x, y, flux in stars:
        image += flux / (2 * np.pi * sigma**2) * np.exp(
            -((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)
        )
    err = np.sqrt(image)
    if noise:
        image = image + np.random.default_rng(seed).normal(0, noise, shape)
    return image, err


STARS = [(50.3, 40.7, 2e5), (112.1, 101.3, 1.8e5), (65.0, 45.0, 1e5)]


def test_measure_beams_fluxes_with_neighbour():
    image, err = star_image(STARS, noise=2.0)
    result = measure_beams(
        image, err, None, [[51.0, 40.0]], [[111.5, 102.0]], [8.0, 10.0],
        annulus=(14.0, 24.0), other_xy=[[65.0, 45.0]],
    )
    assert result.xy_lower[0] == pytest.approx((50.3, 40.7), abs=0.15)
    assert result.xy_upper[0] == pytest.approx((112.1, 101.3), abs=0.05)
    np.testing.assert_allclose(result.sky_upper, 100.0, rtol=0.005)
    np.testing.assert_allclose(result.flux_upper[0], 1.8e5, rtol=0.01)
    assert result.err_upper.shape == (1, 2) and result.err_upper[0, 1] > result.err_upper[0, 0]
    assert not result.flags_upper.any()
    # the neighbour 15 px away overlaps the apertures of the lower beam
    assert result.flags_lower[0].tolist() == [int(SourceFlag.PARTNER_CONTAMINATED)] * 2
    isolated = star_image(STARS[:2])
    clean = measure_beams(*isolated, None, [[50, 41]], [[112, 101]], [9.0], annulus=(14, 24))
    np.testing.assert_allclose(clean.flux_lower[0], 2e5, rtol=0.01)


def test_measure_beams_flags_and_bad_pixels():
    image, err = star_image(STARS[:2])
    reference = measure_beams(
        image, err, None, [[50.3, 40.7]], [[112.1, 101.3]], [8.0], annulus=(12, 20),
        recentre=False,
    )
    dq = np.zeros(image.shape, np.int32)
    image[43, 53] = 1e7
    dq[43, 53] = DQ.COSMIC_RAY
    dq[101, 112] = DQ.SATURATED
    result = measure_beams(
        image, err, dq, [[50.3, 40.7]], [[112.1, 101.3]], [2.0, 8.0], annulus=(12, 20),
        recentre=False,
    )
    assert result.flux_lower[0, 1] == pytest.approx(reference.flux_lower[0, 0], rel=0.01)
    assert result.flags_lower[0].tolist() == [0, int(SourceFlag.MASKED)]
    assert result.flags_upper[0, 0] & SourceFlag.SATURATED
    edge = measure_beams(image, err, None, [[3, 3]], [[500, 500]], [8.0], annulus=(12, 20))
    assert edge.flags_lower[0, 0] & SourceFlag.EDGE
    assert edge.flags_upper[0, 0] & SourceFlag.EDGE and np.isnan(edge.flux_upper[0, 0])
