import numpy as np
import pytest

from robo43.polarimetry import (
    SourceFlag,
    best_aperture,
    fit_half_wave,
    fit_quarter_wave,
    polarization,
)

Q, U, V = 0.03, -0.02, 0.015
POSITION_SETS = [list(range(16)), list(range(8)), [0, 1, 2, 3, 8, 9, 10, 11]]


def beams(positions, *, q=Q, u=U, v=0.0, k=1.0, quarter=False, flux=1e6, rng=None):
    psi = 22.5 * np.asarray(positions, float)
    r = np.radians(psi)
    if quarter:
        c, s = np.cos(2 * r), np.sin(2 * r)
        m = q * c**2 + u * s * c - v * s
    else:
        m = q * np.cos(4 * r) + u * np.sin(4 * r)
    f_e = 0.5 * flux * (1 + m) * k
    f_o = 0.5 * flux * (1 - m)
    err_e, err_o = np.sqrt(f_e), np.sqrt(f_o)
    if rng is not None:
        f_e = rng.normal(f_e, err_e)
        f_o = rng.normal(f_o, err_o)
    return psi, f_e, f_o, err_e, err_o


@pytest.mark.parametrize("positions", POSITION_SETS)
def test_half_wave_recovery(positions):
    fit = fit_half_wave(*beams(positions, k=0.9, rng=np.random.default_rng(1)))
    assert abs(fit.q - Q) < 3 * fit.sigma_photon
    assert abs(fit.u - U) < 3 * fit.sigma_photon
    assert fit.k == pytest.approx(0.9, abs=3e-3)
    assert fit.v is None and fit.sigma_v is None
    assert fit.n_pos == len(positions) and fit.n_cycles == len(positions) // 4
    assert fit.converged and not fit.ill_conditioned
    assert not fit.flags & (SourceFlag.INCOMPLETE_CYCLE | SourceFlag.POOR_FIT)


def test_photon_sigma_matches_scatter():
    rng = np.random.default_rng(2)
    fits = [fit_half_wave(*beams(range(16), flux=1e5, rng=rng)) for _ in range(400)]
    q = np.array([f.q for f in fits])
    assert np.std(q) == pytest.approx(np.mean([f.sigma_photon for f in fits]), rel=0.15)
    assert np.mean([f.sigma_q for f in fits]) == pytest.approx(np.std(q), rel=0.2)


def test_incomplete_cycle_solves_k_jointly():
    fit = fit_half_wave(*beams([0, 1, 2], k=0.9))
    assert fit.n_cycles == 0 and fit.converged
    assert fit.flags & SourceFlag.INCOMPLETE_CYCLE
    assert (fit.q, fit.u, fit.k) == pytest.approx((Q, U, 0.9), abs=1e-5)
    # three positions and three unknowns: no residual, so the errors are the photon ones
    assert np.isnan(fit.sigma_fit) and fit.sigma_q > 0.5 * fit.sigma_photon


def test_transparency_does_not_bias_k():
    psi, f_e, f_o, err_e, err_o = beams(range(16), k=0.9)
    t = np.linspace(1.0, 0.4, 16)
    fit = fit_half_wave(psi, f_e * t, f_o * t, err_e, err_o)
    assert (fit.q, fit.u, fit.k) == pytest.approx((Q, U, 0.9), abs=1e-5)


def test_degenerate_and_bad_input_give_nan():
    assert np.isnan(fit_half_wave(*beams([0, 1])).q)
    assert np.isnan(fit_half_wave(*beams([0, 2, 4, 6])).q)  # sin(4 psi) is always zero
    psi, f_e, f_o, err_e, err_o = beams(range(8))
    f_e[3] = np.nan
    fit = fit_half_wave(psi, f_e, f_o, err_e, err_o)
    assert fit.n_pos == 7 and np.isnan(fit.z[3]) and fit.q == pytest.approx(Q, abs=1e-5)


def test_poor_fit_flag():
    psi, f_e, f_o, err_e, err_o = beams(range(16), rng=np.random.default_rng(3))
    f_e = f_e * (1 + 0.02 * np.random.default_rng(4).normal(size=16))
    assert fit_half_wave(psi, f_e, f_o, err_e, err_o).flags & SourceFlag.POOR_FIT


@pytest.mark.parametrize("positions", [list(range(16)), list(range(8))])
def test_quarter_wave_noiseless_recovers_k_iteratively(positions):
    fit = fit_quarter_wave(*beams(positions, v=V, k=0.9, quarter=True))
    assert fit.converged and fit.n_iter >= 1 and not fit.ill_conditioned
    assert (fit.q, fit.u, fit.v) == pytest.approx((Q, U, V), abs=1e-5)
    assert fit.k == pytest.approx(0.9, rel=1e-5)


def test_quarter_wave_noisy_and_large_q():
    fit = fit_quarter_wave(
        *beams(range(16), v=V, k=1.1, quarter=True, rng=np.random.default_rng(5))
    )
    for value, sigma, truth in ((fit.q, fit.sigma_q, Q), (fit.u, fit.sigma_u, U),
                                (fit.v, fit.sigma_v, V)):
        assert abs(value - truth) < 4 * sigma
    strong = fit_quarter_wave(*beams(range(16), q=0.8, u=0.1, v=0.3, k=0.9, quarter=True))
    assert strong.converged and strong.q == pytest.approx(0.8, abs=1e-4)


def test_quarter_wave_poor_position_set_is_flagged():
    fit = fit_quarter_wave(*beams([0, 1, 2, 3, 8, 9, 10, 11], v=V, quarter=True))
    assert fit.ill_conditioned


def test_polarization_debias_theta_and_sign():
    pol = polarization(0.03, 0.04, 0.01)
    assert pol.p == pytest.approx(0.05)
    assert pol.p_debiased == pytest.approx(np.sqrt(0.05**2 - 0.01**2))
    assert pol.theta_deg == pytest.approx(26.565, abs=1e-3)
    assert pol.sigma_theta == pytest.approx(28.65 * 0.2)
    assert polarization(0.03, 0.04, 0.01, sign=-1).theta_deg == pytest.approx(153.435, abs=1e-3)
    assert polarization(0.03, 0.04, 0.01, theta0_deg=170).theta_deg == pytest.approx(
        16.565, abs=1e-3
    )
    assert polarization(0.04, 0.05, 0.01, q_inst=0.01, u_inst=0.01).p == pytest.approx(0.05)


def test_polarization_below_noise_and_arrays():
    pol = polarization(np.array([0.001, 0.03, np.nan]), np.array([0.0, 0.0, 0.0]), 0.01)
    assert pol.p_debiased[0] == 0.0 and pol.sigma_theta[0] == pytest.approx(51.96)
    assert pol.p_debiased[1] > 0 and pol.theta_deg[1] == 0.0
    assert np.isnan(pol.p_debiased[2])
    with pytest.raises(ValueError, match="sign"):
        polarization(0.1, 0.1, 0.01, sign=0)


def test_best_aperture():
    assert best_aperture([0.3, np.nan, 0.1, 0.2]) == 2
    assert best_aperture([np.nan, np.nan]) == -1
    np.testing.assert_array_equal(best_aperture([[2.0, 1.0], [np.nan, np.nan]]), [1, -1])
