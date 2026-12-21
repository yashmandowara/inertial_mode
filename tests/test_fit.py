"""Lorentzian fits to a boxcar-smoothed spectrum (pipeline_v2.*boxcar*)."""
import numpy as np
import pytest

from inertial_mode.pipeline_v2 import (boxcar_fit_grid, boxcar_mean,
                                       calculate_frequency,
                                       compute_lorentz_boxcar_ln,
                                       compute_lorentz_ln,
                                       compute_MLE_boxcar_ln,
                                       estimate_errors_mc_boxcar,
                                       fit_MLE_boxcar, fit_MLE_params,
                                       generate_mc_realization)

DT = 6 * 3600.                       # 6 h cadence
FREQ = calculate_frequency(2000, DT)  # FFT order, ~0.96 nHz bins
DF = abs(FREQ[1] - FREQ[0])


def test_grid_is_sorted_and_padded_by_half_the_boxcar():
    lo, hi, n = -100., 50., 7
    idx = boxcar_fit_grid(FREQ, [lo, hi], n)
    f = FREQ[idx]
    assert np.all(np.diff(f) > 0)
    core = (f >= lo) & (f <= hi)
    assert core.sum() == ((FREQ >= lo) & (FREQ <= hi)).sum()
    assert np.flatnonzero(core)[0] == 3 and np.flatnonzero(core)[-1] == len(f) - 4


def test_grid_with_one_bin_is_the_fit_range():
    idx = boxcar_fit_grid(FREQ, [-100., 50.], 1)
    np.testing.assert_array_equal(np.sort(FREQ[idx]), np.sort(FREQ[(FREQ >= -100) & (FREQ <= 50)]))


@pytest.mark.parametrize('n', [0, 2, 4.5])
def test_grid_rejects_even_or_non_integer_widths(n):
    with pytest.raises(ValueError):
        boxcar_fit_grid(FREQ, [-100., 50.], n)


def test_boxcar_mean_is_centred_and_drops_the_padding():
    p = np.arange(10.)
    np.testing.assert_allclose(boxcar_mean(p, 5), np.arange(2., 8.))
    np.testing.assert_array_equal(boxcar_mean(p, 1), p)


def test_smoothed_model_is_the_mean_of_shifted_lorentzians():
    nu = np.linspace(-50, 50, 101)
    pars = (3., np.log(8.), np.log(2.), np.log(0.5))
    direct = np.mean([compute_lorentz_ln(nu + k * DF, *pars) for k in (-2, -1, 0, 1, 2)], axis=0)
    np.testing.assert_allclose(compute_lorentz_boxcar_ln(nu, *pars, 5, DF), direct)
    np.testing.assert_allclose(compute_lorentz_boxcar_ln(nu, *pars, 1, DF), compute_lorentz_ln(nu, *pars))


def test_fit_recovers_a_narrow_mode_without_broadening_gamma():
    """A mode only ~3 bins wide, smoothed over 9 bins: the smoothed model gives back
    the true gamma (a plain Lorentzian would roughly double it)."""
    v, w, a, b, n = -20., 3. * DF, 50., 1., 9
    idx = boxcar_fit_grid(FREQ, [-120., 80.], n)
    nu_pad = FREQ[idx]
    rng = np.random.default_rng(1)
    p = np.mean([generate_mc_realization(nu_pad, v, w, a, b, dof=2, rng=rng) for _ in range(200)], 0)
    h = (n - 1) // 2
    V, W, A, B = fit_MLE_boxcar(nu_pad[h:-h], boxcar_mean(p, n), n, DF)
    assert abs(V - v) < 0.2 * w
    assert abs(W / w - 1) < 0.1


def test_mc_errors_shrink_with_more_dof_and_are_finite():
    v, w, a, b, n = 0., 10., 5., 1., 5
    nu_pad = FREQ[boxcar_fit_grid(FREQ, [-80., 80.], n)]
    _, med, dn2, up2 = estimate_errors_mc_boxcar(nu_pad, n, v, w, a, b, n_mc=30, dof=2, seed=0)
    _, _, dn20, up20 = estimate_errors_mc_boxcar(nu_pad, n, v, w, a, b, n_mc=30, dof=20, seed=0)
    assert np.all(np.isfinite([dn2, up2, dn20, up20]))
    assert abs(med[0] - v) < w
    assert dn20[0] + up20[0] < dn2[0] + up2[0]


def test_fit_from_another_reasonable_start_reaches_the_same_optimum():
    """(A start far off, e.g. nu0 50 nHz from the peak, can end in a B -> 0 solution: a start
    does not confine the fit.)"""
    v, w, a, b, n = -20., 12., 20., 1., 3
    idx = boxcar_fit_grid(FREQ, [-150., 100.], n)
    rng = np.random.default_rng(2)
    p = np.mean([generate_mc_realization(FREQ[idx], v, w, a, b, dof=2, rng=rng) for _ in range(50)], 0)
    nu, ps = FREQ[idx][1:-1], boxcar_mean(p, n)
    auto = fit_MLE_boxcar(nu, ps, n, DF)
    other = fit_MLE_boxcar(nu, ps, n, DF, init=[-10., np.log(25.), np.log(10.), np.log(1.5)])
    np.testing.assert_allclose(other, auto, rtol=1e-3)


def test_loose_tolerance_stops_at_a_worse_likelihood():
    v, w, a, b, n = -20., 12., 20., 1., 3
    idx = boxcar_fit_grid(FREQ, [-150., 100.], n)
    p = generate_mc_realization(FREQ[idx], v, w, a, b, dof=2, rng=np.random.default_rng(4))
    nu, ps = FREQ[idx][1:-1], boxcar_mean(p, n)
    start = [30., np.log(40.), np.log(5.), np.log(2.)]
    nll = lambda r: compute_MLE_boxcar_ln([r[0], *np.log(r[1:])], nu, ps, n, DF)
    tight = fit_MLE_boxcar(nu, ps, n, DF, init=start, ftol=1e-14)
    loose = fit_MLE_boxcar(nu, ps, n, DF, init=start, ftol=1e-1)
    assert nll(loose) >= nll(tight)
    assert not np.allclose(loose, tight)


def test_fit_mle_params_accepts_a_start():
    nu = FREQ[(FREQ >= -150) & (FREQ <= 100)]
    p = generate_mc_realization(nu, -20., 12., 20., 1., dof=50, rng=np.random.default_rng(5))
    np.testing.assert_allclose(fit_MLE_params(nu, p), fit_MLE_params(nu, p, init=[-15., np.log(10.), np.log(15.), 0.]),
                               rtol=1e-3)
