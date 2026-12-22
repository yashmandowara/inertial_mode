"""Plotting/smoothing helpers and the binning module."""
import numpy as np

from inertial_mode.binning import (bin_1d, bin_1d_freq, bin_2d, bin_spectrum,
                                   interpolate_to_new_grid)
from inertial_mode.plotting_helpers import (gaussian_filter_nan,
                                            MaxTwoDecimalAutoLocator)


# --- gaussian_filter_nan -----------------------------------------------------

def test_gaussian_filter_nan_does_not_mutate_its_input():
    """Regression: it used to do `data[isnan] = 0` on the caller's array,
    silently destroying their NaNs."""
    data = np.array([[1.0, np.nan, 3.0],
                     [4.0, 5.0, 6.0]])
    before = data.copy()
    gaussian_filter_nan(data, sigma=1, axes=(0, 1))
    np.testing.assert_array_equal(np.isnan(data), np.isnan(before))
    np.testing.assert_allclose(data[~np.isnan(data)], before[~np.isnan(before)])


def test_gaussian_filter_nan_smooths_and_fills_isolated_gaps():
    """An isolated NaN is filled from its neighbours -- the whole point of the
    NaN-aware normalisation. Only points with no finite neighbour stay NaN."""
    data = np.zeros((9, 9))
    data[4, 4] = 1.0
    data[0, 0] = np.nan
    out = gaussian_filter_nan(data, sigma=1, axes=(0, 1))
    assert np.isfinite(out[0, 0])   # gap filled, not propagated
    assert out[4, 4] < 1.0          # the spike was spread
    assert out[4, 5] > 0.0          # ...onto its neighbours
    assert np.isfinite(out).all()


def test_gaussian_filter_nan_returns_nan_where_nothing_is_in_range():
    """A column of NaNs wider than the kernel has no finite support, so it
    comes back NaN rather than as a fabricated zero."""
    data = np.ones((5, 40))
    data[:, 10:30] = np.nan
    out = gaussian_filter_nan(data, sigma=1, axes=(0, 1))
    assert np.isnan(out[:, 20]).all()   # deep inside the gap
    assert np.isfinite(out[:, 0]).all()


def test_gaussian_filter_nan_all_nan_input_stays_all_nan():
    data = np.full((6, 6), np.nan)
    out = gaussian_filter_nan(data, sigma=1, axes=(0, 1))
    assert np.isnan(out).all()


def test_gaussian_filter_nan_on_a_constant_field_is_the_constant():
    data = np.full((8, 8), 3.0)
    data[0, 0] = np.nan
    out = gaussian_filter_nan(data, sigma=1, axes=(0, 1))
    np.testing.assert_allclose(out[~np.isnan(out)], 3.0)


# --- MaxTwoDecimalAutoLocator ------------------------------------------------

def test_locator_never_emits_more_than_two_decimals():
    loc = MaxTwoDecimalAutoLocator()
    for vmin, vmax in [(0, 1), (0, 0.05), (-3.7, 2.4), (0, 1000), (-0.02, 0.02)]:
        for tick in loc.tick_values(vmin, vmax):
            assert np.isclose(tick, round(tick, 2)), f'{tick} on [{vmin},{vmax}]'


def test_locator_ticks_stay_inside_the_view():
    loc = MaxTwoDecimalAutoLocator()
    ticks = loc.tick_values(-1.0, 1.0)
    assert (ticks >= -1.0).all() and (ticks <= 1.0).all()


# --- binning -----------------------------------------------------------------

def test_bin_1d_averages_groups_of_three():
    lat = np.array([-3., -2., -1., 0., 1., 2.])
    lat_val = np.ones(6, dtype=bool)
    v = np.array([1., 2., 3., 10., 20., 30.])
    binned, lat_bin = bin_1d(v, lat, lat_val)
    np.testing.assert_allclose(binned, [2.0, 20.0])
    np.testing.assert_allclose(lat_bin, [-2.0, 1.0])


def test_bin_1d_ignores_nans_within_a_bin():
    lat = np.arange(-1., 2.)
    v = np.array([1.0, np.nan, 3.0])
    binned, _ = bin_1d(v, lat, np.ones(3, dtype=bool))
    np.testing.assert_allclose(binned, [2.0])


def test_bin_1d_freq_averages_groups_of_bin_f():
    freq = np.arange(6.0)
    v = np.arange(12.0).reshape(6, 2)
    v_bin, freq_bin = bin_1d_freq(v, freq, 2)
    np.testing.assert_allclose(freq_bin, [0.5, 2.5, 4.5])
    np.testing.assert_allclose(v_bin, [[1., 2.], [5., 6.], [9., 10.]])


def test_bin_spectrum_sorts_and_starts_a_bin_at_zero():
    freq = -np.fft.fftfreq(10, d=0.1)            # FFT order, as calculate_frequency
    P = np.stack([freq, 2 * freq], axis=1)       # (nfreq, 2), P[:, 0] = freq
    fb, Pb = bin_spectrum(freq, P, 2)
    assert np.all(np.diff(fb) > 0)
    assert 0 in np.round(fb - 0.5, 12)           # a bin [0, 1] -> centre 0.5
    np.testing.assert_allclose(Pb[:, 0], fb)
    np.testing.assert_allclose(Pb[:, 1], 2 * fb)


def test_bin_2d_bins_both_axes():
    lat = np.arange(-3., 3.)             # 6 -> 2 latitude bins
    freq = np.arange(4.0)                # 4 -> 2 frequency bins at bin_f=2
    v = np.ones((4, 6))
    v_bin, lat_bin, freq_bin = bin_2d(v, lat, np.ones(6, dtype=bool), freq, 2)
    assert v_bin.shape == (len(freq_bin), len(lat_bin)) == (2, 2)
    np.testing.assert_allclose(v_bin, 1.0)


def test_interpolate_to_new_grid_reproduces_a_linear_ramp():
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 2, 6)
    arr = x[:, None] + y[None, :]
    x_new = np.array([0.25, 0.75])
    y_new = np.array([0.5, 1.5])
    out = interpolate_to_new_grid(arr, x, y, x_new, y_new)
    np.testing.assert_allclose(out, x_new[:, None] + y_new[None, :], atol=1e-12)


def test_interpolate_to_new_grid_fills_outside_with_zero():
    x = y = np.linspace(0, 1, 4)
    arr = np.ones((4, 4))
    out = interpolate_to_new_grid(arr, x, y, np.array([5.0]), np.array([5.0]))
    np.testing.assert_allclose(out, 0.0)
