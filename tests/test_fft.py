"""Frequency grid and FFT behaviour, on synthetic data (no /scratch needed)."""
import numpy as np
import pytest

from inertial_mode.pipeline_v2 import (calculate_fft,
                                       calculate_fft_custom_window,
                                       calculate_frequency, freq_filter)

NT, NR, NLAT, NLON = 64, 1, 8, 16
DT = 86400.0  # one day, in seconds


def test_frequency_grid_sign_and_units():
    """freq is -fftfreq in nHz: the convention is negative-prograde."""
    freq = calculate_frequency(NT, DT)
    assert freq.shape == (NT,)
    assert freq[0] == 0
    np.testing.assert_allclose(freq, -np.fft.fftfreq(NT, DT) * 1e9)
    # Nyquist magnitude
    assert np.isclose(np.abs(freq).max(), 1e9 / (2 * DT))


def test_freq_filter_selects_the_requested_band():
    freq = calculate_frequency(NT, DT)
    mask = freq_filter(freq, [-200, -100])
    assert mask.dtype == bool
    assert mask.any()
    assert freq[mask].min() >= -200
    assert freq[mask].max() <= -100


@pytest.mark.parametrize('m', [1, 2, 3])
def test_fft_recovers_a_planted_travelling_wave(m):
    """A single complex exponential exp(i(m*phi - omega*t)) gives one peak.

    A real cosine would put equal power at +m and NLON-m, so the planted
    wavenumber is only recoverable up to that reflection; using the complex
    exponential pins it exactly.
    """
    k_t = 5  # temporal bin the wave is planted in
    lon = np.linspace(0, 2 * np.pi, NLON, endpoint=False)
    t = np.arange(NT)

    phase = m * lon[None, :] - 2 * np.pi * k_t * t[:, None] / NT
    wave = np.exp(1j * phase)
    u = np.broadcast_to(wave[:, None, None, :], (NT, NR, NLAT, NLON)).copy()

    fu = calculate_fft(u, ac='none')
    power = np.abs(fu[:, 0, 0, :]) ** 2

    peak_t, peak_m = np.unravel_index(np.argmax(power), power.shape)
    assert peak_m == m
    # the peak really dominates
    assert power[peak_t, peak_m] > 0.99 * power.sum()

    # Sign convention: numpy's forward kernel is exp(-2i*pi*k*n/N) and the
    # planted signal carries exp(-2i*pi*k_t*t/NT), so the peak lands at
    # index NT-k_t. Because calculate_frequency returns *minus* fftfreq,
    # that index reads back as a positive frequency of k_t/(NT*DT).
    freq = calculate_frequency(NT, DT)
    assert peak_t == (NT - k_t) % NT
    assert np.isclose(freq[peak_t], k_t / (NT * DT) * 1e9)


@pytest.mark.parametrize('m', [1, 2, 3])
def test_real_cosine_puts_power_at_both_m_and_its_reflection(m):
    """Documents the +m / NLON-m degeneracy of a real-valued input."""
    lon = np.linspace(0, 2 * np.pi, NLON, endpoint=False)
    t = np.arange(NT)
    wave = np.cos(m * lon[None, :] - 2 * np.pi * 5 * t[:, None] / NT)
    u = np.broadcast_to(wave[:, None, None, :], (NT, NR, NLAT, NLON)).copy()

    power = np.abs(calculate_fft(u, ac='none')[:, 0, 0, :]) ** 2
    m_power = power.sum(axis=0)
    assert np.isclose(m_power[m], m_power[NLON - m])
    assert np.argmax(m_power) in (m, NLON - m)


def test_fft_ignores_nans():
    """NaNs are zero-filled rather than poisoning the whole transform."""
    u = np.random.default_rng(0).normal(size=(NT, NR, NLAT, NLON))
    u[0, 0, 0, 0] = np.nan
    fu = calculate_fft(u, ac='none')
    assert np.isfinite(fu).all()


@pytest.mark.parametrize('sym', ['+', '-'])
def test_custom_window_fft_is_finite(sym):
    u = np.random.default_rng(1).normal(size=(NT, NR, NLAT, NLON))
    fu = calculate_fft_custom_window(u, sym, 'none')
    assert np.isfinite(fu).all()
    assert fu.shape[0] == NT
