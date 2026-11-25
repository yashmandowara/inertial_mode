"""Legendre fitting, smoothing and projection on analytic inputs."""
import numpy as np
from numpy.polynomial.legendre import legval

from inertial_mode.pipeline_v2 import fit_legendre, smooth_legendre
from inertial_mode.legendre_projection import project_onto_legendre


def test_fit_legendre_recovers_a_single_planted_mode():
    """P_3(cos theta) must come back as a unit spike at l=3."""
    costhe = np.linspace(-1, 1, 200)
    target_l = 3
    coeffs_in = np.zeros(target_l + 1)
    coeffs_in[target_l] = 1.0
    ef = legval(costhe, coeffs_in)

    coeffs = fit_legendre(costhe, ef, lmax=8)
    assert np.argmax(np.abs(coeffs)) == target_l
    np.testing.assert_allclose(coeffs[target_l], 1.0, atol=1e-8)
    others = np.delete(np.abs(coeffs), target_l)
    assert others.max() < 1e-8


def test_fit_legendre_handles_complex_eigenfunctions():
    costhe = np.linspace(-1, 1, 120)
    coeffs_in = np.zeros(5, dtype=complex)
    coeffs_in[2] = 1.0 + 2.0j
    ef = legval(costhe, coeffs_in)
    coeffs = fit_legendre(costhe, ef, lmax=6)
    np.testing.assert_allclose(coeffs[2], 1.0 + 2.0j, atol=1e-8)


def test_smooth_legendre_truncates_above_the_cutoff():
    costhe = np.linspace(-1, 1, 200)
    coeffs = np.zeros(11)
    coeffs[2] = 1.0     # kept
    coeffs[9] = 1.0     # dropped by a cutoff of 5
    smoothed = smooth_legendre(costhe, coeffs, cutoff=5)

    expected = legval(costhe, [0, 0, 1.0])
    np.testing.assert_allclose(smoothed, expected, atol=1e-8)


def test_project_onto_legendre_runs_and_conserves_shape():
    """Smoke test of the full projection routine on a smooth synthetic mode."""
    lats = np.linspace(-80, 80, 65)
    theta = np.deg2rad(90 - lats)
    uphi = np.sin(2 * theta) + 0j
    uthe = np.cos(2 * theta) + 0j

    out = project_onto_legendre(uphi, uthe, lats, symmetryuphi='-',
                                percentile=0.95, num_samples=50)
    up_sm, ut_sm = out[0], out[1]
    assert up_sm.shape == uphi.shape
    assert ut_sm.shape == uthe.shape
    assert np.isfinite(up_sm).all()
    assert np.isfinite(ut_sm).all()
