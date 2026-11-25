"""Equatorial symmetry decomposition and latitude-grid padding/trimming."""
import numpy as np

from inertial_mode.pipeline_v2 import (apply_symmetry, expand_grid_all_lats,
                                       trim_empty_lats)

NT, NR, NLAT, NLON = 4, 1, 9, 6


def _symmetric_field():
    """Even about the equator: identical in the two hemispheres."""
    prof = np.array([1., 2., 3., 4., 5., 4., 3., 2., 1.])
    return np.broadcast_to(prof[None, None, :, None], (NT, NR, NLAT, NLON)).copy()


def _antisymmetric_field():
    prof = np.array([-4., -3., -2., -1., 0., 1., 2., 3., 4.])
    return np.broadcast_to(prof[None, None, :, None], (NT, NR, NLAT, NLON)).copy()


def test_symmetric_field_survives_plus_and_vanishes_under_minus():
    u = _symmetric_field()
    np.testing.assert_allclose(apply_symmetry(u, '+'), u)
    np.testing.assert_allclose(apply_symmetry(u, '-'), 0, atol=1e-12)


def test_antisymmetric_field_survives_minus_and_vanishes_under_plus():
    u = _antisymmetric_field()
    np.testing.assert_allclose(apply_symmetry(u, '-'), u)
    np.testing.assert_allclose(apply_symmetry(u, '+'), 0, atol=1e-12)


def test_symmetry_components_sum_back_to_the_original():
    u = np.random.default_rng(3).normal(size=(NT, NR, NLAT, NLON))
    np.testing.assert_allclose(apply_symmetry(u, '+') + apply_symmetry(u, '-'), u)


def test_expand_grid_pads_to_pole_to_pole_and_trim_finds_the_data():
    """A partial latitude band is padded with NaN out to +/-90, and
    trim_empty_lats recovers exactly the originally populated rows."""
    lat = np.arange(-40, 41, 10.0)          # 9 points, 10 deg spacing
    u = np.ones((NT, NR, len(lat), NLON))

    full_u, lat_full, colat_full = expand_grid_all_lats(u, lat)

    assert lat_full[0] == 90 and lat_full[-1] == -90
    assert colat_full[0] == 0 and colat_full[-1] == 180
    assert full_u.shape[2] == len(lat_full)
    # padding is NaN, the original band is not
    assert np.isnan(full_u[:, :, 0, :]).all()
    assert np.isfinite(full_u).any()

    lat_val = trim_empty_lats(full_u)
    np.testing.assert_allclose(np.sort(lat_full[lat_val]), np.sort(lat))
