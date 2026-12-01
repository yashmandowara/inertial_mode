"""Binning and regridding helpers shared by the Reynolds-stress scripts.

These were previously copy-pasted (byte-identically) into
``reynolds_stress_direct_fourier_1d*.py`` and ``vorticity_divergence_power_spectra.py``.
The latitude binning is hard-wired to groups of 3 grid points, matching the
5-degree ring-diagram latitude spacing those scripts use.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

__all__ = ['bin_1d', 'bin_2d', 'bin_1d_freq', 'interpolate_to_new_grid']


def bin_1d(v1d, lat, lat_val):
    """Bin a latitude profile by 3 grid points.

    Parameters
    ----------
    v1d : 1D numpy.array
        values on the latitude grid, already restricted to ``lat_val``
    lat : 1D numpy.array
        full latitude grid in degrees
    lat_val : 1D numpy.array, bool
        mask selecting the valid latitudes

    Returns
    -------
    v1d_binned : 1D numpy.array
    lat_bin : 1D numpy.array
        bin-centre latitudes in degrees
    """
    lat_bin = np.reshape(lat[lat_val], (-1, 3)).mean(axis=1)
    v1d_binned = np.zeros_like(lat_bin)
    for i in range(len(v1d_binned)):
        v1d_binned[i] = np.nanmean(v1d[3*i:3*i+3])
    return v1d_binned, lat_bin


def bin_2d(v, lat, lat_val, freq, bin_f):
    """Bin a (frequency, latitude) array by 3 in latitude and ``bin_f`` in frequency.

    Returns
    -------
    v_bin : 2D numpy.array, shape (n_freq_bins, n_lat_bins)
    lat_bin : 1D numpy.array
    freq_bin : 1D numpy.array
    """
    lat = lat[lat_val]
    v = v[:, lat_val]
    nf = len(freq)
    lat_bin = np.reshape(lat, (-1, 3)).mean(axis=1)
    freq_bin = np.reshape(freq[:bin_f*(nf//bin_f)], (-1, bin_f)).mean(axis=1)

    v_bin_lat = np.zeros((v.shape[0], len(lat_bin)))
    for i in range(len(lat_bin)):
        v_bin_lat[:, i] = np.nanmean(v[:, 3*i:3*i+3], axis=1)

    v_bin = np.zeros((len(freq_bin), len(lat_bin)))
    for i in range(len(freq_bin)):
        v_bin[i] = np.nanmean(v_bin_lat[bin_f*i:bin_f*(i+1)], axis=0)

    return v_bin, lat_bin, freq_bin


def bin_1d_freq(v, freq, bin_f):
    """Bin a (frequency, latitude) array by ``bin_f`` in frequency only.

    Previously named ``bin__1d`` in the scripts.

    Returns
    -------
    v_bin : 2D numpy.array
    freq_bin : 1D numpy.array
    """
    nf = len(freq)
    freq_bin = np.reshape(freq[:bin_f*(nf//bin_f)], (-1, bin_f)).mean(axis=1)
    v_bin = np.zeros((len(freq_bin), v.shape[1]))
    for i in range(len(freq_bin)):
        v_bin[i] = np.nanmean(v[bin_f*i:bin_f*(i+1)], axis=0)
    return v_bin, freq_bin


def interpolate_to_new_grid(arr, x, y, x_new, y_new):
    """Bilinearly resample ``arr`` from the (x, y) grid onto (x_new, y_new).

    Points outside the original grid are filled with 0.
    """
    interpolator = RegularGridInterpolator((x, y), arr, bounds_error=False, fill_value=0)
    X_new, Y_new = np.meshgrid(x_new, y_new, indexing='ij')
    points = np.stack([X_new.ravel(), Y_new.ravel()], axis=-1)
    arr_new = interpolator(points).reshape(len(x_new), len(y_new))
    return arr_new
