# %%

import numpy as np
from inertial_mode.config import EXT_DATA_FOLDER
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%

f_ss = pd.read_csv(f'{EXT_DATA_FOLDER}/SN_m_tot_V2.0.csv', delimiter=';', header=None)
t_ss = np.asarray(f_ss[2])
n_ss = np.asarray(f_ss[3])

# %%

# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
## r is the fraction of solar radius
## dtt is in seconds, the cadence of the data
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
lmmax = 36
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

ac_type= 'old'
DT = 3840; dt = 960

lat_eq = (abs(lat)<=15) & (abs(lat)>=0)
lat_ml = (abs(lat)<=60) & (abs(lat)>30)
lat_hl = (abs(lat)<=75) & (abs(lat)>60)

fdiv = calculate_fft_custom_window(div, 'none', ac_type)
fdiv_sh = np.fft.fftshift(fdiv, axes=0)
fvort = calculate_fft_custom_window(vort, 'none', ac_type)
fvort_sh = np.fft.fftshift(fvort, axes=0)
fut = calculate_fft_custom_window(ut, 'none', ac_type)
fut_sh = np.fft.fftshift(fut, axes=0)
fup = calculate_fft_custom_window(up, 'none', ac_type)
fup_sh = np.fft.fftshift(fup, axes=0)
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

# %%

m = 4
bin_lat  = 3
bin_freq = 4

nlat_trim = 69
lo     = 2
lat_b  = lat[lo:lo + nlat_trim].reshape(-1, bin_lat).mean(axis=1)

# trim freq so nt is divisible by bin_freq
nfreq_trim = (nt // bin_freq) * bin_freq
freq_b = freq_sh[:nfreq_trim].reshape(-1, bin_freq).mean(axis=1)

def bin_power(fsh):
    """Return binned power at mode m: shape (nlat_b, nfreq_b) for pcolormesh."""
    arr = np.abs(fsh[:nfreq_trim, r_idx, lo:lo + nlat_trim, m]**2) * u_factor
    arr = arr.reshape(nfreq_trim // bin_freq, bin_freq, nlat_trim).mean(axis=1)
    arr = arr.reshape(nfreq_trim // bin_freq, nlat_trim // bin_lat, bin_lat).mean(axis=2)
    return arr.T  # (nlat_b, nfreq_b)

# %%

fig, ax = plt.subplots(2, 2, figsize=(10, 8), sharey=True, sharex=True)
ax = ax.ravel()
mesh = ax[0].pcolormesh(freq_sh, lat, np.abs(fvort_sh[:,r_idx,:,m]**2).T * u_factor, cmap='Greys', vmin=0, vmax=1e-16, rasterized=True)
plt.colorbar(mesh, ax=ax[0], label='$P(\\zeta_r)$ [s$^{-2}$]')
mesh = ax[1].pcolormesh(freq_sh, lat, np.abs(fdiv_sh[:,r_idx,:,m]**2).T * u_factor, cmap='Greys', vmin=0, vmax=1e-16, rasterized=True)
plt.colorbar(mesh, ax=ax[1], label='$P(\\delta_h)$ [s$^{-2}$]')
mesh = ax[2].pcolormesh(freq_sh, lat, np.abs(fut_sh[:,r_idx,:,m]**2).T * u_factor, cmap='Greys', vmin=0, vmax=1e-1, rasterized=True)
plt.colorbar(mesh, ax=ax[2], label='$P(u_\\theta)$ [m$^2$s$^{-2}$]')
mesh = ax[3].pcolormesh(freq_sh, lat, np.abs(fup_sh[:,r_idx,:,m]**2).T * u_factor, cmap='Greys', vmin=0, vmax=1e-1, rasterized=True)
plt.colorbar(mesh, ax=ax[3], label='$P(u_\\phi)$ [m$^2$s$^{-2}$]')

for a in ax:
    a.axvline(-20, color='r', linestyle='--', linewidth=0.8)
    a.axvline(20, color='r', linestyle='--', linewidth=0.8)

ax[0].set_title('Vorticity')
ax[1].set_title('Divergence')
ax[2].set_title('Latitudinal velocity')
ax[3].set_title('Longitudinal velocity')
ax[2].set_xlabel('Frequency (nHz)')
ax[3].set_xlabel('Frequency (nHz)')
ax[0].set_ylabel('Latitude')
ax[2].set_ylabel('Latitude')
ax[0].set_ylim(-90, 90)
ax[0].set_xlim(-50, 50)
# %%

fig, ax = plt.subplots(2, 2, figsize=(10, 8), sharey=True, sharex=True)
ax = ax.ravel()
mesh = ax[0].pcolormesh(freq_b, lat_b, bin_power(fvort_sh), cmap='Greys', vmin=0, vmax=1e-16, rasterized=True)
plt.colorbar(mesh, ax=ax[0], label='$P(\\zeta_r)$ [s$^{-2}$]')
mesh = ax[1].pcolormesh(freq_b, lat_b, bin_power(fdiv_sh), cmap='Greys', vmin=0, vmax=1e-16, rasterized=True)
plt.colorbar(mesh, ax=ax[1], label='$P(\\delta_h)$ [s$^{-2}$]')
mesh = ax[2].pcolormesh(freq_b, lat_b, bin_power(fut_sh), cmap='Greys', vmin=0, vmax=1e-1, rasterized=True)
plt.colorbar(mesh, ax=ax[2], label='$P(u_\\theta)$ [m$^2$s$^{-2}$]')
mesh = ax[3].pcolormesh(freq_b, lat_b, bin_power(fup_sh), cmap='Greys', vmin=0, vmax=1e-1, rasterized=True)
plt.colorbar(mesh, ax=ax[3], label='$P(u_\\phi)$ [m$^2$s$^{-2}$]')

ax[0].set_title('Vorticity')
ax[1].set_title('Divergence')
ax[2].set_title('Latitudinal velocity')
ax[3].set_title('Longitudinal velocity')
ax[2].set_xlabel('Frequency (nHz)')
ax[3].set_xlabel('Frequency (nHz)')
ax[0].set_ylabel('Latitude')
ax[2].set_ylabel('Latitude')
ax[0].set_ylim(-90, 90)
ax[0].set_xlim(-50, 50)

plt.tight_layout()
# %%
