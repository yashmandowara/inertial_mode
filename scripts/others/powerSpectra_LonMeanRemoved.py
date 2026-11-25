# %%
import numpy as np
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats, read_flowmaps)
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%
dataset = 'hmi_rda_05_new_300'
r_idx       = -1 # index of the radius to use
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape

# %%
syn_factor = 1
up_syn = np.nanmean(up[:(nt//syn_factor)*syn_factor].reshape(nt//syn_factor, syn_factor, nr, nlat, nlon), axis=1)
ut_syn = np.nanmean(ut[:(nt//syn_factor)*syn_factor].reshape(nt//syn_factor, syn_factor, nr, nlat, nlon), axis=1)
t_syn = np.nanmean(t[:(nt//syn_factor)*syn_factor].reshape(nt//syn_factor, syn_factor), axis=1)
nt_new = len(t_syn)
dtt_new = dtt * syn_factor
up_syn = up_syn - np.nanmean(up_syn, axis=(1,3), keepdims=True)
ut_syn = ut_syn - np.nanmean(ut_syn, axis=(1,3), keepdims=True)
u_factor = 2e-9 * dtt_new / (nt_new * nlon * nlon)

# %%
fup = calculate_fft_custom_window(up_syn, 'none', 'old')
fut = calculate_fft_custom_window(ut_syn, 'none', 'old')
freq = calculate_frequency(nt_new, dtt_new)
freq_sh = np.fft.fftshift(freq)
fup_sh = np.fft.fftshift(fup, axes=0)
fut_sh = np.fft.fftshift(fut, axes=0)

# %%
lat_foc = abs(lat) <= 30.
plt.pcolormesh(np.arange(20), freq_sh, np.nanmean(abs(fut_sh[:,0,lat_foc,:20])**2, axis=1) * u_factor, shading='auto', cmap='Greys', vmin=0, vmax=0.08)
plt.colorbar(label=r'Power (m$^2$s$^{-2}$nHz$^{-1}$)')
plt.xlabel('Azimuthal order $m$')
plt.ylabel('Frequency (nHz)')
plt.title('Power spectrum of $u_\\theta$ for $|\\theta| \\leq 30^\\circ$')
plt.xlim(-0.5, 19.5)
plt.ylim(-400,400)
plt.show()

# %%
lat_foc = (abs(lat) <= 75.) & (abs(lat) >= 60.)
plt.pcolormesh(np.arange(20), freq_sh, np.nanmean(abs(fup_sh[:,0,lat_foc,:20])**2, axis=1) * u_factor, shading='auto', cmap='Greys', vmin=0, vmax=0.2)
plt.colorbar(label=r'Power (m$^2$s$^{-2}$nHz$^{-1}$)')
plt.xlabel('Azimuthal order $m$')
plt.ylabel('Frequency (nHz)')
plt.title('Power spectrum of $u_\\phi$ for HL')
plt.xlim(-0.5, 19.5)
plt.ylim(-400,400)
plt.show()
