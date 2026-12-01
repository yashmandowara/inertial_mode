# %%
from inertial_mode.pipeline_v2 import (calculate_fft, expand_grid_all_lats,
                                       read_flowmaps)
import matplotlib.pyplot as plt
import numpy as np

# %%
dataset = 'gong_rda_15_new'
m = 15
ux, uy, lat, lon, r, t, dt = read_flowmaps(dataset)
ux = expand_grid_all_lats(ux, lat)[0]
uy, lat, colat = expand_grid_all_lats(uy, lat)
nt, nr, nlat, nlon = ux.shape
u_factor = 2e-9 * dt/ (nt * nlon * nlon)

fuy = calculate_fft(uy)
fuy_sh = np.fft.fftshift(fuy, axes=0)
freq = -np.fft.fftfreq(nt, dt) * 1e9
freq_sh = np.fft.fftshift(freq)

# %%
plt.figure()
plt.pcolormesh(freq_sh, r[r>=0.97], np.mean(abs(fuy_sh[...,abs(lat)<=30,m][:,r>=0.97])**2, axis=-1).T * u_factor, cmap='Greys', vmin=0, vmax=0.05)
plt.ylabel('r/R')
plt.title(r'gong rda 15deg, 2000-2023, uy power [$m^2s^{-2}nHz^{-1}$], m = 15, $|\lambda|<30$')
plt.xlabel('Frequency [nHz]')
plt.xlim(-350, 0)
plt.colorbar()

# %%
tm = t>2010.4
ux, uy, t = ux[tm], uy[tm], t[tm]
nt, nr, nlat, nlon = ux.shape
u_factor = 2e-9 * dt/ (nt * nlon * nlon)

fuy = calculate_fft(uy)
fuy_sh = np.fft.fftshift(fuy, axes=0)
freq = -np.fft.fftfreq(nt, dt) * 1e9
freq_sh = np.fft.fftshift(freq)

# %%
plt.figure()
plt.pcolormesh(freq_sh, r[r>=0.97], np.mean(abs(fuy_sh[...,abs(lat)<=30,m][:,r>=0.97])**2, axis=-1).T * u_factor, cmap='Greys', vmin=0, vmax=0.025)
plt.ylabel('r/R')
plt.title(r'gong rda 15deg, 2010-2023, uy power [$m^2s^{-2}nHz^{-1}$], m = 15, $|\lambda|<30$')
plt.xlabel('Frequency [nHz]')
plt.xlim(-350, 0)
plt.colorbar()
