# %%
import numpy as np
import matplotlib.pyplot as plt
import shtns
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_spht_shtns,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)
#### vorticity analysis for Hanasoge2025
#### FT of sph harm coeffs of vorticity maps
#### NO thermal rossby modes found in both 5 and 15 deg cases

#### we look at 15deg HMI flowmaps, to look deeper into the sun
## average over 0.97-0.98 and no spherical harmonics
## one plot with all the depths

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# reading data
r_idx       = -20
# dataset     = 'hmi_rda_05_new_300'
dataset     = 'hmi_rda_15_new'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
# up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
# up, ut, r = up[:,None], ut[:, None], r[None]
# r_idx = -1
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

lmmax = 12      ### ~34 for 5deg, ~12 for 15deg
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
sh = shtns.sht(lmmax, lmmax)        ### index = sh.idx(l, m)
up_spht, ut_spht = calculate_spht_shtns(up, ut, colat, lon, lmmax)
vort_spht, div_spht = calculate_spht_shtns(vort, div, colat, lon, lmmax)
ftemp_up = np.fft.fft(up_spht[:,r_idx], axis=0)
ftemp_ut = np.fft.fft(ut_spht[:,r_idx], axis=0)
ftemp_vort = np.fft.fft(vort_spht[:,r_idx], axis=0)
ftemp_div = np.fft.fft(div_spht[:,r_idx], axis=0)

# symmetry and f transform
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

ac_type = 'old'
fup = calculate_fft_custom_window(up, 'none', ac_type)
fut = calculate_fft_custom_window(ut, 'none', ac_type)
fvort = calculate_fft_custom_window(vort, 'none', ac_type)
fdiv = calculate_fft_custom_window(div, 'none', ac_type)
fup_sh = np.fft.fftshift(fup, axes=0)
fut_sh = np.fft.fftshift(fut, axes=0)
fvort_sh = np.fft.fftshift(fvort, axes=0)
fdiv_sh = np.fft.fftshift(fdiv, axes=0)

# %%
# plt.figure(figsize=(6,5))
# plt.xlim(-400,400)
# plt.title('vort l=m+7')
# for j in range(20):
#     plt.plot(freq_sh, abs(np.fft.fftshift(ftemp_vort[:,sh.idx(j+7,j)]))**2, label=f'{j+7},{j}')

# %%
fvort_sh_antisym = 0.5*(fvort_sh - fvort_sh[:,:,::-1])
fdiv_sh_antisym = 0.5*(fdiv_sh - fdiv_sh[:,:,::-1])
fvort_sh_sym = 0.5*(fvort_sh + fvort_sh[:,:,::-1])
fdiv_sh_sym = 0.5*(fdiv_sh + fdiv_sh[:,:,::-1])

# %%
fvort_sh_antisym.shape

# %%
plt.figure(figsize=(10,7))
arr=[]
M = 24
# diff = 3
# for j in m_arr:
#     arr.append(abs(np.fft.fftshift(ftemp_vort[:,sh.idx(j+diff,j)]))**2)
# # plt.pcolormesh(m_arr, freq_sh, np.array(arr).T, shading='auto', rasterized=True, cmap='Greys', vmin=0, vmax=1e-9)
# plt.pcolormesh(m_arr, freq_sh, np.log10(np.array(arr).T), shading='auto', rasterized=True, cmap='Greys', vmin=-12, vmax=-9)

r_range = r<=0.98
# lat_range = (abs(lat)<=45) & (abs(lat)>15)
lat_range = abs(lat)<=30
plt.pcolormesh(np.arange(M), freq_sh, np.mean(abs(fvort_sh_sym[:,r_range,:,:M][:,:,lat_range])**2, axis=(1,2)), shading='auto', rasterized=True, cmap='Greys', vmin=0, vmax=1e-10)
plt.colorbar(label='power (s$^{-2}$nHz$^{-1}$)')
plt.ylim(-400,400)
plt.xlim(0,M)
# plt.title(f'vort l=m+{diff}')
plt.title('$\\zeta$ symmetric, $r\leq 0.98, \lambda<=30$', pad=20)
plt.xlabel('m')
plt.ylabel('frequency (nHz)')

# %%
plt.figure(figsize=(10,7))
arr=[]
M = 24
# diff = 3
# for j in m_arr:
#     arr.append(abs(np.fft.fftshift(ftemp_vort[:,sh.idx(j+diff,j)]))**2)
# # plt.pcolormesh(m_arr, freq_sh, np.array(arr).T, shading='auto', rasterized=True, cmap='Greys', vmin=0, vmax=1e-9)
# plt.pcolormesh(m_arr, freq_sh, np.log10(np.array(arr).T), shading='auto', rasterized=True, cmap='Greys', vmin=-12, vmax=-9)

r_range = (r<=0.99) & (r>0.98)
lat_range = (abs(lat)<=45) & (abs(lat)>15)
plt.pcolormesh(np.arange(M), freq_sh, np.mean(abs(fvort_sh_antisym[:,r_range,:,:M][:,:,lat_range])**2, axis=(1,2)), shading='auto', rasterized=True, cmap='Greys', vmin=0, vmax=1e-10)
plt.colorbar(label='power (s$^{-2}$nHz$^{-1}$)')
plt.ylim(-400,400)
plt.xlim(0,M)
# plt.title(f'vort l=m+{diff}')
plt.title('$\\zeta$ antisymmetric, $0.98<r<=0.99, 15<\\lambda<=45$', pad=20)
plt.xlabel('m')
plt.ylabel('frequency (nHz)')

# %%
import numpy as np
import matplotlib.pyplot as plt
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)
#### vorticity analysis for Hanasoge2025
#### FT of sph harm coeffs of vorticity maps
#### NO thermal rossby modes found in both 5 and 15 deg cases

#### we look at 15deg HMI flowmaps, to look deeper into the sun
## average over 0.97-0.98 and no spherical harmonics
## one plot with all the depths

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
r_idx = -1
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

lmmax = 30      ### ~34 for 5deg, ~12 for 15deg
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)

ac_type = 'old'
fvort = calculate_fft_custom_window(vort, 'none', ac_type)
fvort_sh = np.fft.fftshift(fvort, axes=0)
# symmetry and f transform
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
fvort_sh_antisym = 0.5*(fvort_sh - fvort_sh[:,:,::-1])
fvort_sh_sym = 0.5*(fvort_sh + fvort_sh[:,:,::-1])

# %%
lat_val = (abs(lat) <= 72.5) & (abs(lat)>60) ### use 80 or 72.5 here, or specify your custom latitude range
plt.plot(freq_sh, np.nanmean(abs(fvort_sh_sym[:,-1,lat_val,1])**2, axis=-1)*u_factor, label='m=1 symmetric')
plt.plot(freq_sh, np.nanmean(abs(fvort_sh_antisym[:,-1,lat_val,2])**2, axis=-1)*u_factor, label='m=2 anti-symmetric')
plt.plot(freq_sh, np.nanmean(abs(fvort_sh_sym[:,-1,lat_val,3])**2, axis=-1)*u_factor, label='m=3 symmetric')
plt.ylim(0, 1e-15)
plt.xlim(-400,0)
plt.legend()
