# %%
import numpy as np
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats, fft_omega,
                                       read_flowmaps)
import matplotlib.pyplot as plt
from astropy.io import fits
from inertial_mode.config import MAIN_FOLDER_fd05
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 100
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
t_sec = t*365.25*24*3600
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)
window_carr = np.where(~np.isfinite(up), np.nan, 1.)

up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up = fits.getdata(f'{MAIN_FOLDER_fd05}/BBux_stony_intp.fits')
ut = -fits.getdata(f'{MAIN_FOLDER_fd05}/BBuy_stony_intp.fits')
lon_stony = np.load(f'{MAIN_FOLDER_fd05}/metadata.npz')['loncm']
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
u_factor1 = 2e-9 *dtt/nt
window_stony = np.where(~np.isfinite(up), np.nan, 1.)

# %%
m = 1
nu_carr_real = 90
nu_imag = 1e-3
A = 2

# carrington synthetic
nu_carr = nu_carr_real-1j*nu_imag  # frequency and azimuthal wavenumber
up_carr = (np.exp(1j*(m*np.deg2rad(lon)[None,None,:]-2*np.pi*nu_carr*1e-9*t_sec[:,None,None])).real * np.nan_to_num(abs(lat)/lat)[None,:,None])[:,None,:,:]*A
# up_carr += np.random.normal(0,20,size=up_carr.shape)  # Adding noise for demonstration
up_carr_window = up_carr * window_carr
ut_carr = (np.exp(1j*(m*np.deg2rad(lon)[None,None,:]-2*np.pi*nu_carr*1e-9*t_sec[:,None,None])).real * np.ones_like(lat)[None,:,None])[:,None,:,:]*A
# ut_carr += np.random.normal(0,20,size=ut_carr.shape)  # Adding noise for demonstration
ut_carr_window = ut_carr * window_carr

# stonyhurst synthetic
nu_stony = nu_carr.real+m*(456-31.7)-1j*nu_imag  # frequency and azimuthal wavenumber
up_stony = (np.exp(1j*(m*np.deg2rad(lon_stony)[None,None,:]-2*np.pi*nu_stony*1e-9*t_sec[:,None,None])).real * np.nan_to_num(abs(lat)/lat)[None,:,None])[:,None,:,:]*A
# up_stony += np.random.normal(0,20,size=up_stony.shape)  # Adding noise for demonstration
up_stony_window = up_stony * window_stony
ut_stony = (np.exp(1j*(m*np.deg2rad(lon_stony)[None,None,:]-2*np.pi*nu_stony*1e-9*t_sec[:,None,None])).real * np.ones_like(lat)[None,:,None])[:,None,:,:]*A
# ut_stony += np.random.normal(0,20,size=ut_stony.shape)  # Adding noise for demonstration
ut_stony_window = ut_stony * window_stony

# %%
# FT and Reynolds stress calculation
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
dfreq = abs(freq[0]-freq[1])
fup_carr_window = calculate_fft_custom_window(up_carr_window, 'none', 'old')
fut_carr_window = calculate_fft_custom_window(ut_carr_window, 'none', 'old')
fup_carr = calculate_fft_custom_window(up_carr, 'none', 'old')
fut_carr = calculate_fft_custom_window(ut_carr, 'none', 'old')

fup_stony_window = fft_omega(up_stony_window, 'none')
fut_stony_window = fft_omega(ut_stony_window, 'none')
fup_stony = fft_omega(up_stony, 'none')
fut_stony = fft_omega(ut_stony, 'none')

# %%
lat_f = (abs(lat)>=60) & (abs(lat)<=75)
plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fup_carr_window[:,r_idx,lat_f,m])**2, axis=1), axes=0) * u_factor, 'b--', label='Carrington+window')
plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fup_carr[:,r_idx,lat_f,m])**2, axis=1), axes=0) * u_factor, 'b.-', label='Carrington')

plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fup_stony_window[:,r_idx,lat_f,:])**2, axis=(1,2)), axes=0) * u_factor1, 'g--', label='Stonyhurst+window')
plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fup_stony[:,r_idx,lat_f,:])**2, axis=(1,2)), axes=0) * u_factor1, 'g.-', label='Stonyhurst')

# plt.xlim(-80+nu.real,80+nu.real)
# plt.xlim(-300,1000)
plt.title(f'Power, $\\lambda\\in$ [{min(abs(lat[lat_f]))}-{max(abs(lat[lat_f]))}]$^\\circ$, m={m}')
plt.legend()
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power')
plt.show()

# %%
rs_carr = (np.conjugate(fup_carr)*fut_carr).real * u_factor
rs_stony = (np.conjugate(fup_stony)*fut_stony).real * u_factor1
rs_carr_window = (np.conjugate(fup_carr_window)*fut_carr_window).real * u_factor
rs_stony_window = (np.conjugate(fup_stony_window)*fut_stony_window).real * u_factor1

# %%
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(rs_carr_window[:,r_idx,:,m], axes=0).T, cmap='bwr')
plt.colorbar(label='Reynolds stress (m$^2$/s$^2$/nHz)')
plt.xlim(-480+nu_carr.real,480+nu_carr.real)
plt.ylim(-90,90)
plt.title(f'Reynolds stress, Carrington+window, m={m}')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude ($^\\circ$)')
plt.show()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(rs_carr[:,r_idx,:,m], axes=0).T, cmap='bwr')
plt.colorbar(label='Reynolds stress (m$^2$/s$^2$/nHz)')
plt.xlim(-480+nu_carr.real,480+nu_carr.real)
plt.ylim(-90,90)
plt.title(f'Reynolds stress, Carrington, m={m}')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude ($^\\circ$)')
plt.show()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(np.nanmean(rs_stony_window[:,r_idx], axis=-1), axes=0).T, cmap='bwr')
plt.colorbar(label='Reynolds stress (m$^2$/s$^2$/nHz)')
plt.xlim(-480+nu_stony.real,480+nu_stony.real)
plt.ylim(-90,90)
plt.title(f'Reynolds stress, Stonyhurst+window, m={m}')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude ($^\\circ$)')
plt.show()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(np.nanmean(rs_stony[:,r_idx], axis=-1), axes=0).T, cmap='bwr')
plt.colorbar(label='Reynolds stress (m$^2$/s$^2$/nHz)')
plt.xlim(-480+nu_stony.real,480+nu_stony.real)
plt.ylim(-90,90)
plt.title(f'Reynolds stress, Stonyhurst, m={m}')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude ($^\\circ$)')
plt.show()

# %%
plt.plot(lat, rs_carr_window[:,r_idx,:,m].sum(axis=0) *dfreq, 'b--', label='Carrington+window')
plt.plot(lat, rs_carr[:,r_idx,:,m].sum(axis=0) *dfreq, 'b.-', label='Carrington')
plt.plot(lat, np.nanmean(rs_stony_window[(freq>50),r_idx], axis=-1).sum(axis=0) *dfreq, 'g--', label='Stonyhurst+window')
plt.plot(lat, np.nanmean(rs_stony[(freq>50),r_idx], axis=-1).sum(axis=0) *dfreq, 'g.-', label='Stonyhurst')
plt.title(f'Reynolds stress integrated over frequency, m={m}')
plt.xlabel('Latitude ($^\\circ$)')
plt.ylabel('Reynolds stress (m$^2$/s$^2$)')
plt.legend()
plt.ylim(-10,10)
plt.show()

# %%
rs_carr_window[:,r_idx,:,m].sum(axis=0)/rs_carr[:,r_idx,:,m].sum(axis=0)

# %%
plt.plot(lat,0+ rs_carr_window[(freq<nu_carr+20) & (freq>nu_carr-20),r_idx,:,m].sum(axis=0) *dfreq, 'b--', label='Carrington+window')
plt.plot(lat,1+ rs_carr[:,r_idx,:,m].sum(axis=0) *dfreq, 'b.-', label='Carrington')
plt.plot(lat,2+ np.nanmean(rs_stony_window[(freq>50),r_idx], axis=-1).sum(axis=0) *dfreq, 'g--', label='Stonyhurst+window')
plt.plot(lat,3+ np.nanmean(rs_stony[(freq>50),r_idx], axis=-1).sum(axis=0) *dfreq, 'g.-', label='Stonyhurst')
plt.plot(lat,4+ np.nanmean(rs_stony_window[(freq<nu_stony+20) & (freq>nu_stony-20),r_idx], axis=-1).sum(axis=0) *dfreq, 'r--', label='Stony+window; +/-20nHz')
plt.title(f'Reynolds stress integrated over frequency, m={m}')
plt.xlabel('Latitude ($^\\circ$)')
plt.ylabel('Reynolds stress (m$^2$/s$^2$)')
plt.legend()
plt.ylim(-3,10)
plt.show()

# %%
plt.plot(lat, np.nanmean(rs_stony_window[(freq<nu_stony+20) & (freq>nu_stony-20),r_idx], axis=-1).sum(axis=0) *dfreq / (np.nanmean(rs_stony_window[(freq>50),r_idx], axis=-1).sum(axis=0) *dfreq))

# %%
win = 5
stony_filter_all = (freq>nu_stony-win) & (freq<nu_stony+win)
for i in range(30):
    stony_filter_all |= (freq>nu_stony+i*31.7-win) & (freq<nu_stony+i*31.7+win) | (freq>nu_stony-i*31.7-win) & (freq<nu_stony-i*31.7+win)
plt.plot(lat,0+ np.nanmean(rs_stony_window[stony_filter_all,r_idx], axis=-1).sum(axis=0) *dfreq, 'g--', label='Stonyhurst+window')
plt.plot(lat,1+ np.nanmean(rs_stony_window[stony_filter_all,r_idx], axis=-1).sum(axis=0) *dfreq, 'g.-', label='Stonyhurst+window selected')
plt.title(f'Reynolds stress integrated over frequency, m={m}')
plt.xlabel('Latitude ($^\\circ$)')
plt.ylabel('Reynolds stress (m$^2$/s$^2$)')
plt.legend()
plt.ylim(-3,10)
plt.show()

# %%
np.mean(2*2*(np.cos(m*np.deg2rad(lon)))**2)
