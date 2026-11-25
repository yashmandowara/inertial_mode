# %%
# plots for paper, import packages
# plot_new_test.ipynb

import numpy as np
from inertial_mode.pipeline_v2 import (calculate_frequency,
                                       expand_grid_all_lats, fft_omega,
                                       read_flowmaps)
from inertial_mode.legendre_projection import project_onto_legendre
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator, CubicSpline
import json
plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

def interpolate_to_new_grid(arr, x, y, x_new, y_new):
    interpolator = RegularGridInterpolator((x, y), arr, bounds_error=False, fill_value=0)
    # Create meshgrid for evaluation points

    X_new, Y_new = np.meshgrid(x_new, y_new, indexing='ij')
    points = np.stack([X_new.ravel(), Y_new.ravel()], axis=-1)

    # Interpolate and reshape back to (len(x_new), len(y_new))
    arr_new = interpolator(points).reshape(len(x_new), len(y_new))
    return arr_new

def fft_omega_nosqrt(u, sym):
    """
    Calculate the Fourier transform of input quantities with a custom window.

    Parameters
    ----------
    u : ndarray
        Input data array, typically a 3D array with time as the first dimension.
    sym : str
        Symmetry type for the Fourier transform. Options are:
        - '+' for symmetric across equator
        - '-' for antisymmetric across equator
        - 'none' for no symmetry
    Returns
    -------
    fu : ndarray
        Fourier transformed data array, with the same shape as the input array."""
    if sym=='+':
        us = (np.nan_to_num(u)+np.nan_to_num(u[:,:,::-1]))/2.
    elif sym=='-':
        us = (np.nan_to_num(u)-np.nan_to_num(u[:,:,::-1]))/2.
    else:
        us = np.nan_to_num(u)
    nt = us.shape[0]
    ac = nt / np.isfinite(u).sum(axis=(0))
    ac = np.where(np.isinf(ac), np.nan, ac)
    # print(ac)
    fu = np.fft.fft(us, axis=0) * ac
    return fu

# %%
# %% [markdown]
# Inertial mode frequency in stonyhurst frame
# ------------------------------------------------
# nu_stony = nu_carr + m*(Omega_carr - Omega_yearly)
# nu_stony = nu_carr + m*(456.1 - 31.7)
# nu_stony = nu_carr + m*424.4
# m=1 => nu_stony = nu_carr + 424.4
# m=2 => nu_stony = nu_carr + 848.8
# m=3 => nu_stony = nu_carr + 1273.2

# %%
# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
lon_stony = np.load('/scratch/seismo/mandowara/HMIRDA05/metadata.npz')['loncm']

up = fits.getdata('/scratch/seismo/mandowara/HMIRDA05/BBux_stony_intp.fits')
ut = -fits.getdata('/scratch/seismo/mandowara/HMIRDA05/BBuy_stony_intp.fits')
# lon_mask = abs(lon_stony) <= 30.
# up, ut, lon_stony = up[...,lon_mask], ut[...,lon_mask], lon_stony[lon_mask]

up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 *dtt/nt
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
dfreq = abs(freq[1] - freq[0])

# %%
plt.figure(figsize=(4,3))
plt.pcolormesh(lon_stony, lat, np.nanstd(up[:,r_idx], axis=0), vmin=0, cmap='Greys')
plt.colorbar(label='Standard Deviation (m/s)')
plt.title(f'Standard Deviation of $u_\\phi$ at r={r[r_idx]:.2f}R$_\\odot$')
plt.xlabel('Carrington Longitude ($^\\circ$)')
plt.ylabel('Latitude ($^\\circ$)')
plt.ylim(-90, 90)
plt.xlim(-180, 180)
plt.show()
plt.figure(figsize=(4,3))
plt.pcolormesh(lon_stony, lat, np.nanstd(ut[:,r_idx], axis=0), vmin=0, cmap='Greys')
plt.colorbar(label='Standard Deviation (m/s)')
plt.title(f'Standard Deviation of $u_\\theta$ at r={r[r_idx]:.2f}R$_\\odot$')
plt.xlabel('Carrington Longitude ($^\\circ$)')
plt.ylabel('Latitude ($^\\circ$)')
plt.ylim(-90, 90)
plt.xlim(-180, 180)
plt.show()

# %%
plt.pcolormesh(lon_stony, lat, up[0,-1], shading='auto', cmap='bwr', rasterized=True, vmin=-100, vmax=100)
plt.xlim(-180,180)
plt.colorbar()
plt.xlabel('Longitude [deg]')
plt.ylabel('Latitude [deg]')
plt.title('$u_\\phi$ [m/s] at r=0.997R$_\\odot$')

plt.figure()
plt.pcolormesh(lon_stony, lat, ut[0,-1], shading='auto', cmap='bwr', rasterized=True, vmin=-100, vmax=100)
plt.xlim(-180,180)
plt.colorbar()
plt.xlabel('Longitude [deg]')
plt.ylabel('Latitude [deg]')
plt.title('$u_\\theta$ [m/s] at r=0.997R$_\\odot$')

# %%
456-31.7-88.6

# %%
with open('/scratch/seismo/mandowara/dwn/files_from_zc/activity-range.json') as f:
    act_range = json.load(f)
list(act_range['upper'])

infile = '/data/seismo/zhichao/codes/proj_drot/dwnld-globalhs/output/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2024.02.16.fits'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx]))
r_surf = np.argmin(np.abs(r_dr - 1.0))  # index of the surface radius
r_095 = np.argmin(np.abs(r_dr - 0.95))  # index of the 0.95 solar radius
print(om.shape, theta.shape, r_dr.shape, r_index)

latMesh_DR = np.concatenate((latMesh, -latMesh))
dr_sort = np.argsort(latMesh_DR)
latMesh_DR = latMesh_DR[dr_sort]
ind_rm = np.where(latMesh_DR == 0.0)[0][0]
latMesh_DR = np.delete(latMesh_DR, ind_rm)  # remove the zero latitude point to avoid duplication
DR_index = np.concatenate((om[r_index, :], om[r_index, :]))[dr_sort]
DR_index = np.delete(DR_index, ind_rm)  # remove the zero latitude point to avoid duplication
DR_surf = np.concatenate((om[r_surf, :], om[r_surf, :]))[dr_sort]
DR_surf = np.delete(DR_surf, ind_rm)  # remove the zero latitude point to avoid duplication
DR_095 = np.concatenate((om[r_095, :], om[r_095, :]))[dr_sort]
DR_095 = np.delete(DR_095, ind_rm)  # remove the zero latitude point to avoid duplication

DR_intp_index = CubicSpline(latMesh_DR, DR_index, extrapolate=False)
DR_intp_surf = CubicSpline(latMesh_DR, DR_surf, extrapolate=False)
DR_intp_095 = CubicSpline(latMesh_DR, DR_095, extrapolate=False)

DR_index_lat = DR_intp_index(lat)
DR_surf_lat = DR_intp_surf(lat)
DR_095_lat = DR_intp_095(lat)

#### Carr frame diff rotation profile (for now it looks like 0.95 Rsun is better)
# plt.plot(m*(om[r_index, :]-456.1), latMesh, c='orange', alpha=0.5)
# plt.plot(m*(om[r_index, :]-456.1),-latMesh, c='orange', alpha=0.5)
# plt.plot(m*(om[r_095, :]-456+421.4), latMesh, c='orange', alpha=0.5)
# plt.plot(m*(om[r_095, :]-456+421.4), -latMesh, c='orange', alpha=0.5)
#### Converting frequency from Carr to stony frame (ZC+19)
# (mode) frequencies are shifted by m*421.4 nHz

# %%
fup = fft_omega(up, 'none')
fut = fft_omega(ut, 'none')
rs = (fut * np.conjugate(fup)).real * u_factor

# %%
plt.figure(figsize=(10, 5))
v = np.fft.fftshift(np.nanmean(rs[:,r_idx,:,:], axis=-1), axes=0).T
_vmax = np.nanpercentile(v, 95)
plt.pcolormesh(freq_sh, lat, v, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax)
plt.colorbar()
plt.xlim(0,1000)
for m in range(14):
    plt.plot(m*(DR_index_lat-31.7), lat, c='k', alpha=1)

# %%
# %matplotlib inline
plt.figure(figsize=(10, 5))
v = np.fft.fftshift(np.nanmean(rs[:,r_idx,:,:], axis=-1), axes=0).T
_vmax = np.nanpercentile(v, 95)
plt.pcolormesh(freq_sh, lat, v, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax)
plt.colorbar(label='Reynold stress [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.xlim(0,1000)
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [deg]')
for m in range(14):
    plt.plot(m*(DR_index_lat-31.7), lat, c='k', alpha=1)
    plt.plot((m+0.5)*(DR_index_lat-31.7), lat, 'k--', alpha=1)

# %%
# for m in range(1,14):
#     # plt.figure(figsize=(10, 5))
#     FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
#     mask = (FREQ_SH >= (m-0.5)*(DR_index_lat-31.7)) & (FREQ_SH <= (m+0.5)*(DR_index_lat-31.7))
#     v = np.fft.fftshift(np.nanmean(rs[:,r_idx,:,:]**2, axis=-1), axes=0)
#     v[~mask] = np.nan
#     _fmin, _fmax = min(freq_sh[np.sum(~np.isnan(v),axis=-1)>0]), max(freq_sh[np.sum(~np.isnan(v),axis=-1)>0])
#     _vmax = np.nanpercentile(v, 90)
#     plt.pcolormesh(freq_sh, lat, v.T, shading='auto', cmap='Greys', vmin=0, vmax=_vmax)
#     plt.plot(m*(DR_index_lat-31.7), lat, c='orange', alpha=0.5)
#     plt.plot((m-0.5)*(DR_index_lat-31.7), lat, c='r', alpha=0.5)
#     plt.plot((m+0.5)*(DR_index_lat-31.7), lat, c='r', alpha=0.5)
#     plt.title(f'm={m}')
#     plt.colorbar()
#     plt.xlim(_fmin, _fmax)
#     print(_fmax-_fmin)

# %%
plt.close('all')

# %%

v_tot = 0
for m in range(1,14):
    # plt.figure(figsize=(10, 5))
    FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
    mask = (FREQ_SH >= (m-0.5)*(DR_index_lat-31.7)) & (FREQ_SH <= (m+0.5)*(DR_index_lat-31.7))
    v = np.fft.fftshift(np.nanmean(rs[:,r_idx,:,:], axis=-1), axes=0)
    v[~mask] = np.nan
    _fmin, _fmax = min(freq_sh[np.sum(~np.isnan(v),axis=-1)>0]), max(freq_sh[np.sum(~np.isnan(v),axis=-1)>0])
    _vmax = np.nanpercentile(v, 90)
    # plt.pcolormesh(freq_sh/m, lat, v.T, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax)
    # plt.plot(1*(DR_index_lat-31.7), lat, c='orange', alpha=0.5)
    # plt.plot((1-0.5)*(DR_index_lat-31.7), lat, c='r', alpha=0.5)
    # plt.plot((1+0.5)*(DR_index_lat-31.7), lat, c='r', alpha=0.5)
    # plt.title(f'm={m}')
    # plt.colorbar()
    # plt.xlim(100, 600)
    # print(_fmax-_fmin)

    # Bin data in v by m along the frequency axis (axis=0)

    bin_size = m
    n_bins = v.shape[0] // bin_size
    v_binned = v[:n_bins*bin_size].reshape(n_bins, bin_size, v.shape[1]).mean(axis=1)
    freq_sh_binned = freq_sh[:n_bins*bin_size].reshape(n_bins, bin_size).mean(axis=1)

    plt.figure(figsize=(10, 5))
    plt.pcolormesh(freq_sh_binned/m, lat, v_binned.T, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax)
    plt.colorbar()
    plt.xlabel('Frequency / m')
    plt.ylabel('Latitude')
    plt.title(f'Binned by m={m}')
    plt.xlim(100, 600)

    freq_valid = (freq_sh_binned/m>100) & (freq_sh_binned/m<700)
    v_tot += np.nan_to_num(v_binned[freq_valid])

# %%
freq_sh_tot = freq_sh[(freq_sh>100) & (freq_sh<700)]
_vmax = np.nanpercentile(v_tot, 95)
plt.figure(figsize=(10, 5))
plt.pcolormesh(freq_sh_tot, lat, v_tot.T, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax)
plt.colorbar(label='Reynold stress [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.xlabel('Frequency')
plt.ylabel('Latitude')
plt.title(f'Total from m=1 to 13')
plt.xlim(100, 700)

# %%
mask = (FREQ_SH >= (0.5)*(DR_index_lat-31.7)) & (FREQ_SH <= (13.5)*(DR_index_lat-31.7))
v_tot = np.fft.fftshift(np.nanmean(rs[:,r_idx,:,:], axis=-1), axes=0)
v_tot[~mask] = np.nan
_vmax = np.nanpercentile(v_tot, 95)

v_tot_dir = np.nansum(v_tot, axis=0) * dfreq

plt.pcolormesh(freq_sh, lat, v_tot.T, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax, rasterized=True)
plt.colorbar(label='Reynold stress [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [deg]')
plt.xlim(0,6000)

# %%
RS_all = np.array([-8.84242530e+00, -7.35199131e+00, -8.53147125e-02,  1.52292767e+01,
        3.24930539e+01,  4.14482930e+01,  3.84529661e+01,  2.88556424e+01,
        1.95694365e+01,  1.30342801e+01,  8.29359619e+00,  4.50444464e+00,
        1.89095225e+00,  6.71237541e-01,  4.14819188e-01,  4.56045725e-01,
        4.77643090e-01,  5.18872860e-01,  6.01601002e-01,  6.09846477e-01,
        4.77243316e-01,  2.41241352e-01, -5.54828941e-02, -3.28837783e-01,
       -4.23528582e-01, -3.13252017e-01, -2.10318614e-01, -2.92999219e-01,
       -4.27777046e-01, -3.12504298e-01,  1.82016244e-01,  9.09360252e-01,
        1.59289628e+00,  1.96374896e+00,  1.81947893e+00,  1.10373541e+00,
        1.65164774e-15, -1.10373541e+00, -1.81947893e+00, -1.96374896e+00,
       -1.59289628e+00, -9.09360252e-01, -1.82016244e-01,  3.12504298e-01,
        4.27777046e-01,  2.92999219e-01,  2.10318614e-01,  3.13252017e-01,
        4.23528582e-01,  3.28837783e-01,  5.54828941e-02, -2.41241352e-01,
       -4.77243316e-01, -6.09846477e-01, -6.01601002e-01, -5.18872860e-01,
       -4.77643090e-01, -4.56045725e-01, -4.14819188e-01, -6.71237541e-01,
       -1.89095225e+00, -4.50444464e+00, -8.29359619e+00, -1.30342801e+01,
       -1.95694365e+01, -2.88556424e+01, -3.84529661e+01, -4.14482930e+01,
       -3.24930539e+01, -1.52292767e+01,  8.53147125e-02,  7.35199131e+00,
        8.84242530e+00])


lat_val = abs(lat)<=85.
# plt.plot(lat[lat_val], np.sum(v_tot, axis=0)[lat_val] * dfreq, label='Binned calculation')
plt.plot(lat[lat_val], v_tot_dir[lat_val], '.-', label='Direct calculation')
plt.plot(lat[lat_val], (v_tot_dir-v_tot_dir[::-1])[lat_val]/2., '.-', label='Direct calculation antisym')
plt.plot(lat[lat_val], RS_all[lat_val], label='Sum of select inertial modes')
plt.legend()
plt.xlabel('Latitude')
plt.ylabel('Reynold stress (m$^2$/s$^2$)')
plt.title('Comparison of two methods to calculate the total Reynolds stress')
plt.grid()
plt.xlim(-90, 90)

# %%
## Smoothing in latitude cut at l (legendre) and obtain error (std) between the smoothed value and real curve or MC from discarded l

v_tot_dir_sm, _, v_tot_dir_err_r = project_onto_legendre(v_tot_dir, v_tot_dir, lat, symmetryuphi='none', percentile=0.95, num_samples=1000)[:3]

v_tot_dir_sm_m, _, v_tot_dir_err_r_m = project_onto_legendre(v_tot_dir, v_tot_dir, lat, symmetryuphi='-', percentile=0.95, num_samples=1000)[:3]

# %%
## filter the Stonyhurst RS plot in the same freqeuncies as themodes and see the sum of there filtered stony RS

import glob
ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')

freq_finalfilt = np.zeros_like(freq_sh, dtype=bool)
for f in ffiles:
    data = np.load(f)
    m = data['m']
    nu0 = data['nu0']
    gamma = data['gamma']
    freq_filter = (freq_sh >= nu0-2*gamma + m*424.4) & (freq_sh <= nu0+2*gamma + m*424.4)
    freq_finalfilt |= freq_filter

v_filt = np.fft.fftshift(np.nanmean(rs[:,r_idx,:,:], axis=-1), axes=0)
v_filt[~freq_finalfilt] = np.nan
_vmax = np.nanpercentile(v_filt, 95)
v_filt_dir = np.nansum(v_filt, axis=0) * dfreq

plt.pcolormesh(freq_sh, lat, v_filt.T, shading='auto', cmap='bwr', vmin=-_vmax, vmax=_vmax, rasterized=True)
plt.colorbar(label='Reynold stress [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [deg]')
plt.xlim(0,6000)

# %%
plt.figure(figsize=(10,7))
plt.plot(lat[lat_val], v_tot_dir[lat_val], '.-', label='Direct total')
plt.plot(lat[lat_val], v_tot_dir_sm[lat_val], '.-', label='Direct total smoothed', color='orange')
plt.fill_between(lat[lat_val], v_tot_dir_sm[lat_val]-v_tot_dir_err_r[lat_val], v_tot_dir_sm[lat_val]+v_tot_dir_err_r[lat_val], color='orange', alpha=0.3)
plt.plot(lat[lat_val], v_tot_dir_sm_m[lat_val], '.-', label='Direct total smoothed antisym', color='red')
plt.fill_between(lat[lat_val], v_tot_dir_sm_m[lat_val]-v_tot_dir_err_r_m[lat_val], v_tot_dir_sm_m[lat_val]+v_tot_dir_err_r_m[lat_val], color='red', alpha=0.3)
plt.plot(lat[lat_val], v_filt_dir[lat_val], '.-', label='Direct filtered')
# plt.plot(lat[lat_val], (v_tot_dir-v_tot_dir[::-1])[lat_val]/2., '.-', label='Direct calculation antisym')
plt.plot(lat[lat_val], RS_all[lat_val], label='Sum of select modes')
plt.legend()
plt.xlabel('Latitude')
plt.ylabel('Reynold stress (m$^2$/s$^2$)')
plt.title('Comparison of two methods to calculate the total Reynolds stress')
plt.grid()
plt.xlim(-90, 90)
plt.ylim(-60, 45)

# %%
# TT = 20

# plt.plot(rs[TT,-1].mean(axis=-1), lat, 'b.--', label=f'{freq[TT]:.1f} nHz')
# plt.plot(rs[-TT,-1].mean(axis=-1), lat, 'r--', label=f'{freq[-TT]:.1f} nHz')
# plt.legend()

# %%
lat_val = abs(lat) <= 85

plt.figure(figsize=(10, 8))
freq_filt = (freq>200) & (freq<6000)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0), '.-', label='200 - 6000 nHz')
freq_filt = (freq>200) & (freq<1500)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0), '.-', label='200 - 1500 nHz')
freq_filt = (freq>200)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0), '.-', label='>200 nHz')
freq_filt = np.ones_like(freq, dtype=bool)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)/2, '.-', label='All frequencies')
freq_filt = (freq>300) & (freq<370)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0), '.-', label='300 - 370 nHz')
plt.plot(lat[lat_val], RS_all[lat_val], label='Sum of select modes')
plt.plot(lat[lat_val], v_filt_dir[lat_val], '.-', label='Direct filtered')
plt.legend()
plt.xlabel('Latitude')
plt.ylabel('Reynold stress (m$^2$/s$^2$)')
plt.title('Direct Reynolds stress')
plt.grid()
plt.axvline(0, color='k', linestyle='-')
plt.axhline(0, color='k', linestyle='-')
plt.xlim(-90, 90)
plt.ylim(-60, 60)

# %%
freq_filt = (freq>1500) & (freq<6000)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0), '.-', label='1500 - 6000 nHz')
plt.plot(lat[lat_val], RS_all[lat_val], label='Sum of select modes')
plt.plot(lat[lat_val], v_filt_dir[lat_val], '.-', label='Direct filtered')
plt.legend()
plt.xlabel('Latitude')
plt.ylabel('Reynold stress (m$^2$/s$^2$)')
plt.title('Direct Reynolds stress')
plt.grid()
plt.axvline(0, color='k', linestyle='-')
plt.axhline(0, color='k', linestyle='-')
plt.xlim(-90, 90)
plt.ylim(-60, 60)

# %%
lat_val = abs(lat) <= 85
colat_rad = np.deg2rad(90 - lat)
Rsun = 6.96e8

plt.figure(figsize=(10, 8))
freq_filt = (freq>200) & (freq<6000)
vv = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
plt.plot(lat[lat_val], np.gradient(vv*(np.sin(colat_rad[lat_val]))**2, colat_rad[lat_val], edge_order=1)/((np.sin(colat_rad[lat_val]))**2 *Rsun*r[r_idx]), '.-', label='200 - 6000 nHz')
freq_filt = (freq>200) & (freq<1500)
vv = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
plt.plot(lat[lat_val], np.gradient(vv*(np.sin(colat_rad     [lat_val]))**2, colat_rad[lat_val], edge_order=1)/((np.sin(colat_rad[lat_val]))**2 *Rsun*r[r_idx]), '.-', label='200 - 1500 nHz')
freq_filt = (freq>200)
vv = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
plt.plot(lat[lat_val], np.gradient(vv*(np.sin(colat_rad[lat_val]))**2, colat_rad[lat_val], edge_order=1)/((np.sin(colat_rad[lat_val]))**2 *Rsun*r[r_idx]), '.-', label='>200 nHz')
freq_filt = np.ones_like(freq, dtype=bool)
vv = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)/2
plt.plot(lat[lat_val], np.gradient(vv*(np.sin(colat_rad[lat_val]))**2, colat_rad[lat_val], edge_order=1)/((np.sin(colat_rad[lat_val]))**2 *Rsun*r[r_idx]), '.-', label='All frequencies')
freq_filt = (freq>300) & (freq<370)
vv = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
plt.plot(lat[lat_val], np.gradient(vv*(np.sin(colat_rad[lat_val]))**2, colat_rad[lat_val], edge_order=1)/((np.sin(colat_rad[lat_val]))**2 *Rsun*r[r_idx]), '.-', label='300 - 370 nHz')
plt.legend()
plt.xlabel('Latitude')
plt.ylabel('Reynold stress gradient (m/s$^2$)')
plt.title('Direct Reynolds stress')
plt.grid()
plt.axvline(0, color='k', linestyle='-')
plt.axhline(0, color='k', linestyle='-')
plt.xlim(-90, 90)
plt.ylim(-3e-7, 3e-7)

# %%
### need multiple plots, a full 2d plot, a 2d plot with rescaled and rebinned axes in freq, overlapping one DR profile and a lat profile summed over a freq range
### same as above plots but for active and quiet sun

# %%
rss = np.nanmean(up*ut, axis=(0,1,3))
## get rss for 4 year chunks separated by 1 year and compare its latitudinal derivative with duphi/dt
freq_filt = (freq>=0)
plt.plot(lat, rss)
plt.plot(lat[lat_val], np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0), '.-', label='All frequencies')
