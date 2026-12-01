# %%
##### basic modules and data import

import numpy as np
from inertial_mode.pipeline_v2 import (calculate_fft, calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats,
                                       find_amplitude_correction, freq_filter,
                                       read_flowmaps)
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":12})
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
import matplotlib
matplotlib.rcParams['figure.dpi'] = 600

# %%
inp = '/scratch/seismo/mandowara/HMIRDA05'
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dt = read_flowmaps(dataset)
# up = fits.getdata(inp+'/BBux_stony_intp.fits')
# ut = -fits.getdata(inp+'/BBuy_stony_intp.fits')
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
cmlon = np.load(inp+'/metadata.npz')['CMLon'][:len(t)]
cr = np.load(inp+'/metadata.npz')['CarrRot'][:len(t)]
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dt / (nt * nlon * nlon)
freq = calculate_frequency(nt, dt)
freq_sh = np.fft.fftshift(freq)
# lmmax = 7
# vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)

# %%
# cmlon = np.load(inp+'/metadata.npz')['CMLon']
# cr = np.load(inp+'/metadata.npz')['CarrRot']
# iter_crms = np.asarray([[x,y] for x in (np.unique(cr)) for y in (np.unique(cmlon)[::-1])])
# st = np.where((iter_crms[:,0]==cr[0]) & (iter_crms[:,1]==cmlon[0]))[0][0]
# et = np.where((iter_crms[:,0]==cr[-1]) & (iter_crms[:,1]==cmlon[-1]))[0][0]
# len(iter_crms[st:et+1])

# %%
# # upm, upp = (up-up[:,:,::-1])/2, (up+up[:,:,::-1])/2
# # utm, utp = (ut-ut[:,:,::-1])/2, (ut+ut[:,:,::-1])/2
# vm, vp = (vort-vort[:,:,::-1])/2, (vort+vort[:,:,::-1])/2

# %%
# from astropy.time import Time
# from datetime import datetime

# meta = np.load('/scratch/seismo/mandowara/HMIRDA05/metadata.npz')
# meta.files
# iddx = np.argmin(np.abs(meta['t_mid_dec']-Time(datetime(2024,4,30), scale='tai').decimalyear))
# meta['CMLon'][iddx]

# %%
# # fupm, fupp = calculate_fft(upm), calculate_fft(upp)
# # futm, futp = calculate_fft(utm), calculate_fft(utp)
# # fupm_sh = np.fft.fftshift(fupm, axes=0)
# # fupp_sh = np.fft.fftshift(fupp, axes=0)
# # futm_sh = np.fft.fftshift(futm, axes=0)
# # futp_sh = np.fft.fftshift(futp, axes=0)
# fvm_sh, fvp_sh = calculate_fft(vm), calculate_fft(vp)
# fvm_sh = np.fft.fftshift(fvm_sh, axes=0)
# fvp_sh = np.fft.fftshift(fvp_sh, axes=0)

# %%
# # plt.pcolormesh(freq_sh, lat, abs(fupm_sh[:,-1,:,1].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=5)
# plt.pcolormesh(freq_sh, lat, abs(fvp_sh[:,-1,:,1].T)**2 * u_factor, cmap='Greys', vmin=0)
# plt.colorbar()
# plt.xlim(-100,400)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Latitude [deg]')
# plt.title('Carr frame: m=1, $\zeta+$ [$s^{-2}nHz^{-1}$]')

# %%
#### defining some important factors (remain constant throughout)
upm = (up-up[:,:,::-1])/2.
M = np.fft.fftfreq(up.shape[-1], 1/up.shape[-1])
frame_shift = np.exp(-1j*M[None,:]*(2*np.pi*(86.88)*1e-9*(t*365.25*24*3600))[:,None])[:,None,None,:]
nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(up)
lat_hl = (abs(lat)>=60) & (abs(lat)<=75)
lat_ml = (abs(lat)>=30) & (abs(lat)<=60)
lat_ll = (abs(lat)<=30)
freq_0 = freq_filter(freq_sh, [-20,20])

# %%
#### calculating vorticities separately for m=3 (LOW l=7: fvpl) and others (HIGH l=30:fvph, fvmh)
#### calculating vorticities separately for m=3 (LOW l=7: fvpl) and others (HIGH l=30:fvph, fvmh)
lmmax = 7
vort_l = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)[0]
vpl = (np.nan_to_num(vort_l)+np.nan_to_num(vort_l)[:,:,::-1])/2.
# fvpl_sh = np.fft.fftshift(calculate_fft(vpl), axes=0)[...,3]
lmmax = 35
vort_h = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)[0]
vph = (np.nan_to_num(vort_h)+np.nan_to_num(vort_h)[:,:,::-1])/2.
# fvph_sh = np.fft.fftshift(calculate_fft(vph), axes=0)[...,1]
vmh = (np.nan_to_num(vort_h)-np.nan_to_num(vort_h)[:,:,::-1])/2.
# fvmh_sh = np.fft.fftshift(calculate_fft(vmh), axes=0)[...,2]
fvpl = np.fft.fft(np.nan_to_num(vpl), axis=-1) * nlon_by_nlonp * frame_shift
fvpl = np.fft.fft(fvpl, axis=0) * nt_by_ntp
fvpl = np.fft.fftshift(fvpl, axes=0)[...,3]
fvph = np.fft.fft(np.nan_to_num(vph), axis=-1) * nlon_by_nlonp * frame_shift
fvph = np.fft.fft(fvph, axis=0) * nt_by_ntp
fvph = np.fft.fftshift(fvph, axes=0)[...,1]
fvmh = np.fft.fft(np.nan_to_num(vmh), axis=-1) * nlon_by_nlonp * frame_shift
fvmh = np.fft.fft(fvmh, axis=0) * nt_by_ntp
fvmh = np.fft.fftshift(fvmh, axes=0)[...,2]

# %%
# #### calculating vorticities separately for m=3 (LOW l=7: fvpl) and others (HIGH l=30:fvph, fvmh)
# lmmax = 7
# vort_l = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)[0]
# vpl = (vort_l+vort_l[:,:,::-1])/2.
# fvpl_sh = np.fft.fftshift(calculate_fft(vpl), axes=0)[...,3]
# lmmax = 30
# vort_h = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)[0]
# vph = (vort_h+vort_h[:,:,::-1])/2.
# fvph_sh = np.fft.fftshift(calculate_fft(vph), axes=0)[...,1]
# vmh = (vort_h-vort_h[:,:,::-1])/2.
# fvmh_sh = np.fft.fftshift(calculate_fft(vmh), axes=0)[...,2]
# fvpl = np.fft.fft(np.nan_to_num(vpl), axis=-1) * nlon_by_nlonp * frame_shift
# fvpl = np.fft.fft(fvpl, axis=0) * np.sqrt(nt_by_ntp)
# fvpl = np.fft.fftshift(fvpl, axes=0)[...,3]
# fvph = np.fft.fft(np.nan_to_num(vph), axis=-1) * nlon_by_nlonp * frame_shift
# fvph = np.fft.fft(fvph, axis=0) * np.sqrt(nt_by_ntp)
# fvph = np.fft.fftshift(fvph, axes=0)[...,1]
# fvmh = np.fft.fft(np.nan_to_num(vmh), axis=-1) * nlon_by_nlonp * frame_shift
# fvmh = np.fft.fft(fvmh, axis=0) * np.sqrt(nt_by_ntp)
# fvmh = np.fft.fftshift(fvmh, axes=0)[...,2]

# %%
#### m=1,2,3 relevant vorticities 2D (freq,lat) power plots
plt.figure()
plt.pcolormesh(freq_sh, lat, abs(fvph[:,-1,:].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=2e-15)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=1, $\zeta+$ [$s^{-2}nHz^{-1}$]')
plt.figure()
plt.pcolormesh(freq_sh, lat, abs(fvmh[:,-1,:].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=2e-16)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=2, $\zeta-$ [$s^{-2}nHz^{-1}$]')
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(fvpl[:,-1,:].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=3e-18)
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=3, $\zeta+$ [$s^{-2}nHz^{-1}$]')

# %%
# # f_m = np.fft.fft(np.nan_to_num(upm), axis=-1) * nlon_by_nlonp * frame_shift
# # fupm_new   = np.fft.fft(f_m, axis=0) * np.sqrt(nt_by_ntp)
# # f_m = np.fft.fft(np.nan_to_num(upp), axis=-1) * nlon_by_nlonp * frame_shift
# # fupp_new   = np.fft.fft(f_m, axis=0) * np.sqrt(nt_by_ntp)
# # f_m = np.fft.fft(np.nan_to_num(utm), axis=-1) * nlon_by_nlonp * frame_shift
# # futm_new   = np.fft.fft(f_m, axis=0) * np.sqrt(nt_by_ntp)
# # f_m = np.fft.fft(np.nan_to_num(utp), axis=-1) * nlon_by_nlonp * frame_shift
# # futp_new   = np.fft.fft(f_m, axis=0) * np.sqrt(nt_by_ntp)

# # fupm_new_sh = np.fft.fftshift(fupm_new, axes=0)
# # futm_new_sh = np.fft.fftshift(futm_new, axes=0)
# # fupp_new_sh = np.fft.fftshift(fupp_new, axes=0)
# # futp_new_sh = np.fft.fftshift(futp_new, axes=0)

# fvm_new_sh = np.fft.fft(np.nan_to_num(vm), axis=-1) * nlon_by_nlonp * frame_shift
# fvm_new_sh = np.fft.fft(fvm_new_sh, axis=0) * np.sqrt(nt_by_ntp)
# fvp_new_sh = np.fft.fft(np.nan_to_num(vp), axis=-1) * nlon_by_nlonp * frame_shift
# fvp_new_sh = np.fft.fft(fvp_new_sh, axis=0) * np.sqrt(nt_by_ntp)
# fvm_new_sh = np.fft.fftshift(fvm_new_sh, axes=0)[...,:5]
# fvp_new_sh = np.fft.fftshift(fvp_new_sh, axes=0)[...,:5]

# %%
# plt.pcolormesh(freq_sh, lat, abs(fvp_new_sh[:,-1,:,1].T)**2 * u_factor, cmap='Greys', vmin=0)
# plt.colorbar()
# plt.xlim(-200,200)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Latitude [deg]')
# plt.title('m=1 frame: m=1, $\zeta+$ [$s^{-2}nHz^{-1}$]')

# %%
# lat_hl = (abs(lat)>=60) & (abs(lat)<=75)
# plt.plot(freq_sh, np.mean(np.abs(fvp_sh[:,-1,lat_hl,1])**2, axis=-1)*u_factor, label='m=1, $+$')
# plt.plot(freq_sh, np.mean(np.abs(fvm_sh[:,-1,lat_hl,2])**2, axis=-1)*u_factor, label='m=2, $-$')
# plt.plot(freq_sh, np.mean(np.abs(fvp_sh[:,-1,lat_hl,3])**2, axis=-1)*u_factor, label='m=3, $+$')
# plt.ylim(bottom=0)
# plt.xlim(-400,100)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
# plt.title('Carr frame: $\zeta$')
# plt.legend()

# %%
# plt.figure()
# plt.plot(freq_sh, np.mean(np.abs(fvph_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=1, $+$')
# plt.plot(freq_sh, np.mean(np.abs(fvmh_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=2, $-$')
# plt.plot(freq_sh, np.mean(np.abs(fvpl_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=3, $+$')
# plt.ylim(bottom=0)
# plt.xlim(-400,100)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
# plt.title('Carr frame: $\zeta$')
# plt.legend()

# %%
#### vorticity 1D plots averaged in 3 diff latitude bands
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fvph[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=1, $+$')
plt.plot(freq_sh, np.mean(np.abs(fvmh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=2, $-$')
plt.plot(freq_sh, np.mean(np.abs(fvpl[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=3, $+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(bottom=0)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
plt.title('m=1 frame: $\zeta$, $60\leq|\\lambda|<75$')
plt.legend()
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fvph[:,-1,lat_ml])**2, axis=-1)*u_factor, label='m=1, $+$')
plt.plot(freq_sh, np.mean(np.abs(fvmh[:,-1,lat_ml])**2, axis=-1)*u_factor, label='m=2, $-$')
plt.plot(freq_sh, np.mean(np.abs(fvpl[:,-1,lat_ml])**2, axis=-1)*u_factor, label='m=3, $+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(bottom=0)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
plt.title('m=1 frame: $\zeta$, $30\leq|\\lambda|\leq 60$')
plt.legend()
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fvph[:,-1,lat_ll])**2, axis=-1)*u_factor, label='m=1, $+$')
plt.plot(freq_sh, np.mean(np.abs(fvmh[:,-1,lat_ll])**2, axis=-1)*u_factor, label='m=2, $-$')
plt.plot(freq_sh, np.mean(np.abs(fvpl[:,-1,lat_ll])**2, axis=-1)*u_factor, label='m=3, $+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(bottom=0)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
plt.title('m=1 frame: $\zeta$, $|\\lambda|\leq 30$')
plt.legend()

# %%
#### vorticity 1D plots averaged in 3 diff latitude bands (normalized)
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fvph[:,-1,lat_hl])**2, axis=-1)/np.max(np.mean(np.abs(fvph[freq_0][:,-1,lat_hl])**2, axis=-1)), label='m=1, $+$')
plt.plot(freq_sh, np.mean(np.abs(fvmh[:,-1,lat_hl])**2, axis=-1)/np.max(np.mean(np.abs(fvmh[freq_0][:,-1,lat_hl])**2, axis=-1)), label='m=2, $-$')
plt.plot(freq_sh, np.mean(np.abs(fvpl[:,-1,lat_hl])**2, axis=-1)/np.max(np.mean(np.abs(fvpl[freq_0][:,-1,lat_hl])**2, axis=-1)), label='m=3, $+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(0,1.1)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Normalized Power')
plt.title('m=1 frame: $\zeta$, $60\leq|\\lambda|<75$')
plt.legend()
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fvph[:,-1,lat_ml])**2, axis=-1)/np.max(np.mean(np.abs(fvph[freq_0][:,-1,lat_ml])**2, axis=-1)), label='m=1, $+$')
plt.plot(freq_sh, np.mean(np.abs(fvmh[:,-1,lat_ml])**2, axis=-1)/np.max(np.mean(np.abs(fvmh[freq_0][:,-1,lat_ml])**2, axis=-1)), label='m=2, $-$')
plt.plot(freq_sh, np.mean(np.abs(fvpl[:,-1,lat_ml])**2, axis=-1)/np.max(np.mean(np.abs(fvpl[freq_0][:,-1,lat_ml])**2, axis=-1)), label='m=3, $+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(0,1.1)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Normalized Power')
plt.title('m=1 frame: $\zeta$, $30\leq|\\lambda|\leq 60$')
plt.legend()
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fvph[:,-1,lat_ll])**2, axis=-1)/np.max(np.mean(np.abs(fvph[freq_0][:,-1,lat_ll])**2, axis=-1)), label='m=1, $+$')
plt.plot(freq_sh, np.mean(np.abs(fvmh[:,-1,lat_ll])**2, axis=-1)/np.max(np.mean(np.abs(fvmh[freq_0][:,-1,lat_ll])**2, axis=-1)), label='m=2, $-$')
plt.plot(freq_sh, np.mean(np.abs(fvpl[:,-1,lat_ll])**2, axis=-1)/np.max(np.mean(np.abs(fvpl[freq_0][:,-1,lat_ll])**2, axis=-1)), label='m=3, $+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(0,1.1)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Normalized Power')
plt.title('m=1 frame: $\zeta$, $|\\lambda|\leq 30$')
plt.legend()

# %%
# lat_hl = (abs(lat)>=60) & (abs(lat)<=75)
# f0_sh = freq_filter(freq_sh,[-50,50])
# plt.plot(freq_sh, np.mean(np.abs(fvp_new_sh[:,-1,lat_hl,1])**2, axis=-1)/np.max(np.mean(np.abs(fvp_new_sh[f0_sh][:,-1,lat_hl,1])**2, axis=-1)), label='m=1, $+$')
# plt.plot(freq_sh, np.mean(np.abs(fvm_new_sh[:,-1,lat_hl,2])**2, axis=-1)/np.max(np.mean(np.abs(fvm_new_sh[f0_sh][:,-1,lat_hl,2])**2, axis=-1)), label='m=2, $-$')
# plt.plot(freq_sh, np.mean(np.abs(fvp_new_sh[:,-1,lat_hl,3])**2, axis=-1)/np.max(np.mean(np.abs(fvp_new_sh[f0_sh][:,-1,lat_hl,3])**2, axis=-1)), label='m=3, $+$')
# plt.ylim(0,1.1)
# plt.xlim(-100,100)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Normalized Power')
# plt.title('m=1 frame: $\zeta$')
# plt.legend()

# %%
# lat_ml = (abs(lat)>=30) & (abs(lat)<=60)
# plt.plot(freq_sh, np.mean(np.abs(fvp_new_sh[:,-1,lat_ml,1])**2, axis=-1)*u_factor, label='m=1, $+$')
# plt.plot(freq_sh, np.mean(np.abs(fvm_new_sh[:,-1,lat_ml,2])**2, axis=-1)*u_factor, label='m=2, $-$')
# plt.plot(freq_sh, np.mean(np.abs(fvp_new_sh[:,-1,lat_ml,3])**2, axis=-1)*u_factor, label='m=3, $+$')
# plt.ylim(bottom=0)
# plt.xlim(-100,100)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
# plt.title('m=1 frame: $\zeta$')
# plt.legend()

# %%
# lat_ll = (abs(lat)<=30)
# plt.plot(freq_sh, np.mean(np.abs(fvp_new_sh[:,-1,lat_ll,1])**2, axis=-1)*u_factor, label='m=1, $+$')
# plt.plot(freq_sh, np.mean(np.abs(fvm_new_sh[:,-1,lat_ll,2])**2, axis=-1)*u_factor, label='m=2, $-$')
# plt.plot(freq_sh, np.mean(np.abs(fvp_new_sh[:,-1,lat_ll,3])**2, axis=-1)*u_factor, label='m=3, $+$')
# plt.ylim(bottom=0)
# plt.xlim(-100,100)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Power [$s^{-2}nHz^{-1}$]')
# plt.title('m=1 frame: $\zeta$')
# plt.legend()

# %%
#### velocity fourier transforms
upm, upp, utp = (up-up[:,:,::-1])/2, (up+up[:,:,::-1])/2, (ut+ut[:,:,::-1])/2
fupm_sh, fupp_sh, futp_sh = calculate_fft(upm)[...,1], calculate_fft(upp)[...,2], calculate_fft(utp)[...,3]
fupm_sh = np.fft.fftshift(fupm_sh, axes=0)
fupp_sh = np.fft.fftshift(fupp_sh, axes=0)
futp_sh = np.fft.fftshift(futp_sh, axes=0)
fupm_new_sh = np.fft.fft(np.nan_to_num(upm), axis=-1) * nlon_by_nlonp * frame_shift
fupm_new_sh = (np.fft.fft(fupm_new_sh, axis=0) * np.sqrt(nt_by_ntp))[...,1]
fupp_new_sh = np.fft.fft(np.nan_to_num(upp), axis=-1) * nlon_by_nlonp * frame_shift
fupp_new_sh = (np.fft.fft(fupp_new_sh, axis=0) * np.sqrt(nt_by_ntp))[...,2]
futp_new_sh = np.fft.fft(np.nan_to_num(utp), axis=-1) * nlon_by_nlonp * frame_shift
futp_new_sh = (np.fft.fft(futp_new_sh, axis=0) * np.sqrt(nt_by_ntp))[...,3]
fupm_new_sh = np.fft.fftshift(fupm_new_sh, axes=0)
fupp_new_sh = np.fft.fftshift(fupp_new_sh, axes=0)
futp_new_sh = np.fft.fftshift(futp_new_sh, axes=0)

# %%
# plt.plot(freq_sh, np.mean(np.abs(fupm_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=1, $u_\\phi-$')
# plt.plot(freq_sh, np.mean(np.abs(fupp_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=2, $u_\\phi+$')
# plt.plot(freq_sh, np.mean(np.abs(futp_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=3, $u_\\theta+$')
# plt.ylim(bottom=0)
# plt.xlim(-400,100)
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Power [$m^2s^{-2}nHz^{-1}$]')
# plt.title('Carr frame: major velocity component')
# plt.legend()

# %%
#### velocity 1D plots averaged in 3 diff latitude bands
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fupm_new_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=1, $u_\\phi-$')
plt.plot(freq_sh, np.mean(np.abs(fupp_new_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=2, $u_\\phi+$')
plt.plot(freq_sh, np.mean(np.abs(futp_new_sh[:,-1,lat_hl])**2, axis=-1)*u_factor, label='m=3, $u_\\theta+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(bottom=0)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power [$m^2s^{-2}nHz^{-1}$]')
plt.title('m=1 frame: velocity component, $45\leq|\\lambda|<75$')
plt.legend()
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fupm_new_sh[:,-1,lat_ml])**2, axis=-1)*u_factor, label='m=1, $u_\\phi-$')
plt.plot(freq_sh, np.mean(np.abs(fupp_new_sh[:,-1,lat_ml])**2, axis=-1)*u_factor, label='m=2, $u_\\phi+$')
plt.plot(freq_sh, np.mean(np.abs(futp_new_sh[:,-1,lat_ml])**2, axis=-1)*u_factor, label='m=3, $u_\\theta+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(bottom=0)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power [$m^2s^{-2}nHz^{-1}$]')
plt.title('m=1 frame: velocity component, $30\leq|\\lambda|\leq 60$')
plt.legend()
plt.figure()
plt.plot(freq_sh, np.mean(np.abs(fupm_new_sh[:,-1,lat_ll])**2, axis=-1)*u_factor, label='m=1, $u_\\phi-$')
plt.plot(freq_sh, np.mean(np.abs(fupp_new_sh[:,-1,lat_ll])**2, axis=-1)*u_factor, label='m=2, $u_\\phi+$')
plt.plot(freq_sh, np.mean(np.abs(futp_new_sh[:,-1,lat_ll])**2, axis=-1)*u_factor, label='m=3, $u_\\theta+$')
plt.axvline(0, color='r', ls='--', alpha=0.4)
plt.ylim(bottom=0)
plt.xlim(-100,100)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power [$m^2s^{-2}nHz^{-1}$]')
plt.title('m=1 frame: velocity component, $|\\lambda|\leq 30$')
plt.legend()

# %%
#### m=1,2,3 relevant velocities 2D (freq,lat) power plots
plt.figure()
plt.pcolormesh(freq_sh, lat, abs(fupm_new_sh[:,-1,:].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=5)
plt.colorbar()
plt.xlim(-150,150)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=1, $u_\\phi-$ [$m^2s^{-2}nHz^{-1}$]')
plt.figure()
plt.pcolormesh(freq_sh, lat, abs(fupp_new_sh[:,-1,:].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=0.8)
plt.colorbar()
plt.xlim(-150,150)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=2, $u_\\phi+$ [$m^2s^{-2}nHz^{-1}$]')
plt.figure()
plt.pcolormesh(freq_sh, lat, abs(futp_new_sh[:,-1,:].T)**2 * u_factor, cmap='Greys', vmin=0, vmax=0.1)
plt.colorbar()
plt.xlim(-150,150)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=3, $u_\\theta+$ [$m^2s^{-2}nHz^{-1}$]')

# %%
#### m=1,2,3 relevant velocities 2D (freq,lat) power plots (Normalized)
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(fupm_new_sh[:,-1,:].T)**2/np.nanmax(abs(fupm_new_sh[freq_0,-1,:].T)**2, axis=1)[:,None], cmap='Greys', vmin=0, vmax=1)
plt.axvline(0, color='r', lw=1)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=1, $u_\\phi-$ normalized')
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(fupp_new_sh[:,-1,:].T)**2/np.nanmax(abs(fupp_new_sh[freq_0,-1,:].T)**2, axis=1)[:,None], cmap='Greys', vmin=0, vmax=1)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=2, $u_\\phi+$ normalized')
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(futp_new_sh[:,-1,:].T)**2/np.nanmax(abs(futp_new_sh[freq_0,-1,:].T)**2, axis=1)[:,None], cmap='Greys', vmin=0, vmax=1)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=3, $u_\\theta+$ normalized')

# %%
#### m=1,2,3 relevant vorticities 2D (freq,lat) power plots (Normalized)
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(fvph[:,-1,:].T)**2/np.nanmax(abs(fvph[freq_0,-1,:].T)**2, axis=1)[:,None], cmap='Greys', vmin=0, vmax=1)
plt.axvline(0, color='r', lw=1)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=1, $\zeta+$ normalized')
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(fvmh[:,-1,:].T)**2/np.nanmax(abs(fvmh[freq_0,-1,:].T)**2, axis=1)[:,None], cmap='Greys', vmin=0, vmax=1)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=2, $\zeta-$ normalized')
plt.figure(figsize=(8,5))
plt.pcolormesh(freq_sh, lat, abs(fvpl[:,-1,:].T)**2/np.nanmax(abs(fvpl[freq_0,-1,:].T)**2, axis=1)[:,None], cmap='Greys', vmin=0, vmax=1)
plt.colorbar()
plt.xlim(-50,50)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude [deg]')
plt.title('m=1 frame: m=3, $\zeta+$ normalized')
