# %%

import numpy as np
from inertial_mode import *
from astropy.io import fits
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.ticker as mticker

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%

f_ss = pd.read_csv('/data/seismo/mandowara/ext_data/SN_m_tot_V2.0.csv', delimiter=';', header=None)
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

# %%
## plot latitudinally average power spectrum of velocity components as a function of m and freq.

# fvort = calculate_fft_custom_window(vort, 'none', ac_type)
# fvort_sh = np.fft.fftshift(fvort, axes=0)
fut = calculate_fft_custom_window(ut, 'none', ac_type)
fut_sh = np.fft.fftshift(fut, axes=0)
fup = calculate_fft_custom_window(up, 'none', ac_type)
fup_sh = np.fft.fftshift(fup, axes=0)
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

# %%
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
m = np.arange(nlon)

# im = ax[0].pcolormesh(m, freq_sh, abs(np.nanmean(fut_sh[:,r_idx,lat_eq,:], axis=(1)))**2 * u_factor, shading='auto', cmap='Greys', vmin=0, vmax=0.08, rasterized=True)
im = ax[0].pcolormesh(m, freq_sh, np.nanmean(abs(fut_sh[:,r_idx,lat_eq,:])**2, axis=(1)) * u_factor, shading='auto', cmap='Greys', vmin=0, vmax=0.1, rasterized=True)
ax[0].set_ylim(-350, 50)
ax[0].set_xlim(0, 20)
ax[0].set_xlabel('Azimuthal order $m$')
ax[0].set_ylabel('Frequency [nHz]')
ax[0].set_title(r'$u_\theta\;(|\lambda|\leq 15^\circ)$', pad=10)
plt.colorbar(im, ax=ax[0], pad=0.01, label='$u_\\theta$ power [m$^2$s$^{-2}$nHz$^{-1}$]')

im = ax[1].pcolormesh(m, freq_sh, np.nanmean(abs(fup_sh[:,r_idx,lat_hl,:])**2, axis=(1)) * u_factor, shading='auto', cmap='Greys', vmin=0, vmax=0.5, rasterized=True)
ax[1].set_ylim(-350, 50)
ax[1].set_xlim(0, 10)
ax[1].set_xticks(np.arange(0, 11, 2))
ax[1].set_xlabel('Azimuthal order $m$')
ax[1].set_ylabel('Frequency [nHz]')
ax[1].set_title(r'$u_\phi\;(60^\circ\leq|\lambda|\leq 75^\circ)$', pad=10)
plt.colorbar(im, ax=ax[1], pad=0.01, label='$u_\\phi$ power [m$^2$s$^{-2}$nHz$^{-1}$]')

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/powervsm.pdf', bbox_inches='tight')
plt.savefig('/scratch/seismo/mandowara/2025_07/powervsm.png', bbox_inches='tight', dpi=300)
plt.show()

# %%

fig, ax = plt.subplots(1, 2, figsize=(8, 4), sharex=True)
ax[0].set_ylabel('Latitude [deg]')
ax[1].set_xlabel('Frequency [nHz]')
ax[1].set_ylabel('Latitude [deg]')
ax[0].set_xlabel('Frequency [nHz]')
ax[0].set_title(r'$u_\phi\;(m=1)$', pad=20)
ax[1].set_title(r'Normalized $u_\phi\;(m=1)$', pad=20)
ax[1].set_xlim(-200, 50)
ax[1].set_ylim(-90, 90)
ax[0].set_ylim(-90, 90)
ax[1].set_yticks(np.arange(-90, 91, 30))

bin_f = 3
fup_sh_m1_binned = np.nanmean(np.reshape(abs(fup_sh[:nt//bin_f * bin_f,r_idx,:,1])**2 * u_factor, (nt//bin_f, bin_f, nlat)), axis=1)
freq_sh_m1_binned = np.nanmean(np.reshape(freq_sh[:nt//bin_f * bin_f], (nt//bin_f, bin_f)), axis=1)

im = ax[0].pcolormesh(freq_sh_m1_binned, lat, fup_sh_m1_binned.T, shading='auto', cmap='Greys', vmin=0, vmax=1, rasterized=True)
plt.colorbar(im, ax=ax[0], pad=0.01, label='$u_\\phi$ power [m$^2$s$^{-2}$nHz$^{-1}$]')

freq_filt_m1 = (freq_sh_m1_binned >= -88.6-17) & (freq_sh_m1_binned <= -88.6+17)
im = ax[1].pcolormesh(freq_sh_m1_binned, lat, fup_sh_m1_binned.T / np.nanmax(fup_sh_m1_binned[freq_filt_m1,:].T, axis=1, keepdims=True), shading='auto', cmap='Greys', vmin=0, vmax=1, rasterized=True)
plt.colorbar(im, ax=ax[1], pad=0.01, label='$u_\\phi$ power [normalized]')

for a in ax:
    a.annotate('', xy=(-88.6, 90), xytext=(-88.6, 100), arrowprops=dict(arrowstyle='-|>', color='r'), annotation_clip=False)
    a.axvline(-88.6-17, color='r', linestyle='-', alpha=0.7)
    a.axvline(-88.6+17, color='r', linestyle='-', alpha=0.7)

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/powervslat.png', bbox_inches='tight', dpi=300)

# %%

fig, ax = plt.subplots(1, 1, figsize=(4, 3), sharex=True, sharey=True)
ax.set_ylabel('Latitude [deg]')
ax.set_xlabel('Frequency [nHz]')
ax.set_title(r'$u_\phi\;(m=1)$', pad=20)
ax.set_xlim(-150, -25)
ax.set_ylim(-90, 90)
ax.set_yticks(np.arange(-90, 91, 30))

bin_f = 3
fup_sh_m1 = abs(fup_sh[:,r_idx,:,1])**2 * u_factor

freq_filt_m1 = (freq_sh >= -88.6-17) & (freq_sh <= -88.6+17)

im = ax.pcolormesh(freq_sh[freq_filt_m1], lat, fup_sh_m1.T[:,freq_filt_m1], shading='auto', cmap='Greys', vmin=0, vmax=4, rasterized=True)
plt.colorbar(im, ax=ax, pad=0.01, label='$u_\\phi$ power [m$^2$s$^{-2}$nHz$^{-1}$]')


ax.annotate('', xy=(-88.6, 90), xytext=(-88.6, 100), arrowprops=dict(arrowstyle='-|>', color='r'), annotation_clip=False)
ax.axvline(-88.6-17, color='r', linestyle='-', alpha=0.7)
ax.axvline(-88.6+17, color='r', linestyle='-', alpha=0.7)

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/powervslat_filtered.png', bbox_inches='tight', dpi=300)

# %%

data_m1 = np.load('/scratch/seismo/mandowara/2025_07/sff_old/hmi_rda_05_new_300_1_hp-_-89.0.npz')

plt.figure(figsize=(3, 3))
plt.plot(data_m1['s']**2/np.max(data_m1['s']**2), 'k.-', markersize=12)
plt.scatter(0, 1, color='r', s=120, marker='o', facecolor='none', edgecolor='r')
plt.ylabel('Normalized power')
plt.xlabel('Index')
plt.title('Singular values of $u_\\phi$ (m=1)')
plt.ylim(bottom=0)
plt.xlim(-1, 11)
plt.savefig('/scratch/seismo/mandowara/2025_07/singular_values.png', bbox_inches='tight', dpi=300)

# %%
import cartopy.crs as ccrs

projs = ccrs.Orthographic(central_longitude=180, central_latitude=45)
# plt.figure(figsize=(3, 3))
# fig, ax = plt.subplots(1, 1, figsize=(3, 3), subplot_kw={'projection': projs})
# up_2d = get_eigenfunction_2d(data_m1['up_ef'], 1, lon)
# mesh = ax.pcolormesh(lon, lat, up_2d[-1], cmap='bwr', vmin=-8, vmax=8, transform=ccrs.PlateCarree(), rasterized=True)

# gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.35, color='k', linestyle='-')
# gl.xlocator = plt.MultipleLocator(60)
# gl.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])

# plt.colorbar(mesh, label='$v_\\phi$ [m/s]', pad=0.1, orientation='horizontal')
# plt.savefig('/scratch/seismo/mandowara/2025_07/eigenfunction_m1.png', bbox_inches='tight', dpi=300)

fig, ax = plt.subplots(1, 1, figsize=(3, 3))
plt.plot(lat, data_m1['up_ef'][-1].real, 'b-', label='$\\Re$')
plt.plot(lat, data_m1['up_ef'][-1].imag, 'r-', label='$\\Im$')
plt.xlabel('Latitude [deg]')
plt.ylabel('Eigenfunction [m/s]')
plt.legend()
plt.title('$v_\\phi$ eigenfunction (m=1)')
plt.savefig('/scratch/seismo/mandowara/2025_07/eigenfunction_m1.png', bbox_inches='tight', dpi=300)

# %%

data_m1_sm = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_1.npz')
plt.figure(figsize=(3, 3))
plt.plot(data_m1_sm['l_arr'][1::2], abs(data_m1_sm['fl_up'][1::2])**2/np.max(abs(data_m1_sm['fl_up'][1::2])**2), 'k.-', markersize=12)
plt.axhline(0, color='k', linestyle='-', alpha=0.5)
plt.axvline(25, color='r', linestyle='--', alpha=0.5)
plt.xlabel('$\\ell$')
plt.ylabel('Normalized power')
plt.title('Legendre coefficients of $v_\\phi$')
plt.savefig('/scratch/seismo/mandowara/2025_07/legendre_coefficients_m1.png', bbox_inches='tight', dpi=300)

plt.figure(figsize=(3, 3))
fig, ax = plt.subplots(1, 1, figsize=(3, 3), subplot_kw={'projection': projs})
mesh = ax.pcolormesh(lon, lat, data_m1_sm['up_sm2d'][-1], cmap='bwr', vmin=-8, vmax=8, transform=ccrs.PlateCarree(), rasterized=True)

gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.35, color='k', linestyle='-')
gl.xlocator = plt.MultipleLocator(60)
gl.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])

plt.colorbar(mesh, label='$v_\\phi$ [m/s]', pad=0.1, orientation='horizontal')
plt.savefig('/scratch/seismo/mandowara/2025_07/eigenfunction_m1_sm.png', bbox_inches='tight', dpi=300)

# %%

fig, ax = plt.subplots(1, 3, figsize=(8, 3), sharex=True)
for i, k in enumerate([1, 6, 13]):
    data_sm = np.load(f'/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_{k}.npz')
    ax[i].axhline(0, color='k', linestyle='-', lw=1)
    ax[i].axvline(0, color='k', linestyle='-', lw=1)
    ax[i].axvline(data_sm['crit_lat'], color='magenta', linestyle='--', lw=1)
    ax[i].axvline(-data_sm['crit_lat'], color='magenta', linestyle='--', lw=1)
    ax[i].plot(data_sm['lat'], data_sm['rs'], 'r-')
    ax[i].set_xlabel('Latitude [deg]')
    ax[i].set_xlim(-90, 90)
    ax[i].set_xticks(np.arange(-90, 91, 45))

ax[0].set_ylabel('Reynolds stress [m$^2$/s$^2$]')
plt.tight_layout()
plt.savefig(f'/scratch/seismo/mandowara/2025_07/rs_m.png', bbox_inches='tight', dpi=300)



# %%
ac_type = 'old'
# fvort = calculate_fft_custom_window(vort, 'none', ac_type)
# fvort_sh = np.fft.fftshift(fvort, axes=0)
fvortp = calculate_fft_custom_window(vort, '+', ac_type)
fvortm = calculate_fft_custom_window(vort, '-', ac_type)
fvortp_sh = np.fft.fftshift(fvortp, axes=0)
fvortm_sh = np.fft.fftshift(fvortm, axes=0)
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

# %%

## change_of_frame

nu0 = -88.6 ## nHz
nu_shift = nu0
ac = find_amplitude_correction_old(ut)
ac = (ac+ac[:,:,::-1])/2.
M = np.fft.fftfreq(up.shape[-1], 1/up.shape[-1])
frame_shift = np.exp(1j*M[None,:]*(2*np.pi*(nu_shift)*1e-9*(t*365.25*24*3600))[:,None])[:,None,None,:]

vp = (np.nan_to_num(vort) + np.nan_to_num(vort)[:,:,::-1,:]) / 2
fvp = np.fft.fft(np.nan_to_num(vp), axis=-1)
fvp = fvp * frame_shift
fvp = np.fft.fft(fvp, axis=0) * ac

vm = (np.nan_to_num(vort) - np.nan_to_num(vort)[:,:,::-1,:]) / 2
fvm = np.fft.fft(np.nan_to_num(vm), axis=-1)
fvm = fvm * frame_shift
fvm = np.fft.fft(fvm, axis=0) * ac

fvp_sh = np.fft.fftshift(fvp, axes=0)
fvm_sh = np.fft.fftshift(fvm, axes=0)

# %%

lat_hml = (abs(lat)<=75) & (abs(lat)>=60)
fig, ax = plt.subplots(1,2, figsize=(8, 4), sharey=True)

ax[0].plot(freq_sh, 1e15* np.nanmean(abs(fvortp_sh[:,r_idx,lat_hml,1])**2, axis=(1)) * u_factor, 'b-', label=r'$P^+_1$')#$m=1~\zeta+$')
ax[0].axvline(nu0, color='b', linestyle='--', alpha=0.5)
ax[0].plot(freq_sh, 1e15* np.nanmean(abs(fvortm_sh[:,r_idx,lat_hml,2])**2, axis=(1)) * u_factor *5, 'g-', label=r'$P^-_2$')#$m=2~\zeta-$')
ax[0].axvline(2*nu0, color='g', linestyle='--', alpha=0.5)
ax[0].plot(freq_sh, 1e15* np.nanmean(abs(fvortp_sh[:,r_idx,lat_hml,3])**2, axis=(1)) * u_factor *5, 'r-', label=r'$P^+_3$')#$m=3~\zeta+$')
ax[0].axvline(3*nu0, color='r', linestyle='--', alpha=0.5)
ax[0].annotate('x 5', xy=(2*nu0, 0.8), xytext=(2*nu0+5, 1), fontsize=10)
ax[0].annotate('x 5', xy=(3*nu0, 0.5), xytext=(3*nu0+10, 0.5), fontsize=10)
ax[0].set_ylim(0, 2)
ax[0].set_xlim(-350, 0)
ax[0].set_yticks(np.arange(0, 2.2, 0.5))
ax[0].set_xlabel(r'Frequency, $\nu$ [nHz]', fontsize=14)
# ax[0].set_ylabel(r'$\zeta$ power, $P^\pm_m(\nu)$ [$10^{-15}$s$^{-2}$]')
ax[0].set_ylabel(r'$\zeta^\pm$ power, [$10^{-15}$s$^{-2}$]', fontsize=14)
ax[0].legend(framealpha=1, fontsize=14)
ax[0].tick_params(axis='both', which='major', direction='out', length=6)
ax[0].tick_params(axis='both', which='minor', direction='out', length=3)

ax[1].plot(freq_sh, 1e15* np.nanmean(abs(fvp_sh[:,r_idx,lat_hml,1])**2, axis=(1)) * u_factor, 'b-', label=r'$P^+_1$')#$m=1~\zeta+$')
ax[1].plot(freq_sh, 1e15* np.nanmean(abs(fvm_sh[:,r_idx,lat_hml,2])**2, axis=(1)) * u_factor *5, 'g-', label=r'$P^-_2$')
ax[1].plot(freq_sh, 1e15* np.nanmean(abs(fvp_sh[:,r_idx,lat_hml,3])**2, axis=(1)) * u_factor *5, 'r-', label=r'$P^+_3$')
ax[1].tick_params(axis='both', which='major', direction='out', length=6)
ax[1].tick_params(axis='both', which='minor', direction='out', length=3)
ax[1].set_ylim(0,2)
ax[1].set_xlim(-100, 100)
ax[1].set_xlabel(r'Frequency, $\nu$ [nHz]', fontsize=14)
ax[1].legend(fontsize=14, framealpha=1)

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/vort_1Dpower.pdf', bbox_inches='tight')
plt.show()

# %%

data = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_1.npz')
freq_m1 = [data['nu0']-2*data['gamma'], data['nu0']+2*data['gamma']]
data = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_4.npz')
freq_m2 = [data['nu0']-2*data['gamma'], data['nu0']+2*data['gamma']]
data = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_6.npz')
freq_m3 = [data['nu0']-2*data['gamma'], data['nu0']+2*data['gamma']]
data = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_11.npz')
freq_m8 = [data['nu0']-2*data['gamma'], data['nu0']+2*data['gamma']]

data_m1o = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_2.npz')
freq_m1o = [data_m1o['nu0']-2*data_m1o['gamma'], data_m1o['nu0']+2*data_m1o['gamma']]
data_m2o = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_3.npz')
freq_m2o = [data_m2o['nu0']-2*data_m2o['gamma'], data_m2o['nu0']+2*data_m2o['gamma']]
data_m3o = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_5.npz')
freq_m3o = [data_m3o['nu0']-2*data_m3o['gamma'], data_m3o['nu0']+2*data_m3o['gamma']]


# freq_m1 = [-87-16, -87+16]
# freq_m2 = [-172-60, -172+60]
# freq_m3 = [-265-20, -265+20]
# freq_m8 = [-112-30, -112+30]
freq = calculate_frequency(DT, dtt)
dfreq = abs(np.diff(freq)[0])

freq_filt_m1 = (freq >= freq_m1[0]) & (freq <= freq_m1[1])
freq_filt_m2 = (freq >= freq_m2[0]) & (freq <= freq_m2[1])
freq_filt_m3 = (freq >= freq_m3[0]) & (freq <= freq_m3[1])
freq_filt_m8 = (freq >= freq_m8[0]) & (freq <= freq_m8[1])

freq_filt_m1o = (freq >= freq_m1o[0]) & (freq <= freq_m1o[1])
freq_filt_m2o = (freq >= freq_m2o[0]) & (freq <= freq_m2o[1])
freq_filt_m3o = (freq >= freq_m3o[0]) & (freq <= freq_m3o[1])

bg_lim = 200
freq_m1_bg = (freq >= freq_m1[0]-bg_lim) & (freq <= freq_m1[1]+bg_lim) & ~freq_filt_m1
freq_m2_bg = (freq >= freq_m2[0]-bg_lim) & (freq <= freq_m2[1]+bg_lim) & ~freq_filt_m2
freq_m3_bg = (freq >= freq_m3[0]-bg_lim) & (freq <= freq_m3[1]+bg_lim) & ~freq_filt_m3
freq_m8_bg = (freq >= freq_m8[0]-bg_lim) & (freq <= freq_m8[1]+bg_lim) & ~freq_filt_m8

freq_m1o_bg = (freq >= freq_m1o[0]-bg_lim) & (freq <= freq_m1o[1]+bg_lim) & ~freq_filt_m1o
freq_m2o_bg = (freq >= freq_m2o[0]-bg_lim) & (freq <= freq_m2o[1]+bg_lim) & ~freq_filt_m2o
freq_m3o_bg = (freq >= freq_m3o[0]-bg_lim) & (freq <= freq_m3o[1]+bg_lim) & ~freq_filt_m3o

t_cm = []
m1_hl_vort, m1_hl_bg = [], []
m2_hl_vort, m2_hl_bg = [], []
m3_hl_vort, m3_hl_bg = [], []
m3_eq_vort, m3_eq_bg = [], []
m8_eq_vort, m8_eq_bg = [], []

m1o_hl_vort, m1o_hl_bg = [], []
m2o_hl_vort, m2o_hl_bg = [], []
m3o_hl_vort, m3o_hl_bg = [], []

j = 0
while (True):
    _c = np.ones_like(t) * np.nan
    _c[j*dt:j*dt+DT] = 1.
    if np.nansum(_c)!=DT:
        break
    t_cm.append(np.nanmean(t[j*dt:j*dt+DT]))
    vort_c = vort[j*dt:j*dt+DT]
    fvortp_c = calculate_fft_custom_window(vort_c, '+', ac_type)
    fvortm_c = calculate_fft_custom_window(vort_c, '-', ac_type)

    ## compute the background outside the mode filtering range and remove its median from each bin of power considered mode power
    m1_hl_vort.append(np.mean(abs(fvortp_c[freq_filt_m1][:,r_idx,lat_hl,1])**2 * u_factor) * np.sum(freq_filt_m1) * dfreq)
    m1_hl_bg.append(np.median(abs(fvortp_c[freq_m1_bg][:,r_idx,lat_hl,1])**2 * u_factor) * np.sum(freq_filt_m1) * dfreq)
    m2_hl_vort.append(np.mean(abs(fvortm_c[freq_filt_m2][:,r_idx,lat_hl,2])**2 * u_factor) * np.sum(freq_filt_m2) * dfreq)
    m2_hl_bg.append(np.median(abs(fvortm_c[freq_m2_bg][:,r_idx,lat_hl,2])**2 * u_factor) * np.sum(freq_filt_m2) * dfreq)
    m3_hl_vort.append(np.mean(abs(fvortp_c[freq_filt_m3][:,r_idx,lat_hl,3])**2 * u_factor) * np.sum(freq_filt_m3) * dfreq)
    m3_hl_bg.append(np.median(abs(fvortp_c[freq_m3_bg][:,r_idx,lat_hl,3])**2 * u_factor) * np.sum(freq_filt_m3) * dfreq)
    m3_eq_vort.append(np.mean(abs(fvortp_c[freq_filt_m3][:,r_idx,lat_eq,3])**2 * u_factor) * np.sum(freq_filt_m3) * dfreq)
    m3_eq_bg.append(np.median(abs(fvortp_c[freq_m3_bg][:,r_idx,lat_eq,3])**2 * u_factor) * np.sum(freq_filt_m3) * dfreq)
    m8_eq_vort.append(np.mean(abs(fvortp_c[freq_filt_m8][:,r_idx,lat_eq,8])**2 * u_factor) * np.sum(freq_filt_m8) * dfreq)
    m8_eq_bg.append(np.median(abs(fvortp_c[freq_m8_bg][:,r_idx,lat_eq,8])**2 * u_factor) * np.sum(freq_filt_m8) * dfreq)

    m1o_hl_vort.append(np.mean(abs(fvortm_c[freq_filt_m1o][:,r_idx,lat_hl,1])**2 * u_factor) * np.sum(freq_filt_m1o) * dfreq)
    m1o_hl_bg.append(np.median(abs(fvortm_c[freq_m1o_bg][:,r_idx,lat_hl,1])**2 * u_factor) * np.sum(freq_filt_m1o) * dfreq)
    m2o_hl_vort.append(np.mean(abs(fvortp_c[freq_filt_m2o][:,r_idx,lat_hl,2])**2 * u_factor) * np.sum(freq_filt_m2o) * dfreq)
    m2o_hl_bg.append(np.median(abs(fvortp_c[freq_m2o_bg][:,r_idx,lat_hl,2])**2 * u_factor) * np.sum(freq_filt_m2o) * dfreq)
    m3o_hl_vort.append(np.mean(abs(fvortm_c[freq_filt_m3o][:,r_idx,lat_hl,3])**2 * u_factor) * np.sum(freq_filt_m3o) * dfreq)
    m3o_hl_bg.append(np.median(abs(fvortm_c[freq_m3o_bg][:,r_idx,lat_hl,3])**2 * u_factor) * np.sum(freq_filt_m3o) * dfreq)
    j += 1

m1_hl_vort = np.array(m1_hl_vort)
m2_hl_vort = np.array(m2_hl_vort)
m3_hl_vort = np.array(m3_hl_vort)
m3_eq_vort = np.array(m3_eq_vort)
m8_eq_vort = np.array(m8_eq_vort)
m1_hl_bg = np.array(m1_hl_bg)
m2_hl_bg = np.array(m2_hl_bg)
m3_hl_bg = np.array(m3_hl_bg)
m3_eq_bg = np.array(m3_eq_bg)
m8_eq_bg = np.array(m8_eq_bg)
t_cm = np.array(t_cm)

m1o_hl_vort = np.array(m1o_hl_vort)
m2o_hl_vort = np.array(m2o_hl_vort)
m3o_hl_vort = np.array(m3o_hl_vort)
m1o_hl_bg = np.array(m1o_hl_bg)
m2o_hl_bg = np.array(m2o_hl_bg)
m3o_hl_bg = np.array(m3o_hl_bg)

m1_hl_vort_clean = m1_hl_vort - m1_hl_bg
m2_hl_vort_clean = m2_hl_vort - m2_hl_bg
m3_hl_vort_clean = m3_hl_vort - m3_hl_bg
m3_eq_vort_clean = m3_eq_vort - m3_eq_bg
m8_eq_vort_clean = m8_eq_vort - m8_eq_bg

m1o_hl_vort_clean = m1o_hl_vort - m1o_hl_bg
m2o_hl_vort_clean = m2o_hl_vort - m2o_hl_bg
m3o_hl_vort_clean = m3o_hl_vort - m3o_hl_bg

# %%
j = 0
n_cm = []
while (True):
    _c = np.ones_like(t) * np.nan
    _c[j*dt:j*dt+DT] = 1.
    if np.nansum(_c)!=DT:
        break
    t_ss_s, t_ss_e = t[j*dt], t[j*dt+DT]
    n_ss_c = n_ss[(t_ss>=t_ss_s) & (t_ss<t_ss_e)]
    n_cm.append(np.mean(n_ss_c))
    j += 1

n_cm = np.array(n_cm)

# %%

plt.figure(figsize=(5,2))
plt.plot(t_ss, n_ss, 'k-')
plt.xlim(t.min(), t.max())
plt.ylim(0, 200)
plt.axvline(t[6*dt], color='b', linestyle='-')
plt.axvline(t[6*dt+DT], color='b', linestyle='-')
plt.axvline(t[11*dt], color='r', linestyle='-')
plt.axvline(t[11*dt+DT], color='r', linestyle='-')
plt.xticks(np.arange(2015, 2026, 5))
plt.xlabel('Time [year]')

# %%

# import glob, os
# ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/hmi_rda_05_new_300*.npz')
# ffiles = sorted(ffiles, key=os.path.getmtime)
# # ffiles = ffiles[-5:] + ffiles[:-5] ##temporary fix to move last 5 files to top
# print(ffiles[0], '\n', np.load(ffiles[0]).files)
# for f in ffiles:
#     # print(f[-16:-4])
#     data = np.load(f)
#     beta = data['B']/data['A']
#     gamma = data['gamma']
#     dfreq = abs(freq[0] - freq[1])
#     nu_err = np.sqrt(1+beta) * (np.sqrt(1+beta) + np.sqrt(beta))**3 * (gamma * dfreq) / (4*np.pi)
#     print(f[-16:-4], f'{nu_err:.2f} nHz, {gamma/dfreq}')

# %%

fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(5.5, 8), sharex=True, sharey=True)

ax[0].plot(t_cm, m1_hl_vort_clean * 1e15, label='$E^+_1$', marker='o')
ax[0].plot(t_cm, m2_hl_vort_clean * 1e15 * 2, label='$2E^-_2$', marker='o')
ax[0].plot(t_cm, m3_hl_vort_clean * 1e15 * 8, label='$8E^+_3$', marker='o')
ax[0].set_ylabel('Vorticity power, $E^\pm_m$ ($10^{-15}$ s$^{-2}$)')
ax[0].legend(ncol=3, loc='lower left', framealpha=0, borderpad=0)
# plt.ylim(bottom=0)
ax[0].set_ylim(0, 1.1*np.nanmax(m1_hl_vort_clean * 1e15))
ax[0].tick_params(axis='both', which='major', direction='out', length=7, width=1)
ax[0].tick_params(axis='both', which='minor', direction='out', length=4)
ax[0].text(0.02, 0.95, '(a)', transform=ax[0].transAxes, fontsize=16, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5, edgecolor='none'))

ax2 = ax[0].twinx()
ax2.plot(t_cm, n_cm, 'k-', label='SSN', alpha=0.5)
ax2.set_ylabel('Sunspot number (SSN)')
ax2.legend(loc='lower right', framealpha=0, borderpad=0)
ax2.set_ylim(0, 1.1*np.nanmax(n_cm))
ax2.tick_params(axis='both', which='major', direction='out', length=7, width=1)
ax2.tick_params(axis='both', which='minor', direction='out', length=4)

ax[0].set_title(r'$E^\pm_m$ for $m=1,2,3$ modes, $60^\circ\leq|\lambda|\leq 75^\circ$', pad=15)


ax[1].plot(t_cm, m1o_hl_vort_clean * 1e15 *6, label='$6E^-_1$', marker='s')
ax[1].plot(t_cm, m2o_hl_vort_clean * 1e15 *2, label='$2E^+_2$', marker='s')
ax[1].plot(t_cm, m3o_hl_vort_clean * 1e15 *4, label='$4E^-_3$', marker='s')
ax[1].set_ylabel('Vorticity power, $E^\pm_m$ ($10^{-15}$ s$^{-2}$)')
ax[1].legend(ncol=3, loc='lower left', framealpha=0, borderpad=0)
ax[1].tick_params(axis='both', which='major', direction='out', length=7, width=1)
ax[1].tick_params(axis='both', which='minor', direction='out', length=4)
ax[1].text(0.02, 0.95, '(b)', transform=ax[1].transAxes, fontsize=16, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5, edgecolor='none'))
ax2 = ax[1].twinx()
ax2.plot(t_cm, n_cm, 'k-', label='SSN', alpha=0.5)
ax2.set_ylabel('Sunspot number (SSN)')
ax2.legend(loc='lower right', framealpha=0, borderpad=0)
ax2.set_ylim(0, 1.1*np.nanmax(n_cm))
ax2.tick_params(axis='both', which='major', direction='out', length=7, width=1)
ax2.tick_params(axis='both', which='minor', direction='out', length=4)

ax[1].set_xlim(t.min(), t.max())
ax[1].set_xlabel('Year')
ax[1].set_xticks(np.arange(2011, 2025+1, 4))

plt.savefig('/scratch/seismo/mandowara/2025_07/m3_powervst_o.pdf', bbox_inches='tight')
plt.savefig('/scratch/seismo/mandowara/2025_07/m3_powervst_o.png', bbox_inches='tight', dpi=300)
# %% ## ALL together

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(6, 6), sharex=True, sharey=True)

factors = [1, 2, 8, 6, 2, 4]

ax.plot(t_cm, m1_hl_vort_clean * 1e15 *factors[0], label='$' + str(factors[0]) + 'E^+_1$', marker='o')
ax.errorbar(t_cm, m1_hl_vort_clean * 1e15 *factors[0], yerr=m1_hl_bg * 1e15 *factors[0], fmt='o', color='C0', alpha=0.5)
ax.plot(t_cm, m2_hl_vort_clean * 1e15 *factors[1], label='$' + str(factors[1]) + 'E^-_2$', marker='o')
ax.errorbar(t_cm, m2_hl_vort_clean * 1e15 *factors[1], yerr=m2_hl_bg * 1e15 *factors[1], fmt='o', color='C1', alpha=0.5)
ax.plot(t_cm, m3_hl_vort_clean * 1e15 *factors[2], label='$' + str(factors[2]) + 'E^+_3$', marker='o')
ax.errorbar(t_cm, m3_hl_vort_clean * 1e15 *factors[2], yerr=m3_hl_bg * 1e15 *factors[2], fmt='o', color='C2', alpha=0.5)
ax.plot(t_cm, m1o_hl_vort_clean * 1e15 *factors[3], label='$' + str(factors[3]) + 'E^-_1$', marker='s')
ax.errorbar(t_cm, m1o_hl_vort_clean * 1e15 *factors[3], yerr=m1o_hl_bg * 1e15 *factors[3], fmt='s', color='C3', alpha=0.5)
ax.plot(t_cm, m2o_hl_vort_clean * 1e15 *factors[4], label='$' + str(factors[4]) + 'E^+_2$', marker='s')
ax.errorbar(t_cm, m2o_hl_vort_clean * 1e15 *factors[4], yerr=m2o_hl_bg * 1e15 *factors[4], fmt='s', color='C4', alpha=0.5)
ax.plot(t_cm, m3o_hl_vort_clean * 1e15 *factors[5], label='$' + str(factors[5]) + 'E^-_3$', marker='s')
ax.errorbar(t_cm, m3o_hl_vort_clean * 1e15 *factors[5], yerr=m3o_hl_bg * 1e15 *factors[5], fmt='s', color='C5', alpha=0.5)
ax.set_ylabel('Vorticity power, $E^\pm_m$ ($10^{-15}$ s$^{-2}$)')
ax.legend(ncol=3, loc='lower left', framealpha=0, borderpad=0)
# plt.ylim(bottom=0)
ax.set_ylim(0, 1.1*np.nanmax(m1_hl_vort_clean * 1e15))
ax.tick_params(axis='both', which='major', direction='out', length=7, width=1)
ax.tick_params(axis='both', which='minor', direction='out', length=4)
ax.text(0.02, 0.95, '(a)', transform=ax.transAxes, fontsize=16, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5, edgecolor='none'))

ax2 = ax.twinx()
ax2.plot(t_cm, n_cm, 'k-', label='SSN', alpha=0.5)
ax2.set_ylabel('Sunspot number (SSN)')
ax2.legend(loc='lower right', framealpha=0, borderpad=0)
ax2.set_ylim(0, 1.1*np.nanmax(n_cm))
ax2.tick_params(axis='both', which='major', direction='out', length=7, width=1)
ax2.tick_params(axis='both', which='minor', direction='out', length=4)

ax.set_title(r'$E^\pm_m$ for $1\leq m\leq 3$ modes, $60^\circ\leq|\lambda|\leq 75^\circ$', pad=15)


# plt.savefig('/scratch/seismo/mandowara/2025_07/m3_powervst_o1.pdf', bbox_inches='tight')
# %%
