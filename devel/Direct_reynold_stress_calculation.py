# %%
# plots for paper, import packages
# plot_new_test.ipynb

import json
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator
from scipy.interpolate import interp1d

from inertial_mode.pipeline_v2 import (calculate_fft, calculate_frequency,
                                       expand_grid_all_lats, freq_filter,
                                       read_flowmaps)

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

# %%
with open('/scratch/seismo/mandowara/dwn/files_from_zc/activity-range.json') as f:
    act_range = json.load(f)
list(act_range['upper'])
# plt.plot(np.asarray(act_range['upper']['ellipse_nu'])-456.1, act_range['upper']['ellipse_lat'], 'k-', linewidth=1)
# plt.plot(np.asarray(act_range['lower']['ellipse_nu'])-456.1, act_range['lower']['ellipse_lat'], 'k-', linewidth=1)

# %%
# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'#'gong_rda_15_new'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)

##### Uncomment as per requirement #####
##### for full time period
# fname = '/scratch/seismo/mandowara/2025_07/reynolds_stress_m1-14.pdf'
##### for quiet period
# t_mask = (t>=2018) & (t<=2021)
# up, ut, t = up[t_mask], ut[t_mask], t[t_mask]
# fname = '/scratch/seismo/mandowara/2025_07/reynolds_stress_m1-14_quiet.pdf'
##### for active period
t_mask = (t>=2012) & (t<=2015)
up, ut, t = up[t_mask], ut[t_mask], t[t_mask]
fname = '/scratch/seismo/mandowara/2025_07/reynolds_stress_m1-14_active.pdf'

_title = '$\\sum_{m=1}^{14}\\Re(u_\\phi^* u_\\theta)$, '+f'${int(t.min())}-{int(t.max())}$'
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
print(int(t.min()), int(t.max()))

# %%
fup = calculate_fft(up, 'old2')
fut = calculate_fft(ut, 'old2')
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
fup_sh = np.fft.fftshift(fup, axes=0)
fut_sh = np.fft.fftshift(fut, axes=0)

# %%
# m = 1
# plt.figure(figsize=(8, 6))
# plt.pcolormesh(freq_sh, lat, np.abs(fup_sh[:,r_idx,:,m].T)**2 * u_factor, cmap='Greys', shading='auto', vmin=0, vmax=5)
# plt.colorbar(label='$u_\\phi$ Power (m/s)$^2$nHz$^{-1}$')
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Latitude (degrees)')
# plt.title('Power Spectrum of $u_\\phi$, m ='+ str(m))
# plt.xlim(-300,100)
# plt.tight_layout()

# plt.figure(figsize=(8, 6))
# plt.pcolormesh(freq_sh, lat, np.abs(fut_sh[:,r_idx,:,m].T)**2 * u_factor, cmap='Greys', shading='auto', vmin=0, vmax=2)
# plt.colorbar(label='$u_\\theta$ Power (m/s)$^2$nHz$^{-1}$')
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Latitude (degrees)')
# plt.title('Power Spectrum of $u_\\theta$, m ='+ str(m))
# plt.xlim(-300,100)
# plt.tight_layout()

# %%
rs = np.conjugate(fup_sh)*fut_sh/2.
dfreq = np.abs(freq_sh[1] - freq_sh[0])
# rs = (fup_sh.real*fut_sh.real + fup_sh.imag*fut_sh.imag)/2.

# %%
m =1
# plt.figure(figsize=(8, 6))
# plt.pcolormesh(freq_sh, lat, np.abs(rs[:,r_idx,:,m].T) * u_factor, cmap='Greys', shading='auto', vmin=0, vmax=2)
# plt.colorbar(label='$u_\\phi^* u_\\theta$ Power (m/s)$^2$nHz$^{-1}$')
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Latitude (degrees)')
# # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
# plt.xlim(-300,100)

freq_focus = freq_filter(freq_sh, [-300, -60])

for m in range(1, 11):
    plt.figure(figsize=(8, 6))
    # _vm = 0.9 * np.max(abs(rs.real[freq_focus, r_idx, :, m])) * u_factor
    _vm = 0.03
    plt.pcolormesh(freq_sh, lat, rs.real[:,r_idx,:,m].T * u_factor, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
    plt.colorbar()
    plt.title(f'$\Re(u_\\phi^* u_\\theta)$, $m={m}$, (m/s)$^2$nHz$^{-1}$')
    plt.xlabel('Frequency (nHz)')
    plt.ylabel('Latitude (degrees)')
    plt.ylim(-90, 90)

    plt.plot(np.asarray(act_range['upper']['ellipse_nu'])-456.1, act_range['upper']['ellipse_lat'], 'k-', linewidth=1)
    plt.plot(np.asarray(act_range['lower']['ellipse_nu'])-456.1, act_range['lower']['ellipse_lat'], 'k-', linewidth=1)

    # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
    plt.xlim(-300*m,100*m)
    plt.axvline(0, color='k', linestyle='--', linewidth=0.5)
    plt.tight_layout()

# plt.figure(figsize=(8, 6))
# plt.pcolormesh(freq_sh, lat, rs.imag[:,r_idx,:,m].T * u_factor, cmap='seismic', shading='auto', vmin=-2, vmax=2)
# plt.colorbar(label='$\Im(u_\\phi^* u_\\theta)$ Power (m/s)$^2$nHz$^{-1}$')
# plt.xlabel('Frequency (nHz)')
# plt.ylabel('Latitude (degrees)')
# # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
# plt.xlim(-300,100)
# plt.tight_layout()

# %%
nu1 = [-86.88, -88.47, -37, -37, -12]
nu2 = [-171, -151, -61, -12, -73, -24, 0]
nu0 = [-86.88, -88.47, -172.38, -224.66, -153.64, -264.94, -207.38, -172.42, -137.2, -127.71, -112.86, -104.57, -105.3, -82.46, -87.63, -68.16]

# %%
# freq_focus = freq_filter(freq_sh, [-300, 100])
# # rs_sym = (rs-rs[:,:,::-1])/2.

# for m in range(1, 11):
#     plt.figure(figsize=(8, 6))
#     # _vm = 0.9 * np.max(abs(rs.real[freq_focus, r_idx, :, m])) * u_factor
#     _vm =1

#     norm = np.nanmax(abs(rs_sym.real[freq_focus,r_idx,:,m]*u_factor),axis=0)
#     rs_norm = np.outer(np.ones(nt), norm)
#     # plt.plot(lat, norm)
#     # plt.grid(True)
#     # plt.ylim(bottom=0,top=norm[lat==80.])
#     plt.figure()
#     plt.pcolormesh(freq_sh, lat, (rs_sym.real[:,r_idx,:,m]*u_factor/rs_norm).T, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
#     plt.axvline(nu0[m-1], color='k', linestyle='--', linewidth=0.5)
#     plt.colorbar()
#     plt.yticks(np.arange(-90, 91, 15))
#     plt.grid(True)
#     plt.axvline(0, color='k', linestyle='--', linewidth=0.5)
#     # for nu in nu2:
#     #     plt.axvline(nu, color='k', linestyle='-', linewidth=0.5)
#     plt.title(f'$\Re(u_\\phi^* u_\\theta)$, $m={m}$, (m/s)$^2$nHz$^{-1}$')
#     plt.xlabel('Frequency (nHz)')
#     plt.ylabel('Latitude (degrees)')
#     plt.ylim(-90, 90)
#     # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
#     plt.xlim(-300*m,100*m)
#     plt.tight_layout()
#     # plt.axvline(-86+31, color='k', linestyle='--', linewidth=0.5)
#     # plt.axvline(-86-31, color='k', linestyle='--', linewidth=0.5)

# # plt.figure(figsize=(8, 6))
# # plt.pcolormesh(freq_sh, lat, rs.imag[:,r_idx,:,m].T * u_factor, cmap='seismic', shading='auto', vmin=-2, vmax=2)
# # plt.colorbar(label='$\Im(u_\\phi^* u_\\theta)$ Power (m/s)$^2$nHz$^{-1}$')
# # plt.xlabel('Frequency (nHz)')
# # plt.ylabel('Latitude (degrees)')
# # # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
# # plt.xlim(-300,100)
# # plt.tight_layout()

# %%
## high res diffrot profile for critical latitude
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

# %%
# from scipy.interpolate import RegularGridInterpolator
# from matplotlib.patches import Ellipse



# freq_focus = freq_filter(freq_sh, [-300, 100])
# # rs_sym = (rs-rs[:,:,::-1])/2.

# for m in range(1, 11):
#     plt.figure(figsize=(8, 6))
#     # _vm = 0.9 * np.max(abs(rs.real[freq_focus, r_idx, :, m])) * u_factor
#     _vm =1
#     ellipse1 = Ellipse(xy=(0, 15), width=m*40, height=30, angle=0, edgecolor='k', facecolor='none', linestyle='-', linewidth=1)
#     ellipse2 = Ellipse(xy=(0,-15), width=m*40, height=30, angle=0, edgecolor='k', facecolor='none', linestyle='-', linewidth=1)

#     norm = np.nanmax(abs(rs_sym.real[freq_focus,r_idx,:,m]*u_factor),axis=0)
#     rs_norm = np.outer(np.ones(nt), norm)
#     rs_normed = rs_sym.real[:,r_idx,:,m]*u_factor/rs_norm
#     x_new = freq_sh*m
#     rs_intp = interpolate_to_new_grid(rs_sym.real[:,r_idx,:,m]*u_factor, freq_sh, lat, x_new, lat)
#     # freq_sh_intp = interpolate_to_new_grid(np.outer(freq_sh,np.ones_like(lat)), freq_sh, lat, freq_sh*m, lat)[:,0]
#     rs_n_intp = rs_intp/norm[None]
#     # plt.plot(lat, norm)
#     # plt.grid(True)
#     # plt.ylim(bottom=0,top=norm[lat==80.])
#     plt.figure()
#     ax=plt.gca()

#     plt.pcolormesh(x_new, lat, (rs_n_intp).T, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
#     # plt.pcolormesh(freq_sh, lat, (rs_normed).T, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
#     plt.axvline(nu0[m-1], color='k', linestyle='--', linewidth=0.5)
#     ### rotation rate profile
#     plt.plot(m*(om[r_095, :]-456.1), latMesh, c='orange', alpha=0.5)
#     plt.plot(m*(om[r_095, :]-456.1),-latMesh, c='orange', alpha=0.5)
#     plt.plot(m*(om[r_surf, :]-456.1), latMesh, c='orange', ls='--', alpha=0.5)
#     plt.plot(m*(om[r_surf, :]-456.1),-latMesh, c='orange', ls='--', alpha=0.5)
#     ### ELLIPSES
#     ax.add_patch(ellipse1)
#     ax.add_patch(ellipse2)
#     plt.colorbar()
#     plt.yticks(np.arange(-90, 91, 15))
#     plt.grid(True)
#     plt.axvline(0, color='k', linestyle='--', linewidth=0.5)
#     # for nu in nu2:
#     #     plt.axvline(nu, color='k', linestyle='-', linewidth=0.5)
#     plt.title(f'$\Re(u_\\phi^* u_\\theta)$, $m={m}$, (m/s)$^2$nHz$^{-1}$')
#     plt.xlabel('Frequency (nHz)')
#     plt.ylabel('Latitude (degrees)')
#     plt.ylim(-90, 90)
#     # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
#     plt.xlim(-300*m,100*m)
#     plt.xticks(m*np.asarray([-300,-200,-100,0,100]))
#     plt.tight_layout()
#     # plt.axvline(-86+31, color='k', linestyle='--', linewidth=0.5)
#     # plt.axvline(-86-31, color='k', linestyle='--', linewidth=0.5)

# %%
freq_focus = freq_filter(freq_sh, [-300, 100])
rs_sym = rs

RS_M_FF = 0
fig,ax = plt.subplots(ncols=2,nrows=7,figsize=(8, 20), sharey=True)
ax = ax.ravel()
for m in range(1, 15):
    j = m-1
    # _vm = 0.9 * np.max(abs(rs.real[freq_focus, r_idx, :, m])) * u_factor
    _vm =1
    # ellipse1 = Ellipse(xy=(0, 15), width=m*40, height=30, angle=0, edgecolor='k', facecolor='none', linestyle='-', linewidth=1)
    # ellipse2 = Ellipse(xy=(0,-15), width=m*40, height=30, angle=0, edgecolor='k', facecolor='none', linestyle='-', linewidth=1)

    norm = np.nanmax(abs(rs_sym.real[freq_focus,r_idx,:,m]*u_factor),axis=0)
    norm[:] = 1.
    rs_norm = np.outer(np.ones(nt), norm)
    rs_normed = rs_sym.real[:,r_idx,:,m]*u_factor/rs_norm
    x_new = freq_sh*m
    rs_intp = interpolate_to_new_grid(rs_sym.real[:,r_idx,:,m]*u_factor, freq_sh, lat, x_new, lat)
    # freq_sh_intp = interpolate_to_new_grid(np.outer(freq_sh,np.ones_like(lat)), freq_sh, lat, freq_sh*m, lat)[:,0]
    rs_n_intp = rs_intp/norm[None]
    ### bin in latitude
    rs_nintp_blat = rs_n_intp[:,abs(lat)>0].reshape(rs_intp.shape[0], (nlat-1)//2, 2).mean(axis=2)
    # fig,ax = plt.subplots(ncols=2,nrows=1,figsize=(10, 5), sharey=True)
    # ax[1].plot(norm, lat)
    # ax[1].grid(True)
    # # ax[1].set_xlim(left=0,right=norm[lat==80.])
    # # ax[1].set_xlim(left=0, right=0.05)
    # ax[1].set_ylim(-90,90)

    # mesh = ax[0].pcolormesh(x_new, lat[1::2], (rs_nintp_blat).T, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
    # plt.pcolormesh(x_new, lat, (rs_n_intp).T, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
    # mesh = ax[0].pcolormesh(freq_sh, lat, (rs_normed).T, cmap='bwr', shading='auto', vmin=-_vm, vmax=_vm)
    # mesh = ax[0].pcolormesh(freq_sh, lat, (rs.real[:,r_idx,:,m]*u_factor).T, cmap='bwr', shading='auto', vmin=-0.05, vmax=0.05)
    # ax[j].axvline(nu0[m-1], color='k', linestyle='--', linewidth=0.5)
    ### rotation rate profile
    ax[j].plot(m*(om[r_095, :]-456.1), latMesh, c='k', alpha=0.7)
    ax[j].plot(m*(om[r_095, :]-456.1),-latMesh, c='k', alpha=0.7)
    ax[j].plot(m*(om[r_surf, :]-456.1), latMesh, c='k', ls='--', alpha=0.7)
    ax[j].plot(m*(om[r_surf, :]-456.1),-latMesh, c='k', ls='--', alpha=0.7)
    ax[j].plot((m-1)*(om[r_095, :]-456.1)-431, latMesh, c='k', alpha=0.7)
    ax[j].plot((m-1)*(om[r_095, :]-456.1)-431,-latMesh, c='k', alpha=0.7)
    ax[j].plot((m-1)*(om[r_surf, :]-456.1)-431, latMesh, c='k', ls='--', alpha=0.7)
    ax[j].plot((m-1)*(om[r_surf, :]-456.1)-431,-latMesh, c='k', ls='--', alpha=0.7)

    FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
    omega_cut = 0.5*(m*(om[r_surf, :]-456.1)+(m-1)*(om[r_surf, :]-456.1)-431)
    omega_cut = np.concatenate((omega_cut[:-1], omega_cut[::-1]))
    lat_mesh = np.concatenate((latMesh[:-1], -latMesh[::-1]))
    omega_cut_intp = interp1d(lat_mesh, omega_cut, kind='cubic')
    omega_cut_intp = omega_cut_intp(lat)
    mask_1 = FREQ_SH>omega_cut_intp[None]

    omega_cut = 0.5*(m*(om[r_surf, :]-456.1)+(m+1)*(om[r_surf, :]-456.1)+431)
    omega_cut = np.concatenate((omega_cut[:-1], omega_cut[::-1]))
    lat_mesh = np.concatenate((latMesh[:-1], -latMesh[::-1]))
    omega_cut_intp = interp1d(lat_mesh, omega_cut, kind='cubic')
    omega_cut_intp = omega_cut_intp(lat)
    mask_2 = FREQ_SH<omega_cut_intp[None]


    rs_copy = rs.copy()
    rs_copy[:,r_idx,:,m][~mask_1] = 0
    rs_copy[:,r_idx,:,m][~mask_2] = 0
    rs_m_ff = rs_copy.real[:,r_idx,:,m] * u_factor
    RS_M_FF += rs_m_ff
    mesh = ax[j].pcolormesh(freq_sh, lat, rs_m_ff.T, cmap='bwr', shading='auto', vmin=-0.05, vmax=0.05)
    ### ELLIPSES
    # ax[j].add_patch(ellipse1)
    # ax[j].add_patch(ellipse2)
    ax[j].plot(m*(np.asarray(act_range['upper']['ellipse_nu'])-456.1), act_range['upper']['ellipse_lat'], 'k-', linewidth=1)
    ax[j].plot(m*(np.asarray(act_range['lower']['ellipse_nu'])-456.1), act_range['lower']['ellipse_lat'], 'k-', linewidth=1)

    plt.colorbar(mesh, ax=ax[j],location='left')
    ax[j].set_yticks(np.arange(-90, 91, 15))
    ax[j].grid(True)
    ax[j].axvline(0, color='k', linestyle='--', linewidth=0.5)
    # for nu in nu2:
    #     plt.axvline(nu, color='k', linestyle='-', linewidth=0.5)
    ax[j].set_title(f'$\Re(u_\\phi^* u_\\theta)$, $m={m}$, (m/s)$^2$nHz$^{-1}$')
    ax[j].set_xlabel('Frequency (nHz)')
    ax[j].set_ylabel('Latitude (degrees)')
    ax[j].set_ylim(-90, 90)
    # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
    ax[j].set_xlim(-300*m,100*m)
    ax[j].set_xticks(m*np.asarray([-300,-200,-100,0,100]))
    ax[j].yaxis.tick_right()
    ax[j].yaxis.set_label_position('right')
    plt.tight_layout()
    # plt.axvline(-86+31, color='k', linestyle='--', linewidth=0.5)
    # plt.axvline(-86-31, color='k', linestyle='--', linewidth=0.5)

# %% [markdown]
# ## Main plot of total unfiltered Reynolds stresses

# %%
# %matplotlib tk
plt.figure(figsize=(6,5))
NT_b = 4
_vm= 0.1
rs_all = RS_M_FF[:,abs(lat)>0].reshape(rs_intp.shape[0], (nlat-1)//4, 4).mean(axis=2)
lat_bin = lat[abs(lat)>0].reshape((nlat-1)//4, 4).mean(axis=1)

if (t.max()-t.min()) > 10:
    dtb = rs_all.shape[0]%NT_b
    rs_all = rs_all[dtb:,:].reshape((rs_all.shape[0]-dtb)//NT_b, NT_b, rs_all.shape[1]).mean(axis=1)
    freq_sh_bin = freq_sh[dtb:].reshape((nt-dtb)//NT_b, NT_b).mean(axis=1)
    plt.pcolormesh(freq_sh_bin, lat_bin, rs_all.T, cmap='bwr', shading='auto', vmax=_vm, vmin=-_vm, rasterized=True)
else:
    plt.pcolormesh(freq_sh, lat_bin, rs_all.T, cmap='bwr', shading='auto', vmax=_vm, vmin=-_vm, rasterized=True)

plt.plot(np.asarray(act_range['upper']['ellipse_nu'])-456.1, act_range['upper']['ellipse_lat'], 'k-', linewidth=1)
plt.plot(np.asarray(act_range['lower']['ellipse_nu'])-456.1, act_range['lower']['ellipse_lat'], 'k-', linewidth=1)

plt.plot((om[r_surf, :]-456.1), latMesh, c='k', ls='--', alpha=0.7)
plt.plot((om[r_surf, :]-456.1),-latMesh, c='k', ls='--', alpha=0.7)

plt.xlim(-600,300)
plt.ylim(-90,90)
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude')
plt.title(_title)
plt.yticks(np.arange(-90, 91, 30))
plt.gca().set_yticklabels([f'${int(y)}\\degree$' for y in np.arange(-90, 91, 30)])
plt.gca().set_xticklabels([f'${int(x)}$' for x in plt.gca().get_xticks()])
plt.minorticks_on()
plt.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True, direction='in')

cb=plt.colorbar(label='[m$^2$s$^{-2}$nHz$^{-1}$]')
cb.ax.set_yticklabels([f'${np.round(x,3)}$' for x in cb.ax.get_yticks()])

plt.savefig(fname, dpi=300, bbox_inches='tight')

# %%
np.savez(f'/scratch/seismo/mandowara/2025_07/direct_rs/drs_{int(t.min())}-{int(t.max())}.npz', freq_sh=freq_sh, lat_bin=lat_bin, rs_all=rs_all, diff_rot=om[r_surf, :]-456.1, latMesh=latMesh)

# %%
# freq_focus = freq_filter(freq_sh, [-300, 100])
# rs_sym = rs

# RS_M_FF = 0
# ax = ax.ravel()
# for m in range(1, 15):
#     j = m-1
#     _vm =1
#     norm = np.nanmax(abs(rs_sym.real[freq_focus,r_idx,:,m]*u_factor),axis=0)
#     norm[:] = 1.
#     rs_norm = np.outer(np.ones(nt), norm)
#     rs_normed = rs_sym.real[:,r_idx,:,m]*u_factor/rs_norm
#     x_new = freq_sh*m
#     rs_intp = interpolate_to_new_grid(rs_sym.real[:,r_idx,:,m]*u_factor, freq_sh, lat, x_new, lat)
#     rs_n_intp = rs_intp/norm[None]
#     ### bin in latitude
#     rs_nintp_blat = rs_n_intp[:,abs(lat)>0].reshape(rs_intp.shape[0], (nlat-1)//2, 2).mean(axis=2)

#     FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
#     omega_cut = 0.5*(m*(om[r_surf, :]-456.1)+(m-1)*(om[r_surf, :]-456.1)-431)
#     omega_cut = np.concatenate((omega_cut[:-1], omega_cut[::-1]))
#     lat_mesh = np.concatenate((latMesh[:-1], -latMesh[::-1]))
#     omega_cut_intp = interp1d(lat_mesh, omega_cut, kind='cubic')
#     omega_cut_intp = omega_cut_intp(lat)
#     mask_1 = FREQ_SH>omega_cut_intp[None]

#     omega_cut = 0.5*(m*(om[r_surf, :]-456.1)+(m+1)*(om[r_surf, :]-456.1)+431)
#     omega_cut = np.concatenate((omega_cut[:-1], omega_cut[::-1]))
#     lat_mesh = np.concatenate((latMesh[:-1], -latMesh[::-1]))
#     omega_cut_intp = interp1d(lat_mesh, omega_cut, kind='cubic')
#     omega_cut_intp = omega_cut_intp(lat)
#     mask_2 = FREQ_SH<omega_cut_intp[None]


#     rs_copy = rs.copy()
#     rs_copy[:,r_idx,:,m][~mask_1] = 0
#     rs_copy[:,r_idx,:,m][~mask_2] = 0
#     rs_m_ff = rs_copy.real[:,r_idx,:,m] * u_factor
#     RS_M_FF += rs_m_ff

# %%
# plt.plot(np.sum(rs_all, axis=0), lat_bin, 'k-', linewidth=2)

# %% [markdown]
# # Last useful

# %%
# omega_cut = np.concatenate((omega_cut, omega_cut[::-1]))
# lat_mesh = np.concatenate((latMesh, -latMesh[::-1]))
# plt.plot(omega_cut, lat_mesh)
# mask_f.shape
# np.unravel_index((rs.real[:,r_idx,:,m][mask_f]), rs.shape)
0.5*(m*(om[r_surf, :]-456.1)+(m-1)*(om[r_surf, :]-456.1)-431)
# np.concatenate((0.5*(m*(om[r_surf, :]-456.1)+(m-1)*(om[r_surf, :]-456.1)-431), 0.5*(m*(om[r_surf, :]-456.1)+(m-1)*(om[r_surf, :]-456.1)-431)[::-1]))
# np.sum(mask_f, axis=0)
omega_cut = 0.5*(m*(om[r_surf, :]-456.1)+(m-1)*(om[r_surf, :]-456.1)-431)
omega_cut = np.concatenate((omega_cut, omega_cut[::-1]))
lat_mesh = np.concatenate((latMesh, -latMesh[::-1]))
# np.interp(lat, lat_mesh, omega_cut)
print(lat, lat_mesh)

# %%
q_sm_total = [8.91281747e-01, 1.47666839e-01, 1.54252179e-01, 2.31218726e-02, 5.86694834e-01, 3.59485820e+00, 1.27654447e+01, 2.44957185e+01, 2.54108738e+01, 1.82047953e+01, 1.31519687e+01, 9.43118651e+00, 4.62742501e+00, 1.89308625e+00, 1.17009624e+00, 8.81038925e-01, 6.23269468e-01, 6.91135348e-01, 7.73967833e-01, 5.48733538e-01, 2.66413755e-01, 1.84873260e-01, -1.86215944e-02, -3.67459445e-01, -4.14200677e-01, -1.98548837e-01, -1.53063553e-01, -5.45638554e-01, -7.85616629e-01, -3.11177596e-01, 3.41070109e-01, 7.92851537e-01, 1.21033177e+00, 1.52803040e+00, 1.36107921e+00, 7.34079945e-01, -5.57766385e-16, -7.34079945e-01, -1.36107921e+00, -1.52803040e+00, -1.21033177e+00, -7.92851537e-01, -3.41070109e-01, 3.11177596e-01, 7.85616629e-01, 5.45638554e-01, 1.53063553e-01, 1.98548837e-01, 4.14200677e-01, 3.67459445e-01, 1.86215944e-02, -1.84873260e-01, -2.66413755e-01, -5.48733538e-01, -7.73967833e-01, -6.91135348e-01, -6.23269468e-01, -8.81038925e-01, -1.17009624e+00, -1.89308625e+00, -4.62742501e+00, -9.43118651e+00, -1.31519687e+01, -1.82047953e+01, -2.54108738e+01, -2.44957185e+01, -1.27654447e+01, -3.59485820e+00, -5.86694834e-01, -2.31218726e-02, -1.54252179e-01, -1.47666839e-01, -8.91281747e-01]
q_total = [0.0, 0.0, 0.0, 0.0, 0.08389571, 4.27516627, 9.50607045, 26.71684011, 22.80957833, 18.12376934, 14.01324958, 8.82835109, 5.08139362, 2.02295466, 1.06855846, 0.65495371, 1.10394718, 0.63943833, 0.59867457, 0.59187533, 0.23021896, 0.16070768, -0.05133351, -0.35507395, -0.46089412, -0.23804251, -0.04074828, -0.59685314, -0.75115367, -0.32402864, 0.40666027, 0.77017565, 1.13222412, 1.59131536, 1.41845604, 0.65376667, 0.0, -0.65376667, -1.41845604, -1.59131536, -1.13222412, -0.77017565, -0.40666027, 0.32402864, 0.75115367, 0.59685314, 0.04074828, 0.23804251, 0.46089412, 0.35507395, 0.05133351, -0.16070768, -0.23021896, -0.59187533, -0.59867457, -0.63943833, -1.10394718, -0.65495371, -1.06855846, -2.02295466, -5.08139362, -8.82835109, -14.01324958, -18.12376934, -22.80957833, -26.71684011, -9.50607045, -4.27516627, -0.08389571, 0.0, 0.0, 0.0, 0.0]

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

# %%
freq_sh_filt = freq_filter(freq_sh, [-300,100])
rs_tot_fdom = np.sum(rs.real[freq_sh_filt,r_idx] * u_factor * dfreq, axis=0)
plt.figure(figsize=(8, 6))
for m in range(1, 11):
    plt.plot(lat, rs_tot_fdom[:,m], label=f'm={m}')
plt.plot(lat, np.sum(rs_tot_fdom[:,1:11], axis=-1), label='Total', color='black')
plt.plot(lat, q_sm_total, label='Mode total', linestyle='--', color='magenta')
# plt.plot(lat, q_total, label='Mode total', linestyle='--', color='magenta')
plt.xlabel('Latitude (degrees)')
plt.ylabel(r'$\sum_\nu \Re (u_\phi^* u_\theta)$ (m/s)$^2$')
plt.title('Total $Q_{\\theta\\phi}$ in frequency range $[-300, 100]$ nHz')
plt.xlim(-90, 90)
plt.tick_params(axis='x', which='both', top=True)  # Show ticks on the top
plt.tick_params(axis='y', which='both', right=True)  # Optionally show ticks on the right
plt.minorticks_on()
plt.grid(which='both', linestyle='--', linewidth=0.7)
plt.legend(ncols=4, fontsize=14)
plt.tight_layout()

# %%
freq_sh_filt = freq_filter(freq_sh, [-300,-60])
rs_tot_fdom = np.sum(rs.real[freq_sh_filt,r_idx] * u_factor * dfreq, axis=0)
plt.figure(figsize=(8, 6))
for m in range(1, 11):
    plt.plot(lat, rs_tot_fdom[:,m], label=f'm={m}')
plt.plot(lat, np.sum(rs_tot_fdom[:,1:11], axis=-1), label='Total', color='black')
plt.plot(lat, q_sm_total, label='Mode total', linestyle='--', color='magenta')
plt.xlabel('Latitude (degrees)')
plt.ylabel(r'$\sum_\nu u_\phi^* u_\theta$ (m/s)$^2$')
plt.title('Total $Q_{\\theta\\phi}$ in frequency range $[-300, -60]$ nHz')
plt.xlim(-90, 90)
plt.tick_params(axis='x', which='both', top=True)  # Show ticks on the top
plt.tick_params(axis='y', which='both', right=True)  # Optionally show ticks on the right
plt.minorticks_on()
plt.grid(which='both', linestyle='--', linewidth=0.7)
plt.legend(ncols=4, fontsize=14)
plt.tight_layout()
