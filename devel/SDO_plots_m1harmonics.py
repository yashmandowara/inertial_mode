# %%
import numpy as np
from inertial_mode.pipeline_v2 import (apply_rotation_factor, calculate_fft,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       compute_lorentz_ln,
                                       concatenate_fourier_transforms,
                                       expand_grid_all_lats,
                                       find_rotation_factor,
                                       find_time_dependence, fit_legendre,
                                       fit_MLE_params, freq_filter,
                                       gen_lat_mask, get_eigenfunction_2d,
                                       project_time_dependence, read_flowmaps,
                                       smooth_legendre)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import pandas as pd
from scipy.signal import hilbert
from scipy.interpolate import CubicSpline, griddata
import matplotlib
matplotlib.rcParams.update({'font.size': 12})
proj_N = ccrs.Orthographic(central_longitude=180,central_latitude= 45)

def filtered_flowmap(f, freq, freq_lims, m):
    assert f.shape[0]==len(freq)
    assert len(freq_lims)==2
    freq_lims = np.asarray(freq_lims)
    freq_filt_idxp = freq_filter(freq, freq_lims)
    freq_filt_idxm = np.roll(freq_filt_idxp[::-1],1)
    f_filt = f.copy() * 0.
    f_filt[freq_filt_idxp,...,m] = f[freq_filt_idxp,...,m]
    f_filt[freq_filt_idxm,...,-m]= f[freq_filt_idxm,...,-m]
    return np.fft.ifft(np.fft.ifft(f_filt, axis=0), axis=-1)

def plot_sphere_2(uphi, utheta, lat, lon, m, nu, _vm=1, save=False):
    fig = plt.figure(figsize=(5,8))
    axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
    imn = axn.pcolormesh(lon, lat, uphi, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
    ims = axs.pcolormesh(lon, lat, utheta, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
    cax.set_title(f'$m={m}$, $\\nu={nu}$ nHz', pad=8)
    plt.colorbar(imn, cax=cax, orientation='horizontal')
    plt.annotate('$u_\phi$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
    plt.annotate('$u_\\theta$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
    if save!=False:
        plt.savefig(f'/scratch/seismo/mandowara/2025_SDO/sdo_pt_{save}.png', dpi=200)

def plot_sphere_1(vort, lat, lon, m, nu, lat_val, _vm=1e-8, save=False):
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5,4), subplot_kw={'projection':proj_N})
    im = ax.pcolormesh(lon, lat[lat_val], vort[lat_val], cmap='seismic', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    gl  = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='--',alpha=0.4)
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    ax.set_title(f'$m={m}$, $\\nu={nu}$ nHz')
    plt.colorbar(im, ax=ax, orientation='vertical', label=r'$\zeta_r$ [s$^{-1}$]')
    if save!=False:
        plt.savefig(f'/scratch/seismo/mandowara/2025_SDO/sdo_v_{save}.png', dpi=200)

# %%
f_ss = pd.read_csv('/scratch/seismo/mandowara/dwn/data/SN_ms_tot_V2.0.csv', delimiter=';', header=None)
t_ss = np.asarray(f_ss[2])
n_ss = np.asarray(f_ss[3])

# %%
# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
lmmax = 36
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dt/(nt * nlon* nlon)
freq = calculate_frequency(nt, dt)
freq_sh = np.fft.fftshift(freq)
lat_val_noeq = (abs(lat)>0) & (abs(lat)<=80)

# %%
upm = (up-up[:,:,::-1,:])/2.
utp = (ut+ut[:,:,::-1,:])/2.
upp = (up+up[:,:,::-1,:])/2.
utm = (ut-ut[:,:,::-1,:])/2.
vortp = (vort+vort[:,:,::-1,:])/2.
vortm = (vort-vort[:,:,::-1,:])/2.
fupm = calculate_fft(upm)
futm = calculate_fft(utm)
fupp = calculate_fft(upp)
futp = calculate_fft(utp)
fvortp = calculate_fft(vortp)
fvortm = calculate_fft(vortm)

# %%
plt.figure(figsize=(6,4))
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(futp[:,r_idx,:,3])**2, axes=0).T*u_factor, vmin=0, vmax=0.08, cmap='Greys')
plt.colorbar(label=r'$u_\theta$ $[m^2s^{-2}nHz^{-1}]$')
plt.ylabel(r'Latitude, $\lambda$ [deg]')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-24, $m=3$')
plt.xlim(-350, -125)
plt.yticks(np.arange(-90,100,30))
plt.annotate("", xy=(-265, 78), xytext=(-265, 90),arrowprops=dict(arrowstyle="->"))
plt.axvline(-279, color='g')
plt.axvline(-249, color='g')
# plt.axhline(73, color='r', ls='--')
# plt.axhline(61, color='r', ls='--')
# plt.axhline(-73, color='r', ls='--')
# plt.axhline(-61, color='r', ls='--')
# plt.axhline(-30, color='b', ls='--')
# plt.axhline(30, color='b', ls='--')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_SDO/fig_m3spec.png', dpi=200)

# %%
## Need to look at gong data for this one

ntn, dnt = 2400, 600
u_factor_t = 2e-9 * dt/(ntn * nlon* nlon)
freq_t = calculate_frequency(ntn, dt)
lat_lims_hl = [-73,-61,61,73]
lat_lims_eq, freq_lims_3 = [-30,30], [-264-20,-264+20]
freq_lims_1, freq_lims_8 = [-86-20,-86+20], [-111-20,-111+20]
freq_lims_2 = [-201.0, -144.0]
freq_filt_3 = freq_filter(freq_t, freq_lims_3)
freq_filt_1 = freq_filter(freq_t, freq_lims_1)
freq_filt_8 = freq_filter(freq_t, freq_lims_8)
freq_filt_2 = freq_filter(freq_t, freq_lims_2)
bkgf_mask_3 = ((freq_t>-264+20) & (freq_t<-264+200)) | ((freq_t>-264-200) & (freq_t<-264-20))
bkgf_mask_1 = ((freq_t>-86+20) & (freq_t<-86+200)) | ((freq_t>-86-200) & (freq_t<-86-20))
bkgf_mask_8 = ((freq_t>-111+20) & (freq_t<-111+200)) | ((freq_t>-111-200) & (freq_t<-111-20))
bkgf_mask_2 = ((freq_t>-144) & (freq_t<-172.5+200)) | ((freq_t>-172.5-200) & (freq_t<-201))

lat_impt_eq = gen_lat_mask(lat, 'range', lat_lims=lat_lims_eq, number_concatenated=1)
lat_impt_hl = gen_lat_mask(lat, 'range', lat_lims=lat_lims_hl, number_concatenated=1)
p3teq, b3teq, T = [], [], []
p1phl, b1phl = [], []
p8teq, b8teq = [], []
p3phl, b3phl = [], []
p2phl, b2phl = [], []
p3thl, b3thl = [], []

for i in range(30):
    try:
        assert len(t[i*dnt:i*dnt+ntn])==ntn
        T.append(np.mean(t[i*dnt:i*dnt+ntn]))
    except:
        break
    mask_t = np.ones_like(t) * np.nan
    mask_t[i*dnt:i*dnt+ntn] = 1.
    # u_t = u * mask_t[:,None,None,None]
    upm_t = upm[i*dnt:i*dnt+ntn]
    fupm_t = calculate_fft(upm_t)
    utp_t = utp[i*dnt:i*dnt+ntn]
    futp_t = calculate_fft(utp_t)
    upp_t = upp[i*dnt:i*dnt+ntn]
    fupp_t = calculate_fft(upp_t)
    utm_t = utm[i*dnt:i*dnt+ntn]
    futm_t = calculate_fft(utm_t)
    p3teq.append(np.mean(abs(futp_t[freq_filt_3][:,-1,lat_impt_eq,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    b3teq.append(np.median(abs(futp_t[bkgf_mask_3][:,-1,lat_impt_eq,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    p3phl.append(np.mean(abs(fupm_t[freq_filt_3][:,-1,lat_impt_hl,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    b3phl.append(np.median(abs(fupm_t[bkgf_mask_3][:,-1,lat_impt_hl,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    p1phl.append(np.mean(abs(fupm_t[freq_filt_1][:,-1,lat_impt_hl,1])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))
    b1phl.append(np.median(abs(fupm_t[bkgf_mask_1][:,-1,lat_impt_hl,1])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))
    p2phl.append(np.mean(abs(fupp_t[freq_filt_2][:,-1,lat_impt_hl,2])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))
    b2phl.append(np.median(abs(fupp_t[bkgf_mask_2][:,-1,lat_impt_hl,2])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))

p3phl, b3phl = np.asarray(p3phl), np.asarray(b3phl)
p3teq, b3teq = np.asarray(p3teq), np.asarray(b3teq)
p1phl, b1phl = np.asarray(p1phl), np.asarray(b1phl)
p2phl, b2phl = np.asarray(p2phl), np.asarray(b2phl)
pb3phl = p3phl-b3phl
pb3teq = p3teq-b3teq
pb1phl = p1phl-b1phl
pb2phl = p2phl-b2phl

# %%
# plt.figure(figsize=(8,6))
# # plt.title(f'$u_\\theta$[m/s], m={m}, $|\lambda|<{lat_lims[1]}$, $\\nu=${np.mean(freq_lims)} nHz')
# plt.xlabel('Time')
# plt.plot(T, np.sqrt(pb1phl)/np.max(np.sqrt(pb1phl)), '-', markersize=15, label='$m=1$ HL $u_\phi^-$', lw=3)
# plt.plot(T, np.sqrt(pb2phl)/np.max(np.sqrt(pb2phl)), '-', markersize=15, label='$m=2$ HL $u_\phi^+$', lw=3)
# plt.plot(T, np.sqrt(pb3phl)/np.nanmax(np.sqrt(pb3phl)), '-', markersize=15, label='$m=3$ HL $u_\phi^-$', lw=3)
# plt.plot(T, np.sqrt(pb3teq)/np.max(np.sqrt(pb3teq)), '-', markersize=15, label='$m=3$ EQ $u_\\theta^+$', lw=3)
# plt.ylim(0,1.5)
# plt.legend(ncols=2)
# ax = plt.gca()
# ax2 = ax.twinx()
# ax2.plot(t_ss[(t_ss>min(T)) & (t_ss<max(T))], n_ss[(t_ss>min(T)) & (t_ss<max(T))], 'k--', lw=3, alpha=0.5)
# ax2.set_ylabel('Sunspot number')
# ax2.set_ylim(0,160)
# ax.set_ylabel('u [m/s]')
# plt.tight_layout()
# ax.set_zorder(1) # make it on top
# ax.set_frame_on(False) # make it transparent
# ax2.set_frame_on(True)

# %%
## Need to look at gong data for this one
nu_m1s, nu_m2a, nu_m3s = -86.88, -172.38, -264.86
nu_m1a, nu_m2s, nu_m3a = -88.47, -153.64, -224.66

ntn, dnt = 2400, 600
u_factor_t = 2e-9 * dt/(ntn * nlon* nlon)
freq_t = calculate_frequency(ntn, dt)
lat_lims_hl = [60,75]
lat_lims_eq, freq_lims_3 = [-30,30], [-264-20,-264+20]
freq_lims_1, freq_lims_8 = [-86-20,-86+20], [-111-20,-111+20]
freq_lims_2 = [-201.0, -144.0]
freq_filt_3 = freq_filter(freq_t, freq_lims_3)
freq_filt_1 = freq_filter(freq_t, freq_lims_1)
freq_filt_8 = freq_filter(freq_t, freq_lims_8)
freq_filt_2 = freq_filter(freq_t, freq_lims_2)
bkgf_mask_3 = ((freq_t>-264+20) & (freq_t<-264+200)) | ((freq_t>-264-200) & (freq_t<-264-20))
bkgf_mask_1 = ((freq_t>-86+20) & (freq_t<-86+200)) | ((freq_t>-86-200) & (freq_t<-86-20))
bkgf_mask_8 = ((freq_t>-111+20) & (freq_t<-111+200)) | ((freq_t>-111-200) & (freq_t<-111-20))
bkgf_mask_2 = ((freq_t>-144) & (freq_t<-172.5+200)) | ((freq_t>-172.5-200) & (freq_t<-201))

lat_impt_eq = gen_lat_mask(lat, 'range', lat_lims=lat_lims_eq, number_concatenated=1)
lat_impt_hl = gen_lat_mask(lat, 'range', lat_lims=lat_lims_hl, number_concatenated=1)
print(lat[lat_impt_hl])
p3veq, b3veq, T = [], [], []
p1vhl, b1vhl = [], []
p3vhl, b3vhl = [], []
p2vhl, b2vhl = [], []

for i in range(30):
    try:
        assert len(t[i*dnt:i*dnt+ntn])==ntn
        T.append(np.mean(t[i*dnt:i*dnt+ntn]))
    except:
        break
    mask_t = np.ones_like(t) * np.nan
    mask_t[i*dnt:i*dnt+ntn] = 1.
    # u_t = u * mask_t[:,None,None,None]
    vortp_t = vortp[i*dnt:i*dnt+ntn]
    fvortp_t = calculate_fft(vortp_t)
    vortm_t = vortm[i*dnt:i*dnt+ntn]
    fvortm_t = calculate_fft(vortm_t)
    p3veq.append(np.mean(abs(fvortp_t[freq_filt_3][:,-1,lat_impt_eq,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    b3veq.append(np.median(abs(fvortp_t[bkgf_mask_3][:,-1,lat_impt_eq,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    p3vhl.append(np.mean(abs(fvortp_t[freq_filt_3][:,-1,lat_impt_hl,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    b3vhl.append(np.median(abs(fvortp_t[bkgf_mask_3][:,-1,lat_impt_hl,3])**2 * u_factor_t) * 2 * np.sum(freq_filt_3) * abs(np.diff(freq_t)[0]))
    p1vhl.append(np.mean(abs(fvortp_t[freq_filt_1][:,-1,lat_impt_hl,1])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))
    b1vhl.append(np.median(abs(fvortp_t[bkgf_mask_1][:,-1,lat_impt_hl,1])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))
    p2vhl.append(np.mean(abs(fvortm_t[freq_filt_2][:,-1,lat_impt_hl,2])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))
    b2vhl.append(np.median(abs(fvortm_t[bkgf_mask_2][:,-1,lat_impt_hl,2])**2 * u_factor_t) * 2 * np.sum(freq_filt_1) * abs(np.diff(freq_t)[0]))

p3vhl, b3vhl = np.asarray(p3vhl), np.asarray(b3vhl)
p3veq, b3veq = np.asarray(p3veq), np.asarray(b3veq)
p1vhl, b1vhl = np.asarray(p1vhl), np.asarray(b1vhl)
p2vhl, b2vhl = np.asarray(p2vhl), np.asarray(b2vhl)
pb3vhl = p3vhl-b3vhl
pb3veq = p3veq-b3veq
pb1vhl = p1vhl-b1vhl
pb2vhl = p2vhl-b2vhl

# %%
plt.figure(figsize=(6.5,4.5))
# plt.title(f'$u_\\theta$[m/s], m={m}, $|\lambda|<{lat_lims[1]}$, $\\nu=${np.mean(freq_lims)} nHz')
plt.xlabel('Time')
plt.title('Mean Vorticity, $60^\circ <\lambda < 75^\circ$')
plt.plot(T, np.sqrt(pb1vhl), '-', label='$m=1$, $\\nu_0=-86.88$ nHz', lw=3)
plt.plot(T, np.sqrt(pb2vhl), '-', label='$m=2$, $2\\nu_0$', lw=3)
plt.plot(T, np.sqrt(pb3vhl), '-', label='$m=3$, $3\\nu_0$', lw=3)
plt.ylim(0,2.3e-7)
ax = plt.gca()
ax2 = ax.twinx()
lssn, = ax2.plot(t_ss[(t_ss>min(T)) & (t_ss<max(T))], n_ss[(t_ss>min(T)) & (t_ss<max(T))], 'k--', lw=3, alpha=0.5, label='SSN')
ax2.set_ylabel('Sunspot number (SSN)')
ax2.set_ylim(0,150)
ax.set_ylabel('Vorticity [$s^{-1}$]')
handles, labels = ax.get_legend_handles_labels()
handles.append(lssn)
labels.append('SSN')
ax.legend(handles, labels, ncols=2)
plt.tight_layout()
ax.set_zorder(1) # make it on top
ax.set_frame_on(False) # make it transparent
ax2.set_frame_on(True)

# %%
# plt.figure(figsize=(8,6))
# plt.xlabel('Time')
# plt.plot(T, np.sqrt(pb1phl)/9, '.-', markersize=15, label='$m=1$, -86.9 nHz, HL $u_\phi^-$/9')
# plt.plot(T, np.sqrt(pb2phl)/2, '.-', markersize=15, label='$m=2$, -172.4 nHz HL $u_\phi^+$/2')
# plt.plot(T, np.sqrt(pb3teq), '.-', markersize=15, label='$m=3$,  EQ $u_\\theta^+$')
# plt.ylim(bottom=0)
# plt.legend()
# ax = plt.gca()
# ax2 = ax.twinx()
# ax2.plot(t_ss[(t_ss>min(T)) & (t_ss<max(T))], n_ss[(t_ss>min(T)) & (t_ss<max(T))], 'k', lw=3, alpha=0.5)
# ax2.set_ylabel('Sunspot number')
# ax2.set_ylim(bottom=0)
# ax.set_ylabel('u [m/s]')
# plt.tight_layout()
# ax.set_zorder(1) # make it on top
# ax.set_frame_on(False) # make it transparent
# ax2.set_frame_on(True)

# %%
m1s = np.load('/scratch/seismo/mandowara/2025_01/1_+_hl_0.npz')
m2a = np.load('/scratch/seismo/mandowara/2025_01/2_-_hl_3.npz')
m3s = np.load('/scratch/seismo/mandowara/2025_01/3_+_eq_1_60.npz') #60, 72.5
m2s = np.load('/scratch/seismo/mandowara/2025_01/2_+_hl_1.npz')
m1a = np.load('/scratch/seismo/mandowara/2025_01/1_-_hl_2.npz')
m3a = np.load('/scratch/seismo/mandowara/2025_01/3_-_hl_4.npz')
m1s.files

# %%
m1s.files

# %%
m1s_td_nf = np.fft.ifft(np.fft.fft(m1s['time_dep'] * np.exp(1j*freq[np.argmax(abs(np.fft.fft(m1s['time_dep']))**2)]*2*np.pi*1e-9 *t*365.25*24*3600)))
m2a_td_nf = np.fft.ifft(np.fft.fft(m2a['time_dep'] * np.exp(1j*freq[np.argmax(abs(np.fft.fft(m2a['time_dep']))**2)]*2*np.pi*1e-9 *t*365.25*24*3600)))
m3s_td_nf = np.fft.ifft(np.fft.fft(m3s['time_dep'] * np.exp(1j*freq[np.argmax(abs(np.fft.fft(m3s['time_dep']))**2)]*2*np.pi*1e-9 *t*365.25*24*3600)))

# %%
phase_diff12 = np.unwrap(np.angle(m1s_td_nf * np.conjugate(m2a_td_nf)))
phase_diff23 = np.unwrap(np.angle(m3s_td_nf * np.conjugate(m2a_td_nf)))
phase_diff13 = np.unwrap(np.angle(m1s_td_nf * np.conjugate(m3s_td_nf)))
# plt.plot(t, phase_diff12, label='$\Delta\\alpha$, $m=1, 2$')
# plt.plot(t, phase_diff23, label='$\Delta\\alpha$, $m=3, 2$')
plt.plot(t, phase_diff13, label='$\Delta\\alpha$, $m=1,3$')
plt.legend()
plt.ylabel('Phase difference (radians)')
plt.xlabel('Time')

# %%
# m1s_filt_flow_up = filtered_flowmap(fupm, freq, freq_lims_1, 1)
# m2a_filt_flow_up = filtered_flowmap(fupp, freq, freq_lims_2, 2)
# m3s_filt_flow_up = filtered_flowmap(fupm, freq, freq_lims_3, 3)
# m3s_filt_flow_ut = filtered_flowmap(futp, freq, freq_lims_3, 3)
# h1s = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m1s_filt_flow_up.real)
# h2s = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m2a_filt_flow_up.real)
# h3p = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m3s_filt_flow_up.real)
# h3t = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m3s_filt_flow_ut.real)

# fig, ax = plt.subplots(ncols=2, figsize=(7,3))
# a = ax[0].pcolormesh(t, lat, np.abs(h1[:,r_idx,:,10]).T)
# plt.colorbar(a, ax=ax[0])
# a = ax[1].pcolormesh(t, lat, np.abs(h3p[:,r_idx,:,10]).T)
# plt.colorbar(a, ax=ax[1])

# fig, ax = plt.subplots(ncols=2, figsize=(7,3))
# a=ax[0].pcolormesh(t, lat, np.angle(h1[:,r_idx,:,10]).T)
# plt.colorbar(a, ax=ax[0])
# a=ax[1].pcolormesh(t, lat, np.angle(h3p[:,r_idx,:,10]).T)
# plt.colorbar(a, ax=ax[1])

# fig, ax = plt.subplots(ncols=2, figsize=(7,3))
# a=ax[0].pcolormesh(lon, lat, np.angle(h1[100,r_idx]))
# plt.colorbar(a, ax=ax[0])
# a=ax[1].pcolormesh(lon, lat, np.angle(h3p[100,r_idx]))
# plt.colorbar(a, ax=ax[1])

# h3tphase = np.unwrap(np.angle(h3t[:,r_idx,lat_val_noeq,10]))
# h3pphase = np.unwrap(np.angle(h3p[:,r_idx,lat_val_noeq,10]))
# h1phase = np.unwrap(np.angle(h1[:,r_idx,lat_val_noeq,10]))
# h2phase = np.unwrap(np.angle(h2[:,r_idx,lat_val_noeq,10]))

# plt.figure()
# plt.pcolormesh(t, lat[lat_val_noeq], np.unwrap(np.angle(h1[:,r_idx,lat_val_noeq,10]).T - np.angle(h2[:,r_idx,lat_val_noeq,10]).T))
# plt.colorbar()
# plt.figure()
# plt.pcolormesh(t, lat[lat_val_noeq], np.unwrap(np.angle(h1[:,r_idx,lat_val_noeq,10]).T - np.angle(h3t[:,r_idx,lat_val_noeq,10]).T))
# plt.colorbar()

# %%
m1s_filt_flow_v = filtered_flowmap(fvortp, freq, freq_lims_1, 1)
m2a_filt_flow_v = filtered_flowmap(fvortm, freq, freq_lims_2, 2)
m3s_filt_flow_v = filtered_flowmap(fvortp, freq, freq_lims_3, 3)
h1sv = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m1s_filt_flow_v.real)
h2av = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m2a_filt_flow_v.real)
h3sv = np.apply_along_axis(lambda x: hilbert(x), axis=0, arr= m3s_filt_flow_v.real)
h1svphase = np.unwrap(np.angle(h1sv[:,r_idx,lat_val_noeq,10]))
h2avphase = np.unwrap(np.angle(h2av[:,r_idx,lat_val_noeq,10]))
h3svphase = np.unwrap(np.angle(h3sv[:,r_idx,lat_val_noeq,10]))

# %%
fig, ax = plt.subplots(ncols=3, figsize=(11,4))
a = ax[0].pcolormesh(t, lat, np.abs(h1sv[:,r_idx,:,10]).T)
plt.colorbar(a, ax=ax[0])
a = ax[1].pcolormesh(t, lat, np.abs(h2av[:,r_idx,:,10]).T)
plt.colorbar(a, ax=ax[1])
a = ax[2].pcolormesh(t, lat, np.abs(h3sv[:,r_idx,:,10]).T)
plt.colorbar(a, ax=ax[2])
ax[0].set_ylabel('Latitude')
ax[1].set_xlabel('Time')
ax[0].set_title(f'm=1, v+, {nu_m1s} nHz')
ax[1].set_title(f'm=2, v-, {nu_m2a} nHz')
ax[2].set_title(f'm=3, v+, {nu_m3s} nHz')
plt.tight_layout()

fig, ax = plt.subplots(ncols=3, figsize=(11,4))
a=ax[0].pcolormesh(t, lat, np.angle(h1sv[:,r_idx,:,10]).T)
plt.colorbar(a, ax=ax[0])
a=ax[1].pcolormesh(t, lat, np.angle(h2av[:,r_idx,:,10]).T)
plt.colorbar(a, ax=ax[1])
a=ax[2].pcolormesh(t, lat, np.angle(h3sv[:,r_idx,:,10]).T)
plt.colorbar(a, ax=ax[2])
ax[0].set_ylabel('Latitude')
ax[1].set_xlabel('Time')
ax[0].set_title(f'm=1, v+, {nu_m1s} nHz')
ax[1].set_title(f'm=2, v-, {nu_m2a} nHz')
ax[2].set_title(f'm=3, v+, {nu_m3s} nHz')
plt.tight_layout()

fig, ax = plt.subplots(ncols=3, figsize=(11,4))
a=ax[0].pcolormesh(lon, lat, np.angle(h1sv[100,r_idx]))
plt.colorbar(a, ax=ax[0])
a=ax[1].pcolormesh(lon, lat, np.angle(h2av[100,r_idx]))
plt.colorbar(a, ax=ax[1])
a=ax[2].pcolormesh(lon, lat, np.angle(h3sv[100,r_idx]))
plt.colorbar(a, ax=ax[2])
ax[0].set_ylabel('Latitude')
ax[1].set_xlabel('Longitude')
ax[0].set_title(f'm=1, v+, {nu_m1s} nHz')
ax[1].set_title(f'm=2, v-, {nu_m2a} nHz')
ax[2].set_title(f'm=3, v+, {nu_m3s} nHz')
plt.tight_layout()

# %%
# bin_factor = 5
# lat_val_bin = abs(lat)<80.
# print(lat[lat_val].shape)
# lat_bin = lat[lat_val].reshape((lat[lat_val].shape[0]//bin_factor, bin_factor)).mean(axis=1)
# shape = (h1sv[:,r_idx,lat_val,10].shape[0], h1sv[:,r_idx,lat_val,10].shape[1]//bin_factor, bin_factor)

# h1sv_ph_avg = np.angle(h1sv[:,r_idx,lat_val,10]).reshape(shape).mean(axis=2).T
# h2av_ph_avg = np.angle(h2av[:,r_idx,lat_val,10]).reshape(shape).mean(axis=2).T
# h3sv_ph_avg = np.angle(h3sv[:,r_idx,lat_val,10]).reshape(shape).mean(axis=2).T

# fig, ax = plt.subplots(ncols=3, figsize=(11,4))
# a=ax[0].pcolormesh(t, lat_bin, h1sv_ph_avg)
# plt.colorbar(a, ax=ax[0])
# a=ax[1].pcolormesh(t, lat_bin, h2av_ph_avg)
# plt.colorbar(a, ax=ax[1])
# a=ax[2].pcolormesh(t, lat_bin, h3sv_ph_avg)
# plt.colorbar(a, ax=ax[2])
# ax[0].set_ylabel('Latitude')
# ax[1].set_xlabel('Time')
# ax[0].set_title(f'm=1, v+, {nu_m1s} nHz')
# ax[1].set_title(f'm=2, v-, {nu_m2a} nHz')
# ax[2].set_title(f'm=3, v+, {nu_m3s} nHz')
# plt.tight_layout()

# fig, ax = plt.subplots(ncols=3, figsize=(11,4))
# a=ax[0].pcolormesh(t, lat_bin, np.unwrap(h1sv_ph_avg))
# plt.colorbar(a, ax=ax[0])
# a=ax[1].pcolormesh(t, lat_bin, np.unwrap(h2av_ph_avg))
# plt.colorbar(a, ax=ax[1])
# a=ax[2].pcolormesh(t, lat_bin, np.unwrap(h3sv_ph_avg))
# plt.colorbar(a, ax=ax[2])
# ax[0].set_ylabel('Latitude')
# ax[1].set_xlabel('Time')
# ax[0].set_title(f'm=1, v+, {nu_m1s} nHz')
# ax[1].set_title(f'm=2, v-, {nu_m2a} nHz')
# ax[2].set_title(f'm=3, v+, {nu_m3s} nHz')
# plt.tight_layout()

# plt.figure()
# plt.plot(t, np.unwrap(h1sv_ph_avg[0]), label='m1s')
# plt.plot(t, np.unwrap(h2av_ph_avg[0]), label='m2a')
# plt.plot(t, np.unwrap(h3sv_ph_avg[0]), label='m3s')
# plt.legend()
# plt.xlabel('Time')

# plt.figure()
# plt.plot(t, np.unwrap(h1sv_ph_avg[0])/1, label='m1s')
# plt.plot(t, np.unwrap(h2av_ph_avg[0])/2, label='m2a')
# plt.plot(t, np.unwrap(h3sv_ph_avg[0])/3, label='m3s')
# plt.legend()
# plt.xlabel('Time')

# %%
# np.savez('/scratch/seismo/mandowara/data_sdo_neel.npz',
#     fuphi_asy=np.fft.fftshift(fupm, axes=0),
#     fuphi_sym=np.fft.fftshift(fupp, axes=0),
#     futheta_sym=np.fft.fftshift(futp, axes=0),
#     futheta_asy=np.fft.fftshift(futm, axes=0),
#     freq=np.fft.fftshift(freq))

# %%
# plt.plot(t, np.sqrt(np.mean(np.abs(h1sv[:,r_idx,lat_impt_hl])**2, axis=(1,2))), label=f'm=1, v+, {nu_m1s} nHz')
# plt.plot(t, np.sqrt(np.mean(np.abs(h2av[:,r_idx,lat_impt_hl])**2, axis=(1,2))), label=f'm=2, v-, {nu_m2a} nHz')
# plt.plot(t, np.sqrt(np.mean(np.abs(h3sv[:,r_idx,lat_impt_hl])**2, axis=(1,2))), label=f'm=3, v+, {nu_m3s} nHz')
# plt.ylabel('Voritcity')
# plt.xlabel('Time')
# plt.legend()
# plt.title('High-latitude RMS vorticity')
# plt.tight_layout()

# %%
# # # (phases + np.pi) % (2 * np.pi) - np.pi
# # plt.figure()
# # plt.pcolormesh(t, lat[lat_val_noeq], (h1svphase-(h2avphase)).T)
# # plt.colorbar()
# # plt.figure()
# # plt.pcolormesh(t, lat[lat_val_noeq], (h1svphase-(h3svphase)).T)
# # plt.colorbar()
# plt.figure()
# plt.pcolormesh(t, lat[lat_val_noeq], ((h1svphase-h2avphase).T)%(2*np.pi))
# plt.colorbar()
# plt.figure()
# plt.pcolormesh(t, lat[lat_val_noeq], ((h1svphase-h3svphase).T)%(2*np.pi))
# plt.colorbar()

# %%
nu_m1s, nu_m2a, nu_m3s = -86.88, -172.38, -264.86
nu_m1a, nu_m2s, nu_m3a = -88.47, -153.64, -224.66

# %%
# f1s_td = np.fft.fft(m1s['time_dep'])
# f2a_td = np.fft.fft(m2a['time_dep'])
# f3s_td = np.fft.fft(m3s['time_dep'])
# f2s_td= np.fft.fft(m2s['time_dep'])
# f1a_td= np.fft.fft(m1a['time_dep'])
# f3a_td= np.fft.fft(m3a['time_dep'])

# plt.figure()
# plt.plot(freq_sh, abs(np.fft.fftshift(f1s_td))**2, label=f'm=1, $\\nu_0=${nu_m1s} nHz')
# plt.plot(freq_sh, abs(np.fft.fftshift(f2a_td))**2, label=f'm=2, $2\\nu_0$')
# plt.plot(freq_sh, abs(np.fft.fftshift(f3s_td))**2, label=f'm=3, $3\\nu_0$')
# plt.xlim(-400,0)
# plt.ylim(0,6200)
# plt.ylabel('Power')
# plt.xlabel('Frequency (nHz)')
# plt.legend()
# plt.title('Apparent line profile of selected modes')

# %%
# plt.plot(freq/1, abs(f1s_td)**2, label=f'm=1, v+, {nu_m1s} nHz')
# plt.plot(freq/2, abs(f2a_td)**2, label=f'm=2, v-, {nu_m2a} nHz')
# plt.plot(freq/3, abs(f3s_td)**2, label=f'm=3, v+, {nu_m3s} nHz')
# plt.xlim(-200,0)
# plt.ylim(bottom=0)
# plt.ylabel('Normalized power of'+'\n'+'SVD time dependence')
# plt.xlabel('Freq (nHz)')
# plt.legend()
# plt.title('Effect of transforming the x to m*x')

# %%
# freq_2, freq_3 = freq/2, freq/3
# freq_filt_full_1 = freq_filter(freq, freq_lims_1)
# freq_filt_full_2 = freq_filter(freq, freq_lims_2)
# freq_filt_full_3 = freq_filter(freq, freq_lims_3)
# # print(freq[freq_filt_full_1], freq_2[freq_filt_full_2], freq_3[freq_filt_full_3])
# exp2r = CubicSpline(freq_2[freq_filt_full_2][::-1], f2a_td[freq_filt_full_2][::-1].real, extrapolate=False)
# exp2i = CubicSpline(freq_2[freq_filt_full_2][::-1], f2a_td[freq_filt_full_2][::-1].imag, extrapolate=False)
# exp3r = CubicSpline(freq_3[freq_filt_full_3][::-1], f3s_td[freq_filt_full_3][::-1].real, extrapolate=False)
# exp3i = CubicSpline(freq_3[freq_filt_full_3][::-1], f3s_td[freq_filt_full_3][::-1].imag, extrapolate=False)

# f2a_td_intp = f1s_td.copy() * 0.
# f2a_td_intp[freq_filt_full_1] = np.nan_to_num(exp2r(freq[freq_filt_full_1]) + 1j* exp2i(freq[freq_filt_full_1]))
# f3s_td_intp = f1s_td.copy() * 0.
# f3s_td_intp[freq_filt_full_1] = np.nan_to_num(exp3r(freq[freq_filt_full_1]) + 1j* exp3i(freq[freq_filt_full_1]))

# %%
# plt.plot(freq, abs(f1s_td)**2, label=f'm=1, v+, {nu_m1s} nHz')
# plt.plot(freq, abs(f2a_td_intp)**2, label=f'm=2, v-, {nu_m2a} nHz')
# plt.plot(freq, abs(f3s_td_intp)**2, label=f'm=3, v+, {nu_m3s} nHz')
# plt.xlim(-200,0)
# plt.ylim(bottom=0)
# plt.ylabel('Normalized power of'+'\n'+'SVD time dependence')
# plt.xlabel('Freq (nHz)')
# plt.legend()
# plt.title('After the shift and interpolation')

# %%
# plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.angle(f1s_td * np.conj(f2a_td_intp))), label='1,2')
# plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.angle(f1s_td * np.conj(f3s_td_intp))), label='1,3')
# plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.angle(f3s_td_intp * np.conj(f2a_td_intp))), label='3,2')
# plt.legend()
# plt.xlim(-150,-50)
# plt.xlabel('Freq (nHz)')
# plt.ylabel('Phase diff (rad)')
# plt.title('Phase difference in freq domain')

# %%
# plt.plot(t, np.unwrap(np.angle(m1s['time_dep'] * np.conj(np.fft.ifft(f2a_td_intp)))), label='1,2')
# plt.plot(t, np.unwrap(np.angle(m1s['time_dep'] * np.conj(np.fft.ifft(f3s_td_intp)))), label='1,3')
# plt.plot(t, np.unwrap(np.angle(np.fft.ifft(f3s_td_intp) * np.conj(np.fft.ifft(f2a_td_intp)))), label='3,2')
# plt.legend()
# plt.xlabel('Time')
# plt.ylabel('Phase diff (rad)')
# plt.title('Phase difference with time')

# %%
nu_m1s, nu_m2a, nu_m3s = -86.88, -172.38, -264.86
nu_m1a, nu_m2s, nu_m3a = -88.47, -153.64, -224.66

f1s_td = np.fft.fft(m1s['time_dep']) * m1s['s'][0]
f2a_td = np.fft.fft(m2a['time_dep']) * m2a['s'][0]
f3s_td = np.fft.fft(m3s['time_dep']) * m3s['s'][0]

plt.figure()
plt.plot(freq_sh, abs(np.fft.fftshift(f1s_td))**2  * u_factor, label=f'm=1, $\\nu_0=${nu_m1s} nHz')
plt.plot(freq_sh, abs(np.fft.fftshift(f2a_td))**2  * u_factor, label=f'm=2, $2\\nu_0$')
plt.plot(freq_sh, abs(np.fft.fftshift(f3s_td))**2  * u_factor, label=f'm=3, $3\\nu_0$')
plt.xlim(-400,0)
plt.ylim(bottom=0)
plt.ylabel('Power')
plt.xlabel('Freq (nHz)')
plt.legend()
plt.title('Line profile of selected modes')

plt.figure()
plt.plot(freq/1, abs(f1s_td)**2, label=f'm=1, $\\nu_0=${nu_m1s} nHz')
plt.plot(freq/2, abs(f2a_td)**2, label=f'm=2, $2\\nu_0$')
plt.plot(freq/3, abs(f3s_td)**2, label=f'm=3, $3\\nu_0$')
plt.xlim(-200,0)
plt.ylim(bottom=0)
plt.ylabel('Normalized power of'+'\n'+'SVD time dependence')
plt.xlabel('Freq (nHz)')
plt.legend()
plt.title('Effect of transforming the x to m*x')

freq_2, freq_3 = freq/2, freq/3
freq_filt_full_1 = freq_filter(freq, freq_lims_1)
freq_filt_full_2 = freq_filter(freq, freq_lims_2)
freq_filt_full_3 = freq_filter(freq, freq_lims_3)
# print(freq[freq_filt_full_1], freq_2[freq_filt_full_2], freq_3[freq_filt_full_3])
exp2r = CubicSpline(freq_2[freq_filt_full_2][::-1], f2a_td[freq_filt_full_2][::-1].real, extrapolate=False)
exp2i = CubicSpline(freq_2[freq_filt_full_2][::-1], f2a_td[freq_filt_full_2][::-1].imag, extrapolate=False)
exp3r = CubicSpline(freq_3[freq_filt_full_3][::-1], f3s_td[freq_filt_full_3][::-1].real, extrapolate=False)
exp3i = CubicSpline(freq_3[freq_filt_full_3][::-1], f3s_td[freq_filt_full_3][::-1].imag, extrapolate=False)

f2a_td_intp = f1s_td.copy() * 0.
f2a_td_intp[freq_filt_full_1] = np.nan_to_num(exp2r(freq[freq_filt_full_1]) + 1j* exp2i(freq[freq_filt_full_1]))
f3s_td_intp = f1s_td.copy() * 0.
f3s_td_intp[freq_filt_full_1] = np.nan_to_num(exp3r(freq[freq_filt_full_1]) + 1j* exp3i(freq[freq_filt_full_1]))

plt.figure()
plt.plot(freq, abs(f1s_td)**2, label=f'm=1, $\\nu_0=${nu_m1s} nHz')
plt.plot(freq, abs(f2a_td_intp)**2, label=f'm=2, $2\\nu_0$')
plt.plot(freq, abs(f3s_td_intp)**2, label=f'm=3, $3\\nu_0$')
plt.xlim(-200,0)
plt.ylim(bottom=0)
plt.ylabel('Normalized power of'+'\n'+'SVD time dependence')
plt.xlabel('Freq (nHz)')
plt.legend()
plt.title('After the shift and interpolation')

# %%
freq_2, freq_3 = freq/2, freq/3
freq_filt_full_1 = freq_filter(freq, freq_lims_1)
freq_filt_full_2 = freq_filter(freq, freq_lims_2)
freq_filt_full_3 = freq_filter(freq, freq_lims_3)
# print(freq[freq_filt_full_1], freq_2[freq_filt_full_2], freq_3[freq_filt_full_3])
exp2r = CubicSpline(freq_2[freq_filt_full_2][::-1], f2a_td[freq_filt_full_2][::-1].real, extrapolate=False)
exp2i = CubicSpline(freq_2[freq_filt_full_2][::-1], f2a_td[freq_filt_full_2][::-1].imag, extrapolate=False)
exp3r = CubicSpline(freq_3[freq_filt_full_3][::-1], f3s_td[freq_filt_full_3][::-1].real, extrapolate=False)
exp3i = CubicSpline(freq_3[freq_filt_full_3][::-1], f3s_td[freq_filt_full_3][::-1].imag, extrapolate=False)

f2a_td_intp = f1s_td.copy() * 0.
f2a_td_intp[freq_filt_full_1] = np.nan_to_num(exp2r(freq[freq_filt_full_1]) + 1j* exp2i(freq[freq_filt_full_1]))
f3s_td_intp = f1s_td.copy() * 0.
f3s_td_intp[freq_filt_full_1] = np.nan_to_num(exp3r(freq[freq_filt_full_1]) + 1j* exp3i(freq[freq_filt_full_1]))

# %%
# lmax = 36
# lcutoff = 25
# coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat)), utheta_1d, lmax)
# coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat)), uphi_1d, lmax)
# smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_utheta, lcutoff)
# smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_uphi, lcutoff)

# m1s_up_2d = get_eigenfunction_2d(m1s['up_ef'], 1, lon)
# m1s_ut_2d = get_eigenfunction_2d(m1s['ut_ef'], 1, lon)
# v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat, lon, 36, 36)
# m2a_up_2d = get_eigenfunction_2d(m2a['up_ef'], 2, lon)
# m2a_ut_2d = get_eigenfunction_2d(m2a['ut_ef'], 2, lon)
# v2a, d2a = calculate_vort_and_div_shtns(m2a_up_2d[None], m2a_ut_2d[None], colat, lon, 36, 36)
# m3s_up_2d = get_eigenfunction_2d(m3s['up_ef'], 3, lon)
# m3s_ut_2d = get_eigenfunction_2d(m3s['ut_ef'], 3, lon)
# v3s, d3s = calculate_vort_and_div_shtns(m3s_up_2d[None], m3s_ut_2d[None], colat, lon, 36, 36)

# # m1a_up_2d = get_eigenfunction_2d(m1a['up_ef'], 1, lon)
# # m1a_ut_2d = get_eigenfunction_2d(m1a['ut_ef'], 1, lon)
# # v1a, d1a = calculate_vort_and_div_shtns(m1a_up_2d[None], m1a_ut_2d[None], colat, lon, 36, 36)
# # m2s_up_2d = get_eigenfunction_2d(m2s['up_ef'], 2, lon)
# # m2s_ut_2d = get_eigenfunction_2d(m2s['ut_ef'], 2, lon)
# # v2s, d2s = calculate_vort_and_div_shtns(m2s_up_2d[None], m2s_ut_2d[None], colat, lon, 36, 36)
# # m3a_up_2d = get_eigenfunction_2d(m3a['up_ef'], 3, lon)
# # m3a_ut_2d = get_eigenfunction_2d(m3a['ut_ef'], 3, lon)
# # v3a, d3a = calculate_vort_and_div_shtns(m3a_up_2d[None], m3a_ut_2d[None], colat, lon, 36, 36)

# plot_sphere_1(v1s[0,0], lat, lon, 1, nu_m1s, lat_val, _vm=2e-7)
# # plot_sphere_1(v2s[0,0], lat, lon, 2, nu_m2s, lat_val, _vm=5e-8)
# plot_sphere_1(v3s[0,0], lat, lon, 3, nu_m3s, lat_val, _vm=2e-8)
# # plot_sphere_1(v1a[0,0], lat, lon, 1, nu_m1a, lat_val, _vm=5e-8)
# plot_sphere_1(v2a[0,0], lat, lon, 2, nu_m2a, lat_val, _vm=5e-8)
# # plot_sphere_1(v3a[0,0], lat, lon, 3, nu_m3a, lat_val, _vm=5e-8)

# %%
lmax = 36
lcutoff = 25

for m_ef_data, nu_, m__ in zip([m1s, m2a, m3s], [nu_m1s, nu_m2a, nu_m3s], [1,2,3]):
    coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat)), m_ef_data['ut_ef'][0], lmax)
    coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat)), m_ef_data['up_ef'][0], lmax)
    smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_utheta, lcutoff)
    smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_uphi, lcutoff)
    m1s_up_2d = get_eigenfunction_2d(smooth_uphi[None], m__, lon)
    m1s_ut_2d = get_eigenfunction_2d(smooth_utheta[None], m__, lon)
    v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat, lon, 36, 36)
    # plot_sphere_1(v1s[0,0], lat, lon, m__, nu_, lat_val, _vm=np.nanmax(v1s[0,0,lat_val])*.95)
    np.savez(f'/scratch/seismo/mandowara/2025_SDO/{m__}_data_sup.npz', vorticity = v1s[0,0,lat_val],
            latitutde=lat[lat_val], longitude=lon, frequency=nu_, utheta=m1s_ut_2d[0,lat_val],
            uphi=m1s_up_2d[0,lat_val])

# %%
lmax = 36
lcutoff = 25

for m_ef_data, nu_, m__ in zip([m1s, m2a, m3s], [nu_m1s, nu_m2a, nu_m3s], [1,2,3]):
    coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat)), m_ef_data['ut_ef'][0], lmax)
    coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat)), m_ef_data['up_ef'][0], lmax)
    smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_utheta, lcutoff)
    smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_uphi, lcutoff)
    m1s_up_2d = get_eigenfunction_2d(smooth_uphi[None], m__, lon)
    m1s_ut_2d = get_eigenfunction_2d(smooth_utheta[None], m__, lon)
    v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat, lon, 36, 36)
    plot_sphere_1(v1s[0,0], lat, lon, m__, nu_, lat_val, _vm=np.nanmax(v1s[0,0,lat_val])*.95)

# %%
mthree = np.load('/scratch/seismo/dey/time_series/analysis/m_3_eigenfunctions.npz')
# print(mthree['vq'].shape, mthree['theta'].shape, mthree.files, mthree['theta'])

lmax=36
lon_prith = np.arange(0,360, 1)
lat_prith = 90-np.rad2deg(mthree['theta'])
lat_val_prith = abs(lat_prith)<=80.

coeff_vtheta = fit_legendre(np.cos(mthree['theta']), mthree['vq'], lmax)
coeff_vphi = fit_legendre(np.cos(mthree['theta']), mthree['vp'], lmax)
smooth_vtheta = smooth_legendre(np.cos(mthree['theta']), coeff_vtheta, lcutoff)
smooth_vphi = smooth_legendre(np.cos(mthree['theta']), coeff_vphi, lcutoff)
_up_2d = get_eigenfunction_2d(smooth_vphi[None], 3, lon_prith)
_ut_2d = get_eigenfunction_2d(smooth_vtheta[None], 3, lon_prith)
v, d = calculate_vort_and_div_shtns(_up_2d[None], _ut_2d[None], np.rad2deg(mthree['theta']), lon_prith, 36, 36)
plot_sphere_1(v[0,0], lat_prith, np.roll(lon_prith,20), 3, np.round(mthree['freq'].real,2), lat_val_prith, _vm=np.nanmax(v[0,0,lat_val_prith])*.95)

prith1 = np.load('/scratch/seismo/dey/time_series/analysis/m_1_data.npz')
coeff_vtheta = fit_legendre(np.cos(mthree['theta']), prith1['utheta'], lmax)
coeff_vphi = fit_legendre(np.cos(mthree['theta']), prith1['uphi'], lmax)
smooth_vtheta = smooth_legendre(np.cos(mthree['theta']), coeff_vtheta, lcutoff)
smooth_vphi = smooth_legendre(np.cos(mthree['theta']), coeff_vphi, lcutoff)
_up_2d = get_eigenfunction_2d(smooth_vphi[None], 1, lon_prith)
_ut_2d = get_eigenfunction_2d(smooth_vtheta[None], 1, lon_prith)
v, d = calculate_vort_and_div_shtns(_up_2d[None], _ut_2d[None], np.rad2deg(mthree['theta']), lon_prith, 36, 36)
plot_sphere_1(v[0,0], lat_prith, np.roll(lon_prith,1), 1, np.round(prith1['freq'].real,2), lat_val_prith, _vm=np.nanmax(v[0,0,lat_val_prith])*.95)

prith1 = np.load('/scratch/seismo/dey/time_series/analysis/m_2_data.npz')
coeff_vtheta = fit_legendre(np.cos(mthree['theta']), prith1['utheta'], lmax)
coeff_vphi = fit_legendre(np.cos(mthree['theta']), prith1['uphi'], lmax)
smooth_vtheta = smooth_legendre(np.cos(mthree['theta']), coeff_vtheta, lcutoff)
smooth_vphi = smooth_legendre(np.cos(mthree['theta']), coeff_vphi, lcutoff)
_up_2d = get_eigenfunction_2d(smooth_vphi[None], 2, lon_prith)
_ut_2d = get_eigenfunction_2d(smooth_vtheta[None], 2, lon_prith)
v, d = calculate_vort_and_div_shtns(_up_2d[None], _ut_2d[None], np.rad2deg(mthree['theta']), lon_prith, 36, 36)
plot_sphere_1(v[0,0], lat_prith, np.roll(lon_prith,-65), 2, np.round(prith1['freq'].real,2), lat_val_prith, _vm=np.nanmax(v[0,0,lat_val_prith])*.95)

# %%
# np.savez('/scratch/seismo/mandowara/2025_01/m1_sym_2d.npz', uphi2d=m1s_up_2d[0], utheta2d=m1s_ut_2d[0],
#     vorticity=v1s[0,0], lat=lat, lon=lon, peak_freq=nu_m1s)

# %%
## smooth 2D plot of total vorticity of 3 modes
# v_all3 = v1s[0,0]+v2a[0,0]+v3s[0,0]
# plot_sphere_1(v_all3, lat, lon, 1, nu_m1s, _vm=2e-7)

# lat_val = abs(lat)<=80.
# _vm = 1e-7
# from scipy.interpolate import griddata

# LON, LAT = np.meshgrid(lon, lat[lat_val])
# lon_new, lat_new = np.linspace(0,360,1000), np.linspace(-80,80,500)
# LON_new, LAT_new = np.meshgrid(lon_new, lat_new)
# v_all3_sm = griddata((LON.flatten(), LAT.flatten()), v_all3[lat_val].flatten(), (LON_new, LAT_new), method='cubic')
# plt.figure()
# plt.pcolormesh(lon, lat[lat_val], v_all3[lat_val], cmap='RdBu_r', vmax=_vm, vmin=-_vm)
# plt.xlabel('longitude')
# plt.ylabel('latitude')
# plt.colorbar(label='$\zeta_r [s^{-2}]$')
# plt.figure()
# plt.pcolormesh(lon_new, lat_new, v_all3_sm, cmap='RdBu_r', vmax=_vm, vmin=-_vm)
# plt.xlabel('longitude')
# plt.ylabel('latitude')
# plt.colorbar(label='$\zeta_r [s^{-2}]$')

# %%
v3s_1d, v3s_1d_all = project_time_dependence(fvortp, freq_filt_full_3, m3s['time_dep'], 3)
v2a_1d, v2a_1d_all = project_time_dependence(fvortm, freq_filt_full_2, m2a['time_dep'], 2)
v1s_1d, v1s_1d_all = project_time_dependence(fvortp, freq_filt_full_1, m1s['time_dep'], 1)
v3s_2d_norot = get_eigenfunction_2d(v3s_1d, 3, lon)
v2a_2d_norot = get_eigenfunction_2d(v2a_1d, 2, lon)
v1s_2d_norot = get_eigenfunction_2d(v1s_1d, 1, lon)
v_all3 = v1s_2d_norot[0]+v2a_2d_norot[0]+v3s_2d_norot[0]##v1s[0,0]+v2a[0,0]+v3s[0,0]
# plot_sphere_1(v_all3, lat, lon, 1, nu_m1s,, lat_val, _vm=2e-7)

lat_val = abs(lat)<=80.
_vm = 1e-7


LON, LAT = np.meshgrid(lon, lat[lat_val])
lon_new, lat_new = np.linspace(0,360,1000), np.linspace(-80,80,500)
LON_new, LAT_new = np.meshgrid(lon_new, lat_new)
v_all3_sm = griddata((LON.flatten(), LAT.flatten()), v_all3[lat_val].flatten(), (LON_new, LAT_new), method='cubic')
plt.figure()
plt.pcolormesh(lon, lat[lat_val], v_all3[lat_val], cmap='RdBu_r', vmax=_vm, vmin=-_vm)
plt.xlabel('longitude')
plt.ylabel('latitude')
plt.colorbar(label='$\zeta_r [s^{-2}]$')
plt.figure()
plt.pcolormesh(lon_new, lat_new, v_all3_sm, cmap='RdBu_r', vmax=_vm, vmin=-_vm)
plt.xlabel('longitude')
plt.ylabel('latitude')
plt.colorbar(label='$\zeta_r [s^{-2}]$')

# %%
## important
matplotlib.rcParams.update({'font.size': 16})
lat_hl = (lat<75) & (lat>=60)
lat_eq = (abs(lat)<=30)
print(np.max(v1s[0,0][lat_val])/np.max(v3s[0,0][lat_val]))

pv1s_hl = np.mean(np.abs(fvortp[:,r_idx,lat_hl,1])**2, axis=-1)*u_factor
pv2a_hl = np.mean(np.abs(fvortm[:,r_idx,lat_hl,2])**2, axis=-1)*u_factor
pv3s_hl = np.mean(np.abs(fvortp[:,r_idx,lat_hl,3])**2, axis=-1)*u_factor

plt.figure()
# plt.title('HL vorticity power')
plt.plot(freq, pv1s_hl, label='$P_{m=1}(\\nu)$')
plt.plot(freq, pv2a_hl, label='$P_{m=2}(\\nu)$')
plt.plot(freq, pv3s_hl, label='$P_{m=3}(\\nu)$')
plt.legend()
plt.xlabel('Frequency (nHz)')
plt.ylabel('Vorticity Power $[s^{-2}nHz^{-1}]$')
plt.ylim(bottom=0)
plt.xlim(-350,0)

freq_2, freq_3 = freq/2, freq/3
pv2a_hl_exp = CubicSpline(np.fft.fftshift(freq_2)[::-1], np.fft.fftshift(pv2a_hl)[::-1], extrapolate=False)
pv3s_hl_exp = CubicSpline(np.fft.fftshift(freq_3)[::-1], np.fft.fftshift(pv3s_hl)[::-1], extrapolate=False)
pv2a_hl_intp = pv2a_hl_exp(freq)
pv3s_hl_intp = pv3s_hl_exp(freq)

pv2a_hl_sh = np.fft.fftshift(pv2a_hl)
pv2a_hl_sh_bin = pv2a_hl_sh[:-1].reshape(nt//2, 2).mean(axis=-1)
freq_2_sh = np.fft.fftshift(freq_2)
freq_2_sh_bin = freq_2_sh[:-1].reshape(nt//2, 2).mean(axis=-1)

pv3s_hl_sh = np.fft.fftshift(pv3s_hl)
pv3s_hl_sh_bin = pv3s_hl_sh[:-1].reshape(nt//3, 3).mean(axis=-1)
freq_3_sh = np.fft.fftshift(freq_3)
freq_3_sh_bin = freq_3_sh[:-1].reshape(nt//3, 3).mean(axis=-1)

##max norm
# freq_filter(freq_sh, freq_lims_1)
pv1s_hl_sh = np.fft.fftshift(pv1s_hl)

plt.figure()
# plt.title('HL, rescaled vorticity power')
plt.axvline(-86.88, color='r', label='$-86.88$ nHz')
plt.plot(freq_sh, pv1s_hl_sh/np.max(pv1s_hl_sh[freq_filter(freq_sh, freq_lims_1)]), label='$P_{m=1}(\\nu)$')
plt.plot(freq_2_sh_bin, pv2a_hl_sh_bin/np.max(pv2a_hl_sh_bin[freq_filter(freq_2_sh_bin, freq_lims_1)]), label='$P_{m=2}(2\\nu)$')
plt.plot(freq_3_sh_bin, pv3s_hl_sh_bin/np.max(pv3s_hl_sh_bin[freq_filter(freq_3_sh_bin, freq_lims_1)]), label='$P_{m=3}(3\\nu)$')
plt.legend()
plt.xlabel('Frequency/m (nHz)', color='r')
plt.ylabel('Normalized Vorticity Power')#[s^{-2}]$')
plt.ylim(0,1.5)
plt.xlim(-150,0)
matplotlib.rcParams.update({'font.size': 12})

# %%
# pcv1s_hl = np.abs(np.mean(fvortp[:,r_idx,lat_hl,1], axis=-1))**2 *u_factor
# pcv2a_hl = np.abs(np.mean(fvortm[:,r_idx,lat_hl,2], axis=-1))**2 *u_factor
# pcv3s_hl = np.abs(np.mean(fvortp[:,r_idx,lat_hl,3], axis=-1))**2 *u_factor

# plt.figure()
# plt.title('HL vorticity power')
# plt.plot(freq, pcv1s_hl, label='m=1, $P(\zeta_r^+)$')
# plt.plot(freq, pcv2a_hl, label='m=2, $P(\zeta_r^-)$')
# plt.plot(freq, pcv3s_hl, label='m=3, $P(\zeta_r^+)$')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(\zeta_r)[s^{-2}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)

# plt.figure()
# plt.title('HL vorticity power, frequency scaled by m')
# plt.plot(freq/1, pcv1s_hl, label='m=1, $P(\zeta_r^+)$')
# plt.plot(freq/2, pcv2a_hl, label='m=2, $P(\zeta_r^-)$')
# plt.plot(freq/3, pcv3s_hl, label='m=3, $P(\zeta_r^+)$')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(\zeta_r)[s^{-2}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)

# freq_2, freq_3 = freq/2, freq/3
# pcv2a_hl_exp = CubicSpline(np.fft.fftshift(freq_2)[::-1], np.fft.fftshift(pcv2a_hl)[::-1], extrapolate=False)
# pcv3s_hl_exp = CubicSpline(np.fft.fftshift(freq_3)[::-1], np.fft.fftshift(pcv3s_hl)[::-1], extrapolate=False)
# pcv2a_hl_intp = pcv2a_hl_exp(freq)
# pcv3s_hl_intp = pcv3s_hl_exp(freq)

# plt.figure()
# plt.title('HL, vorticity power after shift and interpolation')
# plt.plot(freq, pcv1s_hl, label='m=1, $P(\zeta_r^+)$')
# plt.plot(freq, pcv2a_hl_intp, label='m=2, $P(\zeta_r^-)$')
# plt.plot(freq, pcv3s_hl_intp, label='m=3, $P(\zeta_r^+)$')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(\zeta_r)[s^{-2}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)

# %%
# plt.figure()
# plt.plot(freq, np.mean(np.abs(fupm[:,r_idx,lat_hl,1])**2, axis=-1)*u_factor, label='m1 up hl')
# plt.plot(freq, np.mean(np.abs(fupp[:,r_idx,lat_hl,2])**2, axis=-1)*u_factor, label='m2 up hl')
# plt.plot(freq, np.mean(np.abs(fupm[:,r_idx,lat_hl,3])**2, axis=-1)*u_factor, label='m3 up hl')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(u_\phi)[m^2s^{-2}nHz^{-1}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)
# plt.figure()
# plt.plot(freq, np.mean(np.abs(futp[:,r_idx,lat_hl,1])**2, axis=-1)*u_factor, label='m1 ut hl')
# plt.plot(freq, np.mean(np.abs(futm[:,r_idx,lat_hl,2])**2, axis=-1)*u_factor, label='m2 ut hl')
# plt.plot(freq, np.mean(np.abs(futp[:,r_idx,lat_hl,3])**2, axis=-1)*u_factor, label='m3 ut hl')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(u_\\theta)[m^2s^{-2}nHz^{-1}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)
# plt.figure()
# plt.plot(freq, np.mean(np.abs(fupm[:,r_idx,lat_eq,1])**2, axis=-1)*u_factor, label='m1 up eq')
# plt.plot(freq, np.mean(np.abs(fupp[:,r_idx,lat_eq,2])**2, axis=-1)*u_factor, label='m2 up eq')
# plt.plot(freq, np.mean(np.abs(fupm[:,r_idx,lat_eq,3])**2, axis=-1)*u_factor, label='m3 up eq')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(u_\phi)[m^2s^{-2}nHz^{-1}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)
# plt.figure()
# plt.plot(freq, np.mean(np.abs(futp[:,r_idx,lat_eq,1])**2, axis=-1)*u_factor, label='m1 ut eq')
# plt.plot(freq, np.mean(np.abs(futm[:,r_idx,lat_eq,2])**2, axis=-1)*u_factor, label='m2 ut eq')
# plt.plot(freq, np.mean(np.abs(futp[:,r_idx,lat_eq,3])**2, axis=-1)*u_factor, label='m3 ut eq')
# plt.legend()
# plt.xlabel('Freq (nHz)')
# plt.ylabel('$P(u_\\theta)[m^2s^{-2}nHz^{-1}]$')
# plt.ylim(bottom=0)
# plt.xlim(-400,0)

# %%
m = 3
f2   = np.load('/scratch/seismo/mandowara/dwn/files_from_yuto/eigfunc_surface/eigfunc_surface.npz')
lat2 = 90-2*np.rad2deg(f2['arr_0'])
lon2 = np.arange(0,360,360/2/len(lat2))
nf_2n= abs(f2['arr_1'][np.argmin(abs(lat2))])
vtheta2_n= f2['arr_1']/nf_2n
phase = np.angle(vtheta2_n[np.argmin(abs(lat2))])
vtheta2_n *= np.exp(-1j*phase)
utheta_2d= (vtheta2_n[:,None] * np.exp(1j*m*np.deg2rad(lon2))[None,:]).real
vphi2_n= f2['arr_2']/nf_2n
vphi2_n*= np.exp(-1j*phase)
uphi_2d= (vphi2_n[:,None] * np.exp(1j*m*np.deg2rad(lon2))[None,:]).real

colat2 = 90-lat2
lmax = 50
lcutoff = 25

# m1a_up_2d = get_eigenfunction_2d(m1a['up_ef'], 1, lon)
# m1a_ut_2d = get_eigenfunction_2d(m1a['ut_ef'], 1, lon)
v3_yb, d3_yb = calculate_vort_and_div_shtns(uphi_2d[None,None], utheta_2d[None,None], colat2, lon2, 36, 36)

plot_sphere_1(v3_yb[0,0], lat2, lon2, 3, -210, _vm=5e-8)

# %%
# Damien's eigenfunctions
import h5py as h5
f1   = h5.File('/scratch/seismo/mandowara/dwn/files_from_damien/eigenfunction_m3_lMax300_amp1e-6.h5')
lat1 = 90-np.rad2deg(np.array(f1.get('th')))
colat1 = 90-lat1
lon1 = np.arange(0,360,360/2/len(lat1))
m = 3
# linear
vx1_l= np.array(f1.get('uphi_lin'))
vy1_l= np.array(f1.get('uth_lin'))
nf_1l= abs(vy1_l[np.argmin(abs(lat1))])/2
vx1_l, vy1_l = vx1_l/nf_1l, vy1_l/nf_1l
# non-linear
vx1_n= np.array(f1.get('uphi_nl'))
vy1_n= np.array(f1.get('uth_nl'))
# nf_1n= abs(vy1_n[np.argmin(abs(lat1))])
# vx1_n, vy1_n = vx1_n/nf_1n, vy1_n/nf_1n

x1_l2= (vx1_l[:,None] * np.exp(1j*m*np.deg2rad(lon1))[None,:]).real
y1_l2= (vy1_l[:,None] * np.exp(1j*m*np.deg2rad(lon1))[None,:]).real
x1_n2= (vx1_n[:,None] * np.exp(1j*m*np.deg2rad(lon1))[None,:]).real
y1_n2= (vy1_n[:,None] * np.exp(1j*m*np.deg2rad(lon1))[None,:]).real
f1.close()

v3_dl, d3_dl = calculate_vort_and_div_shtns(x1_n2[None,None], y1_n2[None,None], colat1, lon1, 36, 36)

plot_sphere_1(v3_dl[0,0], lat1, lon1, 3, -279, _vm=1e-8)

# %%
m3_15 = np.load('/scratch/seismo/mandowara/2025_01/3_+_eq_1_60_hmi_rda_15_new.npz')
m10_15 = np.load('/scratch/seismo/mandowara/2025_01/6_+_eq_1_60_hmi_rda_15_new.npz')
lat15 = m3_15['lat']
colat15 = 90. - lat15
lon15 = m3_15['lon']
lat_val_15 = abs(lat15)<=70.
__vm = [3.4e-8, 2.3e-8]

for m_ef_data, nu_, m__, _vm in zip([m3_15, m10_15], [-265, -137], [3,6], __vm):
    coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat15)), m_ef_data['ut_ef'][0], 12)
    coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat15)), m_ef_data['up_ef'][0], 12)
    smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat15)), coeff_utheta, 12)
    smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat15)), coeff_uphi, 12)
    m1s_up_2d = get_eigenfunction_2d(smooth_uphi[None], m__, lon15)
    m1s_ut_2d = get_eigenfunction_2d(smooth_utheta[None], m__, lon15)
    v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat15, lon15, 12, 12)
    plot_sphere_1(v1s[0,0], lat15, lon15, m__, nu_, lat_val_15, _vm=_vm)

# %%
# fit for lorentzian parameters - rossby type (ut, equator focused) and freq filter range
m = 6
lat_lims = [-60,60]
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=2)
f1, a1 = plt.subplots(ncols=1, nrows=1, sharex=True, sharey=True, figsize=(4,4))
a1.set_xlim(-450,0)
a1.set_ylim(0,0.3)

freq_fit = freq_filter(freq, [-300, -50])
freq_fit_sh = freq_filter(freq_sh, [-300, -50])
futp_sh = np.fft.fftshift(futp, axes=0)
a1.plot(freq_sh, np.mean(abs(futp_sh[:,r_idx,lat_eq,m])**2, axis=-1) * u_factor, lw=1)
a1.annotate('m=%d\n $u_{\theta}^+$'%m, xy=(0.7,0.7), xycoords="axes fraction")
nu0, gamma, A, B = fit_MLE_params(freq_sh[freq_fit_sh], np.mean(abs(futp_sh[:,r_idx,lat_eq,m])**2 * u_factor, axis=-1)[freq_fit_sh])

a1.plot(freq_sh[freq_fit_sh], compute_lorentz_ln(freq_sh[freq_fit_sh], nu0, np.log(gamma), np.log(A), np.log(B)))
nu_p, filtr = np.round(nu0), gamma
freq_lims = [nu_p-filtr, nu_p+filtr]
a1.axvline(freq_lims[0], color='k', ls='--', alpha=0.3)
a1.axvline(freq_lims[1], color='k', ls='--', alpha=0.3)
a1.tick_params(which="both",direction="in")
a1.minorticks_on()
print('Peak frequency =', np.round(nu0, 2), 'nHz, and linewidth =', gamma, 'nHz, ')

a1.set_xlabel(r'Frequency, $\nu$ [nHz]', labelpad=16)
a1.set_ylabel(r'$P(u_{\phi})[m^2s^{-2}nHz^{-1}]$, $60^{\circ} \leq \lambda \leq 75^{\circ}$', labelpad=30)
# f1.savefig('/scratch/seismo/mandowara/2025_01/Plots/img5.png', dpi=200)

freq_filt_idx = freq_filter(freq, [-139-15,-139+15])
fup, fut = fupm, futp
time_dep, singular_values = find_time_dependence(concatenate_fourier_transforms([fup, fut]), freq_filt_idx, lat_impt, m, r_idx)
up_ef, efx_arr = project_time_dependence(fup, freq_filt_idx, time_dep, m)
ut_ef, efy_arr = project_time_dependence(fut, freq_filt_idx, time_dep, m)

rotation_factor = find_rotation_factor(ut_ef, lat, 0)
up_ef = apply_rotation_factor(up_ef, rotation_factor)
ut_ef = apply_rotation_factor(ut_ef, rotation_factor)
# err_xr, err_yr, err_xi, err_yi = noise_mc(freq_filt_idx, freq, fup, fut, sym, m, lat_lims, r_idx, nlat, lat, lat_anchor, nu_p, gamma, A, B, filtr, up_ef, ut_ef)

ut_ef2d = get_eigenfunction_2d(ut_ef[r_idx], m ,lon)
up_ef2d = get_eigenfunction_2d(up_ef[r_idx], m ,lon)
qxy = np.mean(ut_ef2d * up_ef2d, axis=-1)

np.savez(f'/scratch/seismo/mandowara/2025_01/{m}_+_eq_1_{lat_lims[-1]}.npz', freq=np.round(nu0,2), up_ef=up_ef, ut_ef=ut_ef, lat=lat, lon=lon, qxy=qxy, time_dep=time_dep, s=singular_values, freq_bins=freq[freq_filt_idx])

# %%
_m_ = 6
m8_5 = np.load(f'/scratch/seismo/mandowara/2025_01/{_m_}_+_eq_1_{lat_lims[-1]}.npz')

lmax = 36
lcutoff = 25

coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat)), m8_5['ut_ef'][0], lmax)
coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat)), m8_5['up_ef'][0], lmax)
smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_utheta, lcutoff)
smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_uphi, lcutoff)
m1s_up_2d = get_eigenfunction_2d(smooth_uphi[None], _m_, lon)
m1s_ut_2d = get_eigenfunction_2d(smooth_utheta[None], _m_, lon)
v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat, lon, 36, 36)
plot_sphere_1(v1s[0,0], lat, lon, _m_, m8_5['freq'], lat_val, _vm=2.3e-8)

# %%
m4_5 = np.load(f'/scratch/seismo/mandowara/2025_01/5_+_eq_1_{lat_lims[-1]}.npz')

lmax = 36
lcutoff = 25

coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat)), m4_5['ut_ef'][0], lmax)
coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat)), m4_5['up_ef'][0], lmax)
smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_utheta, lcutoff)
smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_uphi, lcutoff)
m1s_up_2d = get_eigenfunction_2d(smooth_uphi[None], 5, lon)
m1s_ut_2d = get_eigenfunction_2d(smooth_utheta[None], 5, lon)
v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat, lon, 36, 36)
plot_sphere_1(v1s[0,0], lat, lon, 5, m4_5['freq'], lat_val, _vm=2.3e-8)

# %%
plt.figure(figsize=(6,6))
plt.xlim(0,5.1)
plt.ylim(-700,0)
plt.grid()
plt.plot(np.arange(8), -86.88*np.arange(8), 'r-', lw=3, label=r'$m\nu_0$, $\nu_0=-86.88$ nHz')
plt.plot(np.linspace(2.5,8,100), -470*2/(np.linspace(2.5,8,100)+1), 'b--', lw=2, label=r'-470 nHz $\times 2/(m+1)$')
plt.scatter([1], [-86.88], marker='s', facecolor='r', edgecolors='r', s=100, label=r'$m=1$, NS-sym vorticity (Gizon+2021)')
plt.scatter([2], [-172.38], marker='s', facecolor='none', edgecolors='r', s=100, label=r'$m=2$, NS-antisym vorticity (Gizon+2021)')
plt.scatter([3], [-264.86], marker='*', facecolor='k', edgecolors='k', s=100, label=r'$m=3$, NS-sym vorticity (Gizon+2021)', zorder=6)
plt.scatter([4,5], [-207.38, -172.42], marker='o', facecolor='b', edgecolor='b', s=100, label='Equatorial Rosby modes')

plt.legend(framealpha=1)
plt.ylabel('Frequency (nHz)')
plt.xlabel('Aznimuthal order, $m$')

# %%
# Damien's eigenfunctions

f1   = h5.File('/scratch/seismo/mandowara/dwn/files_from_damien/eigenfunctionsNL(1).h5')
print(list(f1.keys()))
lat1 = 90-np.rad2deg(np.array(f1.get('th')))
lon1 = np.rad2deg(np.array(f1.get('phi')))
zeta_2nl = [np.array(f1.get('zeta_m1')),
            np.array(f1.get('zeta_m2')),
            np.array(f1.get('zeta_m3'))]
f1.close()
lat1_val = abs(lat1)<=80.

for z, m_, nu_ in zip(zeta_2nl, [1,2,3], [-87.2, -176.0, -263.2]):
    plot_sphere_1(-z, lat1, lon1, m_, nu_, lat1_val, _vm=np.max(z[lat1_val])*0.95)

# %%
import numpy as np
from base.inertial_mode.pipeline_v2 import *

m1s = np.load('/scratch/seismo/mandowara/2025_01/1_+_hl_0.npz')
m2a = np.load('/scratch/seismo/mandowara/2025_01/2_-_hl_3.npz')
m3s = np.load('/scratch/seismo/mandowara/2025_01/3_+_eq_1_60.npz') #60, 72.5
m2s = np.load('/scratch/seismo/mandowara/2025_01/2_+_hl_1.npz')
m1a = np.load('/scratch/seismo/mandowara/2025_01/1_-_hl_2.npz')
m3a = np.load('/scratch/seismo/mandowara/2025_01/3_-_hl_4.npz')
m1s.files

# %%
# lmax = 36
# lcutoff = 25

# coeff_utheta = fit_legendre(np.cos(np.deg2rad(colat)), m4_5['ut_ef'][0], lmax)
# coeff_uphi = fit_legendre(np.cos(np.deg2rad(colat)), m4_5['up_ef'][0], lmax)
# smooth_utheta = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_utheta, lcutoff)
# smooth_uphi = smooth_legendre(np.cos(np.deg2rad(colat)), coeff_uphi, lcutoff)
# m1s_up_2d = get_eigenfunction_2d(smooth_uphi[None], 5, lon)
# m1s_ut_2d = get_eigenfunction_2d(smooth_utheta[None], 5, lon)
# v1s, d1s = calculate_vort_and_div_shtns(m1s_up_2d[None], m1s_ut_2d[None], colat, lon, 36, 36)
# plot_sphere_1(v1s[0,0], lat, lon, 5, m4_5['freq'], lat_val, _vm=2.3e-8)

# %%
lon = m1s['lon']
rad_colat = np.deg2rad(90.-m1s['lat'])
m = 1
m1s_up_2d = get_eigenfunction_2d(m1s['up_ef'], m, lon)
m1s_ut_2d = get_eigenfunction_2d(m1s['ut_ef'], m, lon)
m = 2
m2a_up_2d = get_eigenfunction_2d(m2a['up_ef'], m, lon)
m2a_ut_2d = get_eigenfunction_2d(m2a['ut_ef'], m, lon)
m = 3
m3s_up_2d = get_eigenfunction_2d(m3s['up_ef'], m, lon)
m3s_ut_2d = get_eigenfunction_2d(m3s['ut_ef'], m, lon)

# %%
rms1 = np.sqrt((1/4*np.pi) * np.sum((m1s_up_2d[-1]**2 + m1s_ut_2d[-1]**2)*np.sin(rad_colat)[:,None]*np.deg2rad(2.5)**2))
rms2 = np.sqrt((1/4*np.pi) * np.sum((m2a_up_2d[-1]**2 + m2a_ut_2d[-1]**2)*np.sin(rad_colat)[:,None]*np.deg2rad(2.5)**2))
rms3 = np.sqrt((1/4*np.pi) * np.sum((m3s_up_2d[-1]**2 + m3s_ut_2d[-1]**2)*np.sin(rad_colat)[:,None]*np.deg2rad(2.5)**2))
print(rms1, rms2, rms3)
