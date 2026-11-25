# %%
import numpy as np
from inertial_mode.config import EF_DIR, EF_DIR_V1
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

dataset  = 'hmi_rda_05_new_300' # dataset name
r_idx       = -1 # index of the radius to use
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

# symmetry
# calculate FFT
ac_type = 'old'
fupm = calculate_fft_custom_window(up, '-', ac_type)
futm = calculate_fft_custom_window(ut, '-', ac_type)
fupp = calculate_fft_custom_window(up, '+', ac_type)
futp = calculate_fft_custom_window(ut, '+', ac_type)
fut = calculate_fft_custom_window(ut, 'none', ac_type)
fup = calculate_fft_custom_window(up, 'none', ac_type)

# %%
up_quiet = up[(t>=2018) & (t<=2021)]
ut_quiet = ut[(t>=2018) & (t<=2021)]
# fupm_quiet = calculate_fft_custom_window(up_quiet, '-', ac_type)
# futm_quiet = calculate_fft_custom_window(ut_quiet, '-', ac_type)
# fupp_quiet = calculate_fft_custom_window(up_quiet, '+', ac_type)
# futp_quiet = calculate_fft_custom_window(ut_quiet, '+', ac_type)
fut_quiet = calculate_fft_custom_window(ut_quiet, 'none', ac_type)
fup_quiet = calculate_fft_custom_window(up_quiet, 'none', ac_type)
freq_quiet = calculate_frequency(up_quiet.shape[0], dtt)
freq_sh_quiet = np.fft.fftshift(freq_quiet)

up_active = up[(t>=2012) & (t<=2015)]
ut_active = ut[(t>=2012) & (t<=2015)]
# fupm_active = calculate_fft_custom_window(up_active, '-', ac_type)
# futm_active = calculate_fft_custom_window(ut_active, '-', ac_type)
# fupp_active = calculate_fft_custom_window(up_active, '+', ac_type)
# futp_active = calculate_fft_custom_window(ut_active, '+', ac_type)
fut_active = calculate_fft_custom_window(ut_active, 'none', ac_type)
fup_active = calculate_fft_custom_window(up_active, 'none', ac_type)
freq_active = calculate_frequency(up_active.shape[0], dtt)
freq_sh_active = np.fft.fftshift(freq_active)

# %%
## plot omega, lat at fixed m=8
m = 8
plt.figure()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fut[:,r_idx,:,m])**2 * u_factor, axes=0).T, vmin=0, vmax=0.15, cmap='Greys', rasterized=True)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('$u_\\theta$ power spectrum, m={}'.format(m))
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [$^\\circ$]')
plt.xlim(-300,50)
plt.ylim(-90,90)

## plot omega, lat at fixed m=1
m = 1
plt.figure()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fup[:,r_idx,:,m])**2 * u_factor, axes=0).T, vmin=0, vmax=0.4, cmap='Greys', rasterized=True)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('$u_\\phi$ power spectrum, m={}'.format(m))
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [$^\\circ$]')
plt.xlim(-200,50)
plt.ylim(-90,90)

## plot omega, lat at fixed m, normalized at latitude
m = 1
plt.figure()
delta = 15
freq_norm = (freq_sh>-88-delta) & (freq_sh<-88+delta)
data_plot = np.fft.fftshift(abs(fup[:,r_idx,:,m])**2 * u_factor, axes=0)
data_plot = data_plot / np.nanmax(data_plot[freq_norm], axis=0)[None]
plt.pcolormesh(freq_sh, lat, data_plot.T, vmin=0, vmax=1, cmap='Greys', rasterized=True)
plt.axvline(x=-88-delta, color='r', linestyle='--', lw=1)
plt.axvline(x=-88+delta, color='r', linestyle='--', lw=1)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('$u_\\phi$ power spectrum normalized at latitude, m={}'.format(m))
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [$^\\circ$]')
plt.xlim(-200,50)
plt.ylim(-90,90)

# %%
m = 1
freq_filter = (freq_sh>-88-delta) & (freq_sh<-88+delta)
plt.figure()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fup[:,r_idx,:,m]) ** 2 * u_factor, axes=0).T  * freq_filter, vmin=0, vmax=0.4, cmap='Greys', rasterized=True)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('Filtered $u_\\phi$ power spectrum, m={}'.format(m))
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [$^\\circ$]')
plt.xlim(-200,50)
plt.ylim(-90,90)

# %%
plt.figure(figsize=(5,4))
lat_hl = (abs(lat) >= 60) & (abs(lat) <= 75)
plt.pcolormesh(np.arange(fup.shape[-1]), freq_sh, np.nanmean(np.fft.fftshift(abs(fup[:,r_idx,lat_hl])**2 * u_factor, axes=0), axis=1), vmin=0, vmax=0.4, cmap='Greys', rasterized=True)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('$u_\\phi$ power high latitudes')
plt.ylabel('Frequency, $\\nu$ [nHz]')
plt.xlabel('Azimuthal order, $m$')
plt.ylim(-400,50)
plt.xlim(0,10)

# %%
plt.figure(figsize=(5,4))
lat_eq = (abs(lat) <= 30)
plt.pcolormesh(np.arange(fut.shape[-1]), freq_sh, np.nanmean(np.fft.fftshift(abs(fut[:,r_idx,lat_eq])**2 * u_factor, axes=0), axis=1), vmin=0, vmax=0.08, cmap='Greys', rasterized=True)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('$u_\\theta$ power equator')
plt.ylabel('Frequency, $\\nu$ [nHz]')
plt.xlabel('Azimuthal order, $m$')
plt.ylim(-400,50)
plt.xlim(0,10)

# %%
Omega_c = 456.0 ## nHz

## plot m, omega equatorial averaged power spectrum
lat_eq = (lat>=-30) & (lat<=30)
plt.figure(figsize=(5,10))
data_plot = np.mean(np.fft.fftshift(abs(fut[:,r_idx,lat_eq,:])**2 * u_factor, axes=0), axis=1)
plt.pcolormesh(np.arange(data_plot.shape[-1]), freq_sh, data_plot, vmin=0, vmax=0.1, cmap='Greys', rasterized=True)
plt.plot(np.arange(1,data_plot.shape[-1]), -2*Omega_c/(np.arange(1,data_plot.shape[-1])+1), 'r--')#, label='$\\omega = -2\\Omega_c/m$')
plt.xticks(np.arange(0,16,2))
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('Equatorial averaged $u_\\theta$ power spectrum', pad=20)
plt.xlabel('m')
plt.ylabel('Frequency [nHz]')
plt.xlim(0,15)
plt.ylim(-400,50)

## plot m, omega equatorial averaged power spectrum
lat_eq = (lat>=-30) & (lat<=30)
plt.figure(figsize=(5,10))
data_plot = np.mean(np.fft.fftshift(abs(fut[:,r_idx,lat_eq,:])**2 * u_factor, axes=0), axis=1)
plt.pcolormesh(np.arange(data_plot.shape[-1]), freq_sh, data_plot, vmin=0, vmax=0.1, cmap='Greys', rasterized=True)
plt.plot(np.arange(1,data_plot.shape[-1]), -2*Omega_c/(np.arange(1,data_plot.shape[-1])+1), 'r--')
plt.xticks(np.arange(0,16,2))
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('Equatorial averaged $u_\\theta$ power spectrum', pad=20)
plt.xlabel('m')
plt.ylabel('Frequency [nHz]')
plt.xlim(0,15)
plt.ylim(-800,450)

# %%
plt.figure(figsize=(5,4))
m=4
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fup[:,r_idx,:,m])**2 * u_factor, axes=0).T, vmin=0, vmax=0.15, cmap='Greys', rasterized=True)
plt.axhline(y=30, color='g', linestyle='--', lw=1)
plt.axhline(y=-30, color='g', linestyle='--', lw=1)
plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.title('$u_\\phi$ power spectrum, m={}'.format(m))
plt.xlabel('Frequency [nHz]')
plt.ylabel('Latitude [$^\\circ$]')
plt.xlim(-400,400)
plt.ylim(-90,90)

plt.figure(figsize=(5,4))
m=4
plt.plot(freq_sh, np.nanmean(np.fft.fftshift(abs(fup[:,r_idx,lat_eq,m])**2 * u_factor, axes=0), axis=-1), 'k-')
plt.title('$u_\\phi$ power spectrum at m={}'.format(m))
plt.xlabel('Frequency [nHz]')
plt.ylabel('Power [m$^2$s$^{-2}$nHz$^{-1}$]')
plt.xlim(-400,400)
plt.ylim(0,0.05)

# plt.figure(figsize=(5,4))
# m=4
# plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fut[:,r_idx,:,m])**2 * u_factor, axes=0).T, vmin=0, vmax=0.15, cmap='Greys', rasterized=True)
# plt.colorbar(label='Power [m$^2$s$^{-2}$nHz$^{-1}$]')
# plt.title('$u_\\theta$ power spectrum, m={}'.format(m))
# plt.xlabel('Frequency [nHz]')
# plt.ylabel('Latitude [$^\\circ$]')
# plt.xlim(-300,50)

# %%
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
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
    imn = axn.pcolormesh(lon, lat, uphi, cmap='bwr', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])
    plt.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    # ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    # ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
    ims = axs.pcolormesh(lon, lat, utheta, cmap='bwr', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    plt.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    # ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    # ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
    cax.set_title(f'$m={m}$, $\\nu={nu}$ nHz', pad=8)
    plt.colorbar(imn, cax=cax, orientation='horizontal')
    plt.annotate('$u_\\phi$ [m/s]', (0.08,0.57), xytext=(0.07,0.55), textcoords='figure fraction', rotation=90, fontsize=20)
    plt.annotate('$u_\\theta$ [m/s]', (0.08,0.18), xytext=(0.07,0.15), textcoords='figure fraction', rotation=90, fontsize=20)
    if save!=False:
        plt.savefig(f'/scratch/seismo/mandowara/2025_Berlin/{m}_{nu}.png', dpi=200)
        plt.close()

def plot_sphere_1(vort, lat, lon, m, nu, lat_val, _vm=1e-8, save=False):
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5,4), subplot_kw={'projection':proj_N})
    im = ax.pcolormesh(lon, lat[lat_val], vort[lat_val], cmap='seismic', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    gl  = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='--',alpha=0.4)
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    ax.set_title(f'$m={m}$, $\\nu={nu}$ nHz')
    plt.colorbar(im, ax=ax, orientation='vertical', label=r'$\\zeta_r$ [s$^{-1}$]')
    if save!=False:
        plt.savefig(f'/scratch/seismo/mandowara/2025_Berlin/{m}_{nu}.png', dpi=200)

# %%
# RS, RS_err = [], []
fig, ax = plt.subplots(ncols=4, nrows=1, figsize=(15,4), sharex=True)
for k,_vm,j in zip([1,3,6,11], [8,4,1.5,2], range(4)):
    ffiles = f'{EF_DIR_V1}/k_{k}.npz'
    data = np.load(ffiles)
    crit_lat = data['crit_lat']
    lat = data['lat']
    lon = data['lon']
    m = data['m']
    up_sm2d = data['up_sm2d']
    ut_sm2d = data['ut_sm2d']
    rs = data['rs']
    rsa = data['rsa']
    rsq = data['rsq']
    rs_err = data['rs_err']

    plot_sphere_2(up_sm2d[-1], ut_sm2d[-1], lat, lon, m, np.round(data['nu0'], 1), _vm=_vm, save=True)
    # RS.append(data['rs'])
    # RS_err.append(data['rs_err'])
    ax[j].set_title(f'$m={m}$, $\\nu={np.round(data["nu0"], 1)}$ nHz')
    ax[j].plot(lat, rs)
    ax[j].plot(lat, rsa)
    ax[j].plot(lat, rsq)
    ax[j].fill_between(lat, rs - rs_err, rs + rs_err, alpha=0.4)
    ax[j].set_xlabel('Latitude [$^\\circ$]')
    ax[0].set_ylabel('Reynolds stress [m$^2$/s$^2$]')
    ax[j].set_xticks(np.arange(-90,91,30))
    plt.tight_layout()

# %%
ffiles = f'{EF_DIR}/k_13.npz'
data = np.load(ffiles)
l = data['lq_ut'][::2]
mask = data['mask_ut'][::2]
f = data['fq_ut'][::2]

plt.figure(figsize=(5,3))
plt.plot(l, abs(f)**2, '.-', markersize=12)
plt.fill_between(l, abs(f)**2, where=mask, alpha=0.3)
# plt.axvline(max(l[mask]))
plt.semilogy()
plt.ylim(bottom=1e-3)
plt.xlim(0,33)
plt.xlabel('Spherical harmonic degree, $l$')
plt.ylabel('Power')
plt.title('$u_\\theta$ Legendre coefficients, $m={}$'.format(data['m']), pad=20)
plt.tight_layout()
plt.savefig(f'/scratch/seismo/mandowara/2025_Berlin/legendre_ut_m_{data["m"]}.png', dpi=300)

# %%
plt.plot(data['lat'], data['up_sm'].imag[-1], label='Imaginary part')
plt.fill_between(data['lat'], data['up_sm'].imag[-1]-data['up_err_i'][-1], data['up_sm'].imag[-1]+data['up_err_i'][-1], alpha=0.3)
plt.plot(data['lat'], data['up_sm'].real[-1], label='Real part')
plt.fill_between(data['lat'], data['up_sm'].real[-1]-data['up_err_r'][-1], data['up_sm'].real[-1]+data['up_err_r'][-1], alpha=0.3)
plt.xlabel('Latitude [$^\\circ$]')
plt.ylabel('$u_\\phi$ [m/s]')
plt.title('$u_\\phi$ at $m={}$'.format(data['m']), pad=20)
plt.legend()
plt.tight_layout()
plt.savefig(f'/scratch/seismo/mandowara/2025_Berlin/uphi_m_{data["m"]}.png', dpi=300)
