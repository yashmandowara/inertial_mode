# %% [markdown]
# **DEPRECATED / ABANDONED.** Figures for the 2024 WAVES and S3 talks, kept for
# reference only. It does not run: it imports from old `base.`/`proj.` packages
# and uses an outdated `read_flowmaps` call. See docs/devel.md.

# %%
import numpy as np
import matplotlib.pyplot as plt
from inertial_mode.pipeline_v2 import (apply_rotation_factor, calculate_fft,
                                       calculate_vort_div_diff,
                                       expand_grid_all_lats,
                                       find_rotation_factor,
                                       get_eigenfunction_2d, read_flowmaps)
import matplotlib
matplotlib.rcParams.update({'font.size': 16})

source = '/scratch/seismo/mandowara/2024_04/mode_profiles'
dataset = 'hmi_rda_15_old'
ux, uy, vort, div, lat, lon, r, t, dt = read_flowmaps(dataset)
ux = expand_grid_all_lats(ux, lat)[0]
uy = expand_grid_all_lats(uy, lat)[0]
lat = expand_grid_all_lats(ux, lat)[1]
uy = (uy + uy[:,:,::-1])/2
ux = (ux - ux[:,:,::-1])/2
vort = (vort + vort[:,:,::-1])/2
div = (div - div[:,:,::-1])/2
nt, nr, nlat, nlon = vort.shape
freq = -np.fft.fftfreq(nt, dt) * 1e9
freq_sh = np.fft.fftshift(freq)
u_factor = 2e-9 * dt/(nt * nlon* nlon)

# fux, fuy = calculate_fft(ux), calculate_fft(uy)

# %%
lat_eq = abs(lat) <= 30.
freq_lims = [-279, -249]

lat_hl = (abs(lat)<73) & (abs(lat)>60)

plt.figure()
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fuy[:,-1,lat_eq,3])**2, axis=-1), axes=0)*u_factor, 'b-', label=r'$u_y$, $|\lambda|\leq 30$')
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fux[:,-1,lat_eq,3])**2, axis=-1), axes=0)*u_factor, 'b--', label=r'$u_x$, $|\lambda|\leq 30$')
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fuy[:,-1,lat_hl,3])**2, axis=-1), axes=0)*u_factor, 'r-', label=r'$u_y$, $60<|\lambda|<73$')
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fux[:,-1,lat_hl,3])**2, axis=-1), axes=0)*u_factor, 'r--', label=r'$u_x$, $60<|\lambda|<73$')
plt.ylabel(r'$[m^2s^{-2}nHz^{-1}]$')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 15$^\circ$, 2010-20')
plt.xlim(-325, -125)
plt.ylim(0,0.24)
plt.axvline(freq_lims[0], color='g')
plt.axvline(freq_lims[1], color='g')
plt.annotate("", xy=(-269, 0.20), xytext=(-269, 0.24),arrowprops=dict(arrowstyle="->"))
plt.legend()
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig05.png', dpi=200)

# %%
from proj.inertial_mode.pipeline_v2.find_error import get_eigenfunction, plot_spherical_eigenfunction
r_idx = -1
m = 3
lat_anchor = 0
lat_lims = [-60, 60]
get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, freq_lims, lat_lims, lat_anchor, r_idx, 'y', 'xy', '+')

# %%
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
proj_N = ccrs.Orthographic(central_longitude=180,central_latitude= 45)
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_15_old__3_[-60, 60]_[-279, -249]_xy_+.npz')
m, freq_lims = 3, [-279, -249]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

_vm = 1.1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}, \\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig06.png', dpi=200)

# %%
proj_N = ccrs.Orthographic(central_longitude=180,central_latitude= 45)
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_15_old__3_[-60, 60]_[-279, -249]_xy_+.npz')
m, freq_lims = 3, [-279, -249]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

_vm = 1.1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}, \\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig06.png', dpi=200)

# %%
import numpy as np
import matplotlib.pyplot as plt
from base.inertial_mode.pipeline_v2 import *
import matplotlib
matplotlib.rcParams.update({'font.size': 16})

source = '/scratch/seismo/mandowara/2024_04/mode_profiles'
dataset = 'gong_rda_15_old'
ux, uy, vort, div, lat, lon, r, t, dt = read_flowmaps(dataset)
ux = expand_grid_all_lats(ux, lat)[0]
uy = expand_grid_all_lats(uy, lat)[0]
lat = expand_grid_all_lats(ux, lat)[1]
uy = (uy + uy[:,:,::-1])/2
ux = (ux - ux[:,:,::-1])/2
vort = (vort + vort[:,:,::-1])/2
div = (div - div[:,:,::-1])/2
t_m = t>=2010.3290104008117
ux, uy, vort, div, t = ux[t_m], uy[t_m], vort[t_m], div[t_m], t[t_m]
nt, nr, nlat, nlon = vort.shape
freq = -np.fft.fftfreq(nt, dt) * 1e9
freq_sh = np.fft.fftshift(freq)
u_factor = 2e-9 * dt/(nt * nlon* nlon)

fux, fuy = calculate_fft(ux), calculate_fft(uy)

get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, freq_lims, lat_lims, lat_anchor, r_idx, 'y', 'xy', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/gong_rda_15_old__3_[-60, 60]_[-279, -249]_xy_+.npz')

uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/gong_rda_15_old__3_[-60, 60]_[-279, -249]_xy_+.npz')
m, freq_lims = 3, [-279, -249]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)
_vm = 1.1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}, \\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig07.png', dpi=200)

# %%
# fux_sh_N = np.load('/scratch/seismo/joshin/pipeline-test/InertialModes/data_arrays_HL/uphi_antisym_m1h_processed_freqdom.npy')[:,1:-1]
# fuy_sh_N = np.load('/scratch/seismo/joshin/pipeline-test/InertialModes/data_arrays_HL/uthe_sym_m1h_processed_freqdom.npy')[:,1:-1]
# frq_N = np.fft.fftfreq(fux_sh_N.shape[0], 6*3600) * (-1e9)
# frq_sh_N = np.fft.fftshift(frq_N)
# fux_N = np.fft.ifftshift(fux_sh_N, axes=0)
# fuy_N = np.fft.ifftshift(fuy_sh_N, axes=0)
# lat_N = np.linspace(-85., 85., 35)[1:-1]
# l_c_N = np.arange(0.,360.,5.)
# dfrq_N= abs(frq_sh_N[1] - frq_sh_N[0])
# nt_N  = fux_sh_N.shape[0]
# nlon_N= len(l_c_N)
# u_factor_N  = 2e-9 * nt_N * 3600 * 6. / (nt_N * nlon_N)**2

# %%
import numpy as np
import matplotlib.pyplot as plt
from base.inertial_mode.pipeline_v2 import *
import matplotlib
from proj.inertial_mode.pipeline_v2.find_error import get_eigenfunction

source = '/scratch/seismo/mandowara/2024_04/mode_profiles'
dataset = 'hmi_rda_05_old'
ux, uy, vort, div, lat, lon, r, t, dt = read_flowmaps(dataset)
ux = expand_grid_all_lats(ux, lat)[0]
uy = expand_grid_all_lats(uy, lat)[0]
lat = expand_grid_all_lats(ux, lat)[1]
uy = (uy + uy[:,:,::-1])/2
ux = (ux - ux[:,:,::-1])/2
vort = (vort + vort[:,:,::-1])/2
div = (div - div[:,:,::-1])/2
nt, nr, nlat, nlon = vort.shape
freq = -np.fft.fftfreq(nt, dt) * 1e9
freq_sh = np.fft.fftshift(freq)
u_factor = 2e-9 * dt/(nt * nlon* nlon)

fux, fuy = calculate_fft(ux), calculate_fft(uy)

# %%
matplotlib.rcParams.update({'font.size': 16})

lat_eq = abs(lat) <= 30.
M_plt = np.arange(17)
rossby_disp = -2*456.1/(M_plt+1)
plt.figure()
plt.pcolormesh(M_plt, freq_sh, np.fft.fftshift(np.mean(abs(fuy[:,-1,lat_eq,:17])**2, axis=-2), axes=0)*u_factor, vmin=0, vmax=0.08, cmap='Greys')
plt.colorbar(label=r'$u_y$ $[m^2s^{-2}nHz^{-1}]$')
plt.xlabel(r'Longitudinal wavenumber, $m$')
plt.ylabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-21, $u_y$, $|\lambda|\leq 30$')
plt.ylim(-350, 100)
plt.scatter(M_plt[3:11], [-269,-208,-171,-147,-130.7,-110.9,-122,-110], color='r')
plt.plot(M_plt, rossby_disp, 'b--')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig01.png', dpi=200)

# %%
plt.figure()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fuy[:,-1,:,3])**2, axes=0).T*u_factor, vmin=0, vmax=0.08, cmap='Greys')
plt.colorbar(label=r'$u_y$ $[m^2s^{-2}nHz^{-1}]$')
plt.ylabel(r'Latitude, $\lambda$ [deg]')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-21, $u_y$, $m=3$')
plt.xlim(-325, -125)
plt.yticks(np.arange(-90,100,30))
plt.annotate("", xy=(-269, 80), xytext=(-269, 90),arrowprops=dict(arrowstyle="->"))
plt.axvline(freq_lims[0], color='g')
plt.axvline(freq_lims[1], color='g')
plt.axhline(73, color='r', ls='--')
plt.axhline(61, color='r', ls='--')
plt.axhline(-73, color='r', ls='--')
plt.axhline(-61, color='r', ls='--')
plt.axhline(-30, color='b', ls='--')
plt.axhline(30, color='b', ls='--')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig02.png', dpi=200)

# %%
plt.figure()
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(abs(fuy[:,-1,:,3])**2, axes=0).T*u_factor, vmin=0, vmax=0.08, cmap='Greys')
plt.colorbar(label=r'$u_y$ $[m^2s^{-2}nHz^{-1}]$')
plt.ylabel(r'Latitude, $\lambda$ [deg]')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-21, $u_y$, $m=3$')
plt.xlim(-264-150, -264+250)
plt.yticks(np.arange(-90,100,30))
plt.annotate("", xy=(-269, 80), xytext=(-269, 90),arrowprops=dict(arrowstyle="->"))
plt.axvline(-350, color='y', lw=3)
plt.axvline(-264+200, color='y', lw=3)
plt.axvline(-264-15, color='g', lw=3)
plt.axvline(-264+15, color='g', lw=3)
plt.axhline(73, color='r', ls='--', lw=3)
plt.axhline(61, color='r', ls='--', lw=3)
plt.axhline(-73, color='r', ls='--', lw=3)
plt.axhline(-61, color='r', ls='--', lw=3)
plt.axhline(-60, color='b', ls='--', lw=3)
plt.axhline(60, color='b', ls='--', lw=3)
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig31.png', dpi=200)

# %%
plt.figure()
freq_lims = [-279, -249]
freq_in = (freq<freq_lims[1]) & (freq>freq_lims[0])
fuy_norm = np.fft.fftshift(abs(fuy[:,-1,:,3])**2, axes=0)/np.nanmax(abs(fuy[freq_in,-1,:,3])**2, axis=0)[None]
plt.pcolormesh(freq_sh, lat, fuy_norm.T, vmin=0, vmax=1, cmap='Greys')
plt.colorbar(label=r'$u_y$')
plt.ylabel(r'Latitude, $\lambda$ [deg]')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-21, $u_y$, $m=3$')
plt.xlim(-325, -125)
plt.yticks(np.arange(-90,100,30))
plt.axvline(freq_lims[0], color='g')
plt.axvline(freq_lims[1], color='g')
plt.axhline(73, color='r', ls='--')
plt.axhline(61, color='r', ls='--')
plt.axhline(-73, color='r', ls='--')
plt.axhline(-61, color='r', ls='--')
plt.axhline(-30, color='b', ls='--')
plt.axhline(30, color='b', ls='--')
plt.annotate("", xy=(-269, 80), xytext=(-269, 90),arrowprops=dict(arrowstyle="->"))
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig03.png', dpi=200)

# %%
lat_hl = (abs(lat)<73) & (abs(lat)>60)

plt.figure()
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fuy[:,-1,lat_eq,3])**2, axis=-1), axes=0)*u_factor, 'b-', label=r'$u_y$, $|\lambda|\leq 30$')
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fux[:,-1,lat_eq,3])**2, axis=-1), axes=0)*u_factor, 'b--', label=r'$u_x$, $|\lambda|\leq 30$')
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fuy[:,-1,lat_hl,3])**2, axis=-1), axes=0)*u_factor, 'r-', label=r'$u_y$, $60<|\lambda|<73$')
plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fux[:,-1,lat_hl,3])**2, axis=-1), axes=0)*u_factor, 'r--', label=r'$u_x$, $60<|\lambda|<73$')
plt.ylabel(r'$[m^2s^{-2}nHz^{-1}]$')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-21, $m=3$')
plt.xlim(-325, -125)
plt.ylim(0,0.24)
plt.axvline(freq_lims[0], color='g')
plt.axvline(freq_lims[1], color='g')
plt.annotate("", xy=(-269, 0.20), xytext=(-269, 0.24),arrowprops=dict(arrowstyle="->"))
plt.legend()
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig04.png', dpi=200)

# %%
plt.figure()
plt.pcolormesh(freq[freq_in], lat, abs(fuy[freq_in][:,-1,:,3]).T**2*u_factor, vmin=0, vmax=0.08, cmap='Greys')
plt.colorbar(label=r'$u_y$ $[m^2s^{-2}nHz^{-1}]$')
plt.ylabel(r'Latitude, $\lambda$ [deg]')
plt.xlabel(r'Frequency, $\nu$ (nHz)')
plt.title(r'HMI 5$^\circ$, 2010-21, $u_y$, $m=3$')
plt.xlim(-325, -125)
plt.yticks(np.arange(-90,100,30))
plt.annotate("", xy=(-269, 80), xytext=(-269, 90),arrowprops=dict(arrowstyle="->"))
plt.axvline(freq_lims[0], color='g')
plt.axvline(freq_lims[1], color='g')
plt.axhline(61, color='g', ls='--')
plt.axhline(-61, color='g', ls='--')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig09.png', dpi=200)

# %%
fuy_filt = np.zeros_like(fuy) * 1j
fuy_filt[freq_in,:,:,m] = fuy[freq_in,:,:,m]
ifuy_filt = np.fft.ifft(fuy_filt, axis=0)

# %%
plt.figure()
plt.pcolormesh(t, lat, abs(ifuy_filt[:,-1,:,m]).T * 2/nlon, cmap='Greys', vmin=0, vmax=3)
plt.colorbar(label='$|u_y|$ [m/s]')
plt.ylabel(r'Latitude, $\lambda$ [deg]')
plt.xlabel(r'Time')
plt.title(r'filtered $|u_y|$')
plt.ylim(-90,90)
plt.yticks(np.arange(-90,100,30))
plt.axhline(61, color='g', ls='--')
plt.axhline(-61, color='g', ls='--')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig10.png', dpi=200)

# %% [markdown]
# $$ M_{m\times n} = U_{m\times r} \Sigma_{r\times r} V^*_{n\times r} \equiv M(t,\lambda) = \sum_{i=1}^{r} S_i U_i(t) V^*_i(\lambda), \text{ where } (m,n,r)=(n_t, n_{\lambda}, \min(m,n)), \text{ and } S=\text{diag}(\Sigma) $$
# $$ C(\lambda) = \frac{2}{n_\phi}\frac{\left\langle U^*_0(t) \cdot M'(t,\lambda) \right\rangle_t}{\sqrt{\left\langle U^*_0(t) \cdot U_0(t) \right\rangle_t}}, \text{ and } C(\lambda,\phi) = \Re\left({C(\lambda) e^{\rm i m\phi}}\right) $$
# $$ u_y(\nu, \lambda, m) = \sum_t\sum_\phi u_y(t, \lambda, \phi)e^{{\rm i}(2\pi\nu t - m\phi)} $$
# $$ M'(t, \lambda) = \frac{1}{n_t} \sum_\nu u_y(\nu, \lambda, m)e^{{\rm i}(2\pi\nu t)} $$

# %% [markdown]
# $$ \frac{\partial s_0}{\partial r} \;\; \frac{\partial s_0}{\partial \theta} $$
# $$ \nu = \frac{-2\Omega_{\rm Carr}}{m+1}$$

# %%
yu, ys, yv = np.linalg.svd(ifuy_filt[:,-1,abs(lat)<=60,m], full_matrices=False)

# %%
plt.figure(figsize=(3,3))
plt.plot(np.arange(1,len(ys)+1), ys**2, '.-')
plt.xlabel(r'$i$')
plt.ylabel(r'$s_i^2$')
plt.title('Singular values')
plt.ylim(bottom=0)
plt.xlim(0.5,10.5)
plt.tight_layout()

# %%
fux_filt = np.zeros_like(fux) * 1j
fux_filt[freq_in,:,:,m] = fux[freq_in,:,:,m]
ifux_filt = np.fft.ifft(fux_filt, axis=0)

xyu, xys, xyv = np.linalg.svd(np.concatenate((ifux_filt[:,-1,abs(lat)<=60,m], ifuy_filt[:,-1,abs(lat)<=60,m]), axis=-1), full_matrices=False)

# %%
# gj = np.dot(np.conj(xyu[:,0]), ifuy_filt[:,-1,:,3])
# gj.shape
# plt.plot(gj.imag/nt*2/nlon/(1/np.sqrt(nt)))

plt.plot(t, np.sqrt(np.mean(abs(ifuy_filt[:,-1,abs(lat)<=60,3] *2/nlon)**2, axis=1)))

# %%
plt.figure(figsize=(4,3))
plt.plot(np.arange(1,len(xys)+1), xys**2, '.-', label='Singular values')
plt.xlabel(r'$i$')
plt.ylabel(r'$S_i^2$')
# plt.title('')
plt.ylim(bottom=0)
plt.xlim(0.5,10.5)
plt.xticks(np.arange(2,11,2))
plt.legend()
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig11.png', dpi=200)

# %%
# plt.rcParams.update({'hatch.color': 'k'})

filter_in_real = np.fft.ifft(freq_in)
filt_norm = abs(filter_in_real)/max(abs(filter_in_real))
t_conv = t[np.argsort(abs(filt_norm-0.5))[:4]]
t_conv = [min(t_conv), max(t_conv)]
peak_conv = 1600

plt.figure()
plt.plot(t, np.max(abs(xyu[:,0])*xys[0])*filt_norm, lw=3, alpha=0.3, label='filter', color='r')
for j in range(4):
    plt.plot(t, abs(xyu[:,j])*xys[j], label=f'i={j+1}')
plt.legend(framealpha=1)
plt.xlabel('Time')
plt.ylabel('$S_i|U_i(t)|$')
plt.title(r'Time dependence, $U_i(t)$')
plt.fill_between([2009, t_conv[0]], [0]*2, [peak_conv]*2, hatch='//', alpha=0.2, color='b')
plt.fill_between([t_conv[1], 2022], [0]*2, [peak_conv]*2, hatch='//', alpha=0.2, color='b')
plt.xlim(min(t), max(t))
plt.ylim(0, peak_conv)
plt.tick_params(direction='in')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig12.png', dpi=200)

# %%
xyv*= np.exp(-1j*np.angle(xyv[0,len(xyv[0])//2:][lat[abs(lat)<=60]==0]))

plt.figure()
plt.plot(lat[abs(lat)<=60], xyv[0,:len(xyv[0])//2].real, 'r-', label=r'$\Re(u_x)$')
plt.plot(lat[abs(lat)<=60], xyv[0,:len(xyv[0])//2].imag, 'r--', label=r'$\Im(u_x)$')
plt.plot(lat[abs(lat)<=60], xyv[0,len(xyv[0])//2:].real, 'b-', label=r'$\Re(u_y)$')
plt.plot(lat[abs(lat)<=60], xyv[0,len(xyv[0])//2:].imag, 'b--', label=r'$\Im(u_y)$')
plt.legend(ncols=2)
plt.xlabel(r'Latitude, $\lambda$ [deg]')
# plt.ylabel('[m/s]')
plt.tick_params(direction='in')
plt.title(r'Spatial dependence, $V_1(\lambda)$')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig13.png', dpi=200)

# %%
vort_d, div_d = calculate_vort_div_diff(ux, uy, lat, lon, r)

fvort_d = calculate_fft(vort_d)
fvort = calculate_fft(vort)

# %%
# plt.figure()
# plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fvort_d[:,-1,lat_eq,3])**2, axis=-1), axes=0)*u_factor, 'k-', label=r'vd')
# plt.plot(freq_sh, np.fft.fftshift(np.mean(abs(fvort[:,-1,lat_eq,3])**2, axis=-1), axes=0)*u_factor, 'r-', label=r'vs')
# plt.legend()
# plt.xlim(-350,-200)
# plt.ylim(bottom=0)
# plt.figure()
# plt.plot(freq_sh, np.fft.fftshift(abs(np.mean(fvort_d[:,-1,lat_eq,3], axis=-1)), axes=0)**2*u_factor, 'k-', label=r'vd')
# plt.plot(freq_sh, np.fft.fftshift(abs(np.mean(fvort[:,-1,lat_eq,3], axis=-1)), axes=0)**2*u_factor, 'r-', label=r'vs')
# plt.legend()
# plt.xlim(-350,-200)
# plt.ylim(bottom=0)

# %%
get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, freq_lims, lat_lims, lat_anchor, r_idx, 'y', 'xy', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_05_old__3_[-60, 60]_[-279, -249]_xy_+.npz')
m, freq_lims = 3, [-279, -249]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)
_vm = 1.1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig08.png', dpi=200)

# %%
fig = plt.figure(figsize=(6,5))
proj_strp = ccrs.Orthographic(central_longitude=0,central_latitude= 45)
axn = fig.add_subplot(111, projection=proj_strp)
# imn = axn.quiver(lon[::2], lat[::2], ux_2d[::2,::2], uy_2d[::2,::2], transform=ccrs.PlateCarree(), rasterized=True)
u_tot = np.sqrt(abs(ux_2d)**2 + abs(uy_2d)**2)
imn = axn.streamplot(lon, lat, ux_2d, uy_2d, transform=ccrs.PlateCarree(), density=3, cmap='Reds', color=u_tot)
# imn = axn.streamplot(lon, lat[abs(lat)<45], ux_2d[abs(lat)<45], uy_2d[abs(lat)<45], transform=ccrs.PlateCarree(), density=3)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axn.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [62.8]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.colorbar(imn.lines, label='$u$ [m/s]')
plt.title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig35.png', dpi=200)

# %%
# m = 2
# get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, [-73-15,-73+15], lat_lims, 45, r_idx, 'x', 'xy', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_05_old__2_[-60, 60]_[-88, -58]_xy_+.npz')
m, freq_lims = 2, [-88, -58]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)
_vm = 1.5
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [38]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [38]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig14.png', dpi=200)

# %%
fig = plt.figure(figsize=(6,5))
proj_strp = ccrs.Orthographic(central_longitude=0,central_latitude= 45)
axn = fig.add_subplot(111, projection=proj_strp)
# imn = axn.quiver(lon[::2], lat[::2], ux_2d[::2,::2], uy_2d[::2,::2], transform=ccrs.PlateCarree(), rasterized=True)
u_tot = np.sqrt(abs(ux_2d)**2 + abs(uy_2d)**2)
imn = axn.streamplot(lon, lat, ux_2d, uy_2d, transform=ccrs.PlateCarree(), density=3, cmap='Reds', color=u_tot)
# imn = axn.streamplot(lon, lat[abs(lat)<45], ux_2d[abs(lat)<45], uy_2d[abs(lat)<45], transform=ccrs.PlateCarree(), density=3)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axn.plot(lon, [38]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [38]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.colorbar(imn.lines, label='$u$ [m/s]')
plt.title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig33.png', dpi=200)

# %%
# m = 1
# lat_lims = [-73, -61, 61, 73]
# get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, [-86-15,-86+15], lat_lims, 70, r_idx, 'x', 'x', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_05_old__1_[-73, -61, 61, 73]_[-101, -71]_x_+.npz')
m, freq_lims = 1, [-86-15,-86+15]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

_vm = 11
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [58]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [58]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig21.png', dpi=200)

# %%
fig = plt.figure(figsize=(6,5))
proj_strp = ccrs.Orthographic(central_longitude=0,central_latitude= 45)
axn = fig.add_subplot(111, projection=proj_strp)
# imn = axn.quiver(lon[::2], lat[::2], ux_2d[::2,::2], uy_2d[::2,::2], transform=ccrs.PlateCarree(), rasterized=True)
u_tot = np.sqrt(abs(ux_2d)**2 + abs(uy_2d)**2)
imn = axn.streamplot(lon, lat, ux_2d, uy_2d, transform=ccrs.PlateCarree(), density=3, cmap='Reds', color=u_tot)
# imn = axn.streamplot(lon, lat[abs(lat)<45], ux_2d[abs(lat)<45], uy_2d[abs(lat)<45], transform=ccrs.PlateCarree(), density=3)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axn.plot(lon, [58]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [58]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.colorbar(imn.lines, label='$u$ [m/s]')
plt.title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig32.png', dpi=200)

# %%
# m = 2
# lat_lims = [-73, -61, 61, 73]
# get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, [-151-15,-151+15], lat_lims, 70, r_idx, 'x', 'x', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_05_old__2_[-73, -61, 61, 73]_[-166, -136]_x_+.npz')
m, freq_lims = 2, [-151-15,-151+15]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

_vm = 4
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [58]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [58]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig23.png', dpi=200)

# %%
fig = plt.figure(figsize=(6,6))
proj_strp = ccrs.Orthographic(central_longitude=0,central_latitude= 45)
axn = fig.add_subplot(111, projection=proj_strp)
# imn = axn.quiver(lon[::2], lat[::2], ux_2d[::2,::2], uy_2d[::2,::2], transform=ccrs.PlateCarree(), rasterized=True)
u_tot = np.sqrt(abs(ux_2d)**2 + abs(uy_2d)**2)
imn = axn.streamplot(lon, lat, ux_2d, uy_2d, transform=ccrs.PlateCarree(), density=3, cmap='Reds', color=u_tot)
# imn = axn.streamplot(lon, lat[abs(lat)<45], ux_2d[abs(lat)<45], uy_2d[abs(lat)<45], transform=ccrs.PlateCarree(), density=3)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
plt.colorbar(imn.lines)

# %%
# m = 8
# lat_lims = [-30, 30]
# get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, [-111-15,-111+15], lat_lims, 0, r_idx, 'y', 'y', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_05_old__8_[-30, 30]_[-126, -96]_y_+.npz')
m, freq_lims = 8, [-126, -96]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

_vm = 2
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axn.plot(lon, [-22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [-22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig24.png', dpi=200)

# %%
fig = plt.figure(figsize=(6,5))
proj_strp = ccrs.Orthographic(central_longitude=0,central_latitude= 45)
axn = fig.add_subplot(111, projection=proj_strp)
# imn = axn.quiver(lon[::2], lat[::2], ux_2d[::2,::2], uy_2d[::2,::2], transform=ccrs.PlateCarree(), rasterized=True)
u_tot = np.sqrt(abs(ux_2d)**2 + abs(uy_2d)**2)
imn = axn.streamplot(lon, lat, ux_2d, uy_2d, transform=ccrs.PlateCarree(), density=3, cmap='Reds', color=u_tot)
# imn = axn.streamplot(lon, lat[abs(lat)<45], ux_2d[abs(lat)<45], uy_2d[abs(lat)<45], transform=ccrs.PlateCarree(), density=3)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axn.plot(lon, [22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axn.plot(lon,[-22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon,[-22]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.colorbar(imn.lines, label='$u$ [m/s]')
plt.title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig34.png', dpi=200)

# %%
# m = 5
# lat_lims = [-45, 45]
# get_eigenfunction(dataset, ux, uy, vort, div, lat, lon, r, t, dt, m, [-171-15,-171+15], lat_lims, 0, r_idx, 'y', 'y', '+')

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/hmi_rda_05_old__5_[-45, 45]_[-186, -156]_y_+.npz')
m , freq_lims = 5, [-186, -156]
uy_2d = get_eigenfunction_2d(data['uy'][-1], m ,lon)
ux_2d = get_eigenfunction_2d(data['ux'][-1], m, lon)

_vm = 1.1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, lat, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, lat, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axn.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig25.png', dpi=200)

# %%
# Yuto's linear eigenfunctions
m = 3
f2l  = np.load('/scratch/seismo/mandowara/dwn/files_from_yuto/eigfunc_surface/eigfunc_surface_lin_m3.npz')
lat2l= 90-np.rad2deg(f2l['arr_0'])
lon2l= np.arange(0,360,360/2/len(lat2l))
nf_2l= abs(f2l['arr_1'][np.argmin(abs(lat2l))])/2
vy2_l= f2l['arr_1']/nf_2l
vx2_l= f2l['arr_2']/nf_2l
uy_2d= (vy2_l[:,None] * np.exp(1j*m*np.deg2rad(lon2l))[None,:]).real
ux_2d= (vx2_l[:,None] * np.exp(1j*m*np.deg2rad(lon2l))[None,:]).real
# int_yl2 = RegularGridInterpolator((lat2l, lon2l), y2_l2, method='linear', bounds_error=False, fill_value=0.)

_vm = 1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon2l, lat2l, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon2l, lat2l, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}$, $\\nu=-262$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
# axn.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axn.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig27.png', dpi=200)

# %%
# Yuto's nonlinear eigenfunctions
m = 3
f2   = np.load('/scratch/seismo/mandowara/dwn/files_from_yuto/eigfunc_surface/eigfunc_surface.npz')
lat2 = 90-2*np.rad2deg(f2['arr_0'])
lon2 = np.arange(0,360,360/2/len(lat2))
nf_2n= abs(f2['arr_1'][np.argmin(abs(lat2))])
vy2_n= f2['arr_1']/nf_2n
uy_2d= (vy2_n[:,None] * np.exp(1j*m*np.deg2rad(lon2))[None,:]).real
vx2_n= f2['arr_2']/nf_2n
ux_2d= (vx2_n[:,None] * np.exp(1j*m*np.deg2rad(lon2))[None,:]).real

_vm = 1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon2, lat2, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon2, lat2, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}$, $\\nu=-210$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
# axn.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axn.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig28.png', dpi=200)

# %%
# Damien's eigenfunctions
import h5py as h5
f1   = h5.File('/scratch/seismo/mandowara/dwn/files_from_damien/eigenfunction_m3_lMax300_amp1e-6.h5')
lat1 = 90-np.rad2deg(np.array(f1.get('th')))
lon1 = np.arange(0,360,360/2/len(lat1))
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

# %%
ux_2d, uy_2d = x1_l2, y1_l2
_vm = 1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon1, lat1, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon1, lat1, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}$, $\\nu=-283$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
# axn.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axn.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig29.png', dpi=200)

# %%
ux_2d, uy_2d = x1_n2, y1_n2
_vm = 1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon1, lat1, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon1, lat1, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m}$, $\\nu=-279$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
# axn.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axn.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
# axs.plot(lon, [-37]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig30.png', dpi=200)

# %%
data = np.load('/scratch/seismo/mandowara/2024_04/mode_profiles/lct_5_3_rossby.npz')
latN = data['lat']
lon = np.arange(0, 360, 2.5)
m, freq_lims = 3, [-264-15, -264+15]
rfN = find_rotation_factor(data['uy'], latN, 0)
uy_2d = get_eigenfunction_2d(apply_rotation_factor(data['uy'], rfN), m ,lon)
ux_2d = get_eigenfunction_2d(apply_rotation_factor(data['ux'], rfN), m ,lon)

_vm = 1.1
fig = plt.figure(figsize=(5,8))
axn = fig.add_axes([0.01,0.42,0.98,0.4], projection=proj_N)
imn = axn.pcolormesh(lon, latN, ux_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
axs = fig.add_axes([0.01,0.01,0.98,0.4], projection=proj_N)
ims = axs.pcolormesh(lon, latN, uy_2d, cmap='RdBu_r', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
gl  = axs.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
cax = fig.add_axes([0.1, 0.9, 0.8, 0.03])
cax.set_title(f'$m={m},\\nu={np.mean(freq_lims)}$ nHz', pad=8)
plt.colorbar(imn, cax=cax, orientation='horizontal')
plt.annotate(r'$u_x$ [m/s]', (0.08,0.57), xytext=(0.08,0.57), textcoords='figure fraction', rotation=90)
plt.annotate(r'$u_y$ [m/s]', (0.08,0.18), xytext=(0.08,0.18), textcoords='figure fraction', rotation=90)
axn.plot(lon, [62]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [62]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axn.plot(lon, [-62]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
axs.plot(lon, [-62]*len(lon), '--', color='magenta', transform=ccrs.Geodetic())
plt.savefig('/scratch/seismo/mandowara/2024_S3/fig35.png', dpi=200)

# %%
ux_2d.shape
