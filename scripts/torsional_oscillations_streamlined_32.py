# %%

import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from scipy.ndimage import gaussian_filter
from astropy.io import fits
from inertial_mode import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse

cmap_colors = [
    (0, '#0000ff'),  # blue
    # (0.2, '#ffff00'),  # yellow
    (0.48, "#0af0f0"),  # green
    (0.5, '#ffffff'),  # white
    (0.52, "#ebef0c"),  # yellow
    # (0.8, '#00ffff'),  # cyan
    (1, '#ff0000')  # red
]
cmap_custom = LinearSegmentedColormap.from_list('custom_cmap', cmap_colors)

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

def gaussian_filter_nan(data, sigma, axes):
    data_nan = np.isnan(data)
    data[data_nan] = 0
    filtered_data = gaussian_filter(data, sigma=sigma, axes=axes)
    norm = gaussian_filter((~data_nan).astype(float), sigma=sigma, axes=axes)
    filtered_data[norm>0] /= norm[norm>0]
    filtered_data[norm==0] = np.nan
    return filtered_data
# %%

r_idx = -1
inp= '/scratch/seismo/mandowara/HMIRDA05'
lon_stony= np.load(inp+'/metadata.npz')['loncm']
lat = np.load(inp+'/metadata.npz')['lat']
t = np.load(inp+'/metadata.npz')['t_mid_dec']
r = np.load(inp+'/metadata.npz')['r']

up_stony = fits.getdata(inp+'/BBux_stony_intp.fits')
ut_stony = -fits.getdata(inp+'/BBuy_stony_intp.fits')
ut_stony = expand_grid_all_lats(ut_stony, lat)[0]
up_stony, lat, colat = expand_grid_all_lats(up_stony, lat)
# up_stony[...,abs(lon_stony)>30] = np.nan
# ut_stony[...,abs(lon_stony)>30] = np.nan
up_stony, ut_stony = up_stony[:,r_idx], ut_stony[:,r_idx]
colat_rad = np.deg2rad(colat)
nt, nlat, nlon = up_stony.shape
lat_val = abs(lat)<=85.

# %%

infile = '/data/seismo/zhichao/codes/proj_drot/dwnld-globalhs/output/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx]))
om_t = hdus['rot_nHz'].data[:,r_index]  # [nHz], dimensions: [t,lat]
latMesh = np.concatenate((latMesh, -latMesh))
dr_sort = np.argsort(latMesh)
latMesh = latMesh[dr_sort]
ind_rm = np.where(latMesh == 0.0)[0][0]
latMesh = np.delete(latMesh, ind_rm)  # remove the zero latitude point to avoid duplication
tmesh = hdus['time'].data['tstart']  # in days since 1977-01-01

om_t = np.concatenate((om_t, om_t), axis=-1)[:,dr_sort]
om_t = np.delete(om_t, ind_rm, axis=1)  # remove the zero latitude point to avoid duplication
om_var = om_t - np.nanmean(om_t, axis=0)[None,:]  # remove temporal mean
om_varsm = gaussian_filter(om_var, sigma=(5,1), axes=(0,1))

# convert u10 chararray (possibly bytes) to numpy datetime64 array
tchar = hdus['time'].data['tstart']  # u10 chararray
tstr = np.array([s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in tchar])
time_dt = tstr.astype('datetime64')  # numpy array of datetime64

# optional: days/years since 1977-01-01
epoch = np.datetime64('1977-01-01')
t_days = (time_dt - epoch).astype('timedelta64[D]').astype(int)
tmesh = t_days  # in days since 1977-01-01 (replace existing tmesh if desired)
tmesh_years = t_days / 365.25 + 1977  # in fractional years

dom_var = np.gradient(om_varsm, tmesh_years*365.25*86400, axis=0, edge_order=2)  # convert from per day to per second

# %%

ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
RS = 0
Rsun = 6.96e8  # radius of the sun in meters

ffiles_og = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/*.npz')

for f in ffiles:
    data = np.load(f)
    # rs_all = data['rs_all']
    rs_all = data['rs_sm_mavg']
    RS += rs_all
# RS[:, ~lat_val] = np.nan

t_cm = data['t_cm_mavg']
n_split = len(t_cm)

### duphi/dt = (-1/r)(2 cot_theta RS + dRS/dtheta)
RS_grad = np.zeros((n_split, nlat))
for j in range(n_split):
    RS_grad[j] = -np.gradient(RS[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])

RS[:, abs(lat)>85.] = np.nan
RS_grad[:, abs(lat)>85.] = np.nan

# %%

##### up_stony = (up_stony + up_stony[:,:,::-1])/2.

#### Zonal flows from rda maps
# up_sym = np.nanmean(np.concatenate((up_stony, up_stony[:,:,::-1]), axis=1), axis=1)
# osc = np.nanmean(up_sym, axis=-1)-np.nanmean(up_sym, axis=(0,-1))[None]
# osc_sm = np.nanmean(osc[:192*(nt//192)].reshape(nt//192,192,nlat), axis=1)  # average in 72-day bins
# osc_sm = gaussian_filter_nan(osc_sm, sigma=(5,1), axes=(0,1))
# dosc_sm = np.gradient(osc_sm, t*365.25*86400, axis=0, edge_order=2)

### averaging flows over small time intervals to reduce noise and contribution from things like supergranulation and torsional oscillations
factor_syn = 4
up_stony_new = np.nanmean(up_stony[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn, nlat, nlon), axis=1)
ut_stony_new = np.nanmean(ut_stony[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn, nlat, nlon), axis=1)
t_new = np.nanmean(t[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn), axis=1)
nt_new = len(t_new)

# ### removing longitude average to reduce the contribution from the mean flow (Zonal flows and Meridional circulation) and focus on the oscillatory component
# up_stony_new = up_stony_new - np.nanmean(up_stony_new, axis=-1, keepdims=True)
# ut_stony_new = ut_stony_new - np.nanmean(ut_stony_new, axis=-1, keepdims=True)

rs_full = np.nanmean(up_stony_new * ut_stony_new, axis=-1)  # Reynolds stress proxy, dimensions: [t,lat]
# mask_rsfull = np.isnan(rs_full)
factor_72 = int(192/factor_syn)
rs_full_sm1 = np.nanmean(rs_full[:factor_72*(nt_new//factor_72)].reshape(nt_new//factor_72,factor_72,nlat), axis=1)  # average in 72-day bins
rs_full_sm1 = (rs_full_sm1-rs_full_sm1[:,::-1])/2.  # anti-symmetrize about the equator
t_rsfull = np.nanmean(t_new[:factor_72*(nt_new//factor_72)].reshape(nt_new//factor_72,factor_72), axis=1)
rs_full_sm = gaussian_filter_nan(rs_full_sm1, sigma=(5,1), axes=(0,1))

RS_full_grad = np.zeros_like(rs_full_sm)
for j in range(rs_full_sm.shape[0]):
    RS_full_grad[j] = -np.gradient(rs_full_sm[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])

rs_full_sm[:, abs(lat)>85.] = np.nan
RS_full_grad[:, abs(lat)>85.] = np.nan

# %%
### butterfly diagram

# #!/usr/bin/env python3
# from astropy.wcs import WCS
# from matplotlib.ticker import MaxNLocator

# def imshow1(ax, img, h):
#     ny, nx = img.shape
#     [xl,xh], [yl,yh] = WCS(h).wcs_pix2world([0.5, nx+0.5], [0.5, ny+0.5], 1)
#     im = ax.imshow(img, origin='lower', interpolation='nearest', aspect='auto',
#               clim=clim, cmap='gray', extent=[xl, xh, yl, yh])
#     print (yl, yh, xl, xh)
#     # ax.tick_params(axis='y', which='minor', left=False, right=False)
#     # yticks = [-90,-60,-45,-30,-15,0,15,30,45,60,90]
#     # ax.set_yticks(np.sin(np.deg2rad(yticks)))
#     # ax.set_yticklabels(['$%g\\degree$' % (v) for v in yticks])
#     # ax.set_ylim(-1,1)
#     # ax.set_ylabel('Latitude')
#     # ax.set_title(title)
#     # l, b, w, h = ax.get_position().bounds
#     # cax = fig.add_axes([l+1.03*w, b, 0.02*w, h])
#     # fig.colorbar(im, cax=cax, ticks=MaxNLocator(nbins=2, symmetric=True))
#     # cax.set_title('$B_r$ [G]', fontsize='medium')

# clim = (-10,10)

# infile = '/scratch/seismo/mandowara/dwn/data/Br_reduced.fits'
# hdus = fits.open(infile)

# cdelt1_orig = 27.2753/3600
# cdelt1_bin = 27.2753/36

# # imshow1(axs[1], hdus['rebin'].data, hdus['rebin'].header,
# #         f"Rebin $B_r$ (hmi.b_synoptic) from {cdelt1_orig:.4f} to {cdelt1_bin:.4f} day/pix\n($0.1\\degree\\rightarrow10\\degree$/pix in Carrington longitude)")

# Br_syn = np.asarray(hdus['daily-sampling'].data)

# x = np.linspace(2010.39, 2024.8, hdus['daily-sampling'].data.shape[1])
# y = np.rad2deg(np.arcsin(np.linspace(-1, 1, hdus['daily-sampling'].data.shape[0])))
# axs[2].pcolormesh(x, y, Br_syn, rasterized=True, cmap='jet', shading='auto', vmax=10, vmin=-10)
# plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(G)')

# # overlay contours of Br_syn on the pcolormesh in axs[2]
# levels = np.linspace(-10, 10, 11)  # match pcolormesh vmin/vmax
# cs = axs[2].contour(x, y, Br_syn, levels=levels, colors='k', linewidths=0.6, alpha=0.8)
# # emphasize zero contour
# axs[2].contour(x, y, Br_syn, levels=[0.0], colors='white', linewidths=1.2, alpha=0.9, linestyles='-')
# # optional: label a subset of contour lines
# axs[2].clabel(cs, fmt='%g', fontsize=8, inline=True)

npz = np.load('/data/seismo/mandowara/ext_data/bfly_smoothed.npz')
year = npz['arr_0']
latdeg = npz['arr_1']
bfly = npz['arr_2']

# bfly[:, abs(latdeg)>75.] = 0.

# bfly_sm = gaussian_filter(bfly, sigma=(1.4,0.7), axes=(0,1))
# bfly_sm = gaussian_filter(bfly_sm, sigma=(500), axes=(0))

# plt.pcolormesh(year,latdeg,bfly.T,cmap=cmap,vmin=0,vmax=0.6)


# %%

fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
axs = axs.ravel()

_vm_der = 4
levels = [0.025]

_vm = np.nanmax(np.abs(RS))
axs[0].pcolormesh(t_cm, lat, RS.T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
# axs[0].set_title('(a) Reynolds Stress from modes'+'\n'+r'$Q_{\theta\phi}^{\rm mode}$', pad=20)
# two-line title with different font sizes
axs[0].text(0.5, 1.18, '(a) Reynolds Stress from modes', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[0].text(0.5, 1.03, r'$Q_{\theta\phi}^{\rm mode}$', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical', label='(m$^2$/s$^2$)')
axs[0].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

axs[1].pcolormesh(t_cm, lat, 1e7* RS_grad.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
# axs[1].set_title('(b) Acceleration from modes'+'\n'+r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q_{\theta\phi}^{\rm mode} \right]$', pad=20)
# two-line title with different font sizes
axs[1].text(0.5, 1.18, '(b) Acceleration from modes', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[1].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q_{\theta\phi}^{\rm mode} \right]$', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[1].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[1].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

axs[2].pcolormesh(t_rsfull, lat, rs_full_sm.T, cmap=cmap_custom, shading='auto', rasterized=True, vmax=_vm, vmin=-_vm)
plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(m$^2$/s$^2$)')
# axs[2].set_title('(c) Total Reynolds Stress'+'\n'+r'$Q_{\theta\phi}^{\rm tot}$', pad=20)
# two-line title with different font sizes
axs[2].text(0.5, 1.18, '(c) Total Reynolds Stress', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[2].text(0.5, 1.03, r'$Q_{\theta\phi}^{\rm tot}$', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[2].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

axs[3].pcolormesh(t_rsfull, lat, 1e7* RS_full_grad.T, cmap='bwr', shading='auto', rasterized=True, vmax=_vm_der, vmin=-_vm_der)
plt.colorbar(axs[3].collections[0], ax=axs[3], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
# axs[3].set_title('(d) Total Reynolds Stress Acceleration'+'\n'+r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q_{\theta\phi}^{\rm tot} \right]$', pad=20)
# two-line title with different font sizes
axs[3].text(0.5, 1.18, '(d) Total Reynolds Stress Acceleration', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[3].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q_{\theta\phi}^{\rm tot} \right]$', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[3].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

for a in axs:
    ell = Ellipse((2019, 75), width=7, height=25,
                angle=0, edgecolor='dimgrey', facecolor='none',
                linewidth=2, alpha=0.8, zorder=5)
    a.add_patch(ell)

axs[0].set_xlim(t.min(), t.max())
axs[0].set_yticks(np.arange(-90,91,30))
axs[0].set_ylabel('Latitude')
axs[2].set_ylabel('Latitude')
axs[2].set_xlabel('Time (years)')
axs[3].set_xlabel('Time (years)')
axs[3].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[3].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/RS_derivative_22.pdf', bbox_inches='tight')
plt.show()

# %%

fig, axs = plt.subplots(3, 2, figsize=(10, 12), sharex=True, sharey=True)
axs = axs.ravel()

_vm_der = 1

RS_mr = RS - np.nanmean(RS, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
_vm = np.nanmax(np.abs(RS_mr))
axs[0].pcolormesh(t_cm, lat, RS_mr.T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
# axs[0].set_title('Reynolds Stress from modes'+'\n'+r'$\delta_t Q_{\theta\phi}^{\rm mode}$', pad=20)
# two-line title with different font sizes
axs[0].text(0.5, 1.18, '(a) Reynolds Stress from modes', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[0].text(0.5, 1.03, r'$\delta_t Q_{\theta\phi}^{\rm mode}$', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical', label='(m$^2$/s$^2$)')
axs[0].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


RS_grad_mr = RS_grad - np.nanmean(RS_grad, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[1].pcolormesh(t_cm, lat, 1e7 * RS_grad_mr.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
# axs[1].set_title('Acceleration from modes'+'\n'+r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta \delta_t Q_{\theta\phi}^{\rm mode} \right]$', pad=20)
# two-line title with different font sizes
axs[1].text(0.5, 1.18, '(b) Acceleration from modes', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[1].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta \delta_t Q_{\theta\phi}^{\rm mode} \right]$', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[1].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


rs_full_sm_mr = rs_full_sm - np.nanmean(rs_full_sm, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[2].pcolormesh(t_rsfull, lat, rs_full_sm_mr.T, cmap=cmap_custom, shading='auto', rasterized=True, vmax=_vm, vmin=-_vm)
plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(m$^2$/s$^2$)')
# axs[2].set_title('Total Reynolds Stress'+'\n'+r'$\delta_t Q_{\theta\phi}^{\rm tot}$', pad=20)
# two-line title with different font sizes
axs[2].text(0.5, 1.18, '(c) Total Reynolds Stress', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[2].text(0.5, 1.03, r'$\delta_t Q_{\theta\phi}^{\rm tot}$', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[2].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


RS_full_grad_mr = RS_full_grad - np.nanmean(RS_full_grad, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[3].pcolormesh(t_rsfull, lat, 1e7 * RS_full_grad_mr.T, cmap='bwr', shading='auto', rasterized=True, vmax=_vm_der, vmin=-_vm_der)
plt.colorbar(axs[3].collections[0], ax=axs[3], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
# axs[3].set_title('Total Reynolds Stress Acceleration'+'\n'+r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta\delta_t Q_{\theta\phi}^{\rm tot} \right]$', pad=20)
# two-line title with different font sizes
axs[3].text(0.5, 1.18, '(d) Total Reynolds Stress Acceleration', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[3].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta\delta_t Q_{\theta\phi}^{\rm tot} \right]$', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[3].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


_vm = 4
axs[4].set_ylim(-90,90)
axs[4].pcolormesh(tmesh_years, latMesh[1:-1], 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*om_varsm)[:,1:-1].T, cmap='jet', shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
# axs[4].set_title('Rotation rate'+'\n'+r'$\Omega/2\pi$', pad=20)
# axs[4].set_title('Rotation rate'+'\n'+r'$R_\odot\sin\theta \delta_t\Omega$', pad=20)
# two-line title with different font sizes
axs[4].text(0.5, 1.18, '(e) Zonal Flows', transform=axs[4].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[4].text(0.5, 1.03, r'$R_\odot\sin\theta \delta_t\Omega$', transform=axs[4].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[4].collections[0], ax=axs[4], orientation='vertical', label='(m/s)')
axs[4].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


dom_var_mr = dom_var - np.nanmean(dom_var, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[5].pcolormesh(tmesh_years, latMesh, 1e7 * 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*dom_var_mr).T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
# axs[5].set_title('Zonal Acceleration'+'\n'+r'$R_\odot\sin\theta\;\frac{\partial \Omega}{\partial t}$', pad=20)
# two-line title with different font sizes
axs[5].text(0.5, 1.18, '(f) Zonal Acceleration', transform=axs[5].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[5].text(0.5, 1.03, r'$R_\odot\sin\theta\;\frac{\partial \Omega}{\partial t}$', transform=axs[5].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[5].collections[0], ax=axs[5], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[5].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

for a in [axs[0], axs[2]]:
    ell = Ellipse((2017, 77), width=9, height=23,
                angle=0, edgecolor='dimgrey', facecolor='none',
                linewidth=2, alpha=0.8, zorder=5)
    a.add_patch(ell)

for a in [axs[1], axs[3], axs[5]]:
    a.plot([2017.5, 2024], [30, 0], color='dimgrey', linewidth=2)
    a.plot([2017.5, 2024], [-30, 0], color='dimgrey', linewidth=2)
    a.plot([2014.5, 2022.5], [90, 55], color='dimgrey', linewidth=2)

axs[0].set_xlim(t.min(), t.max())
axs[4].set_yticks(np.arange(-90,91,30))
axs[0].set_ylabel('Latitude')
axs[2].set_ylabel('Latitude')
axs[4].set_ylabel('Latitude')
axs[4].set_xlabel('Time (years)')
axs[5].set_xlabel('Time (years)')
axs[4].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[4].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/zonalFlows_vs_RS_GH32.pdf', bbox_inches='tight')
plt.show()

# %%
