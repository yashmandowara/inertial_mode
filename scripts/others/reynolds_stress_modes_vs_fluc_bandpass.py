# %%

import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from scipy.ndimage import gaussian_filter
from astropy.io import fits
from inertial_mode.config import (EF_DIR, EXT_DATA_FOLDER, FIG_DIR,
                                  GLOBAL_HS_FITS, SFF_DIR, ensure_dir)
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats,
                                       find_amplitude_correction_old,
                                       read_flowmaps)
from inertial_mode.plotting_helpers import (gaussian_filter_nan,
                                            math_ticklabel0,
                                            mathdegree_ticklabel)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse

cmap_colors = [
    (0, '#0000ff'),  # blue
    # (0.2, '#ffff00'),  # yellow
    (0.48, "#00ff00"),  # green
    (0.5, '#ffffff'),  # white
    (0.52, "#ebef0c"),  # yellow
    # (0.8, '#00ffff'),  # cyan
    (1, '#ff0000')  # red
]
# cmap_colors = [
#     (0, '#0072B2'),  # Blue
#     (0.3, "#009E73"),  # Green
#     (0.48, "#D55E00"),  # Vermillion
#     (0.5, '#ffffff'),  # white
#     (0.52, "#CC79A7"),  # Reddish Purple
#     (0.7, "#F0E442"),  # Yellow
#     (1, '#56B4E9')  # Sky Blue
# ]
cmap_custom = LinearSegmentedColormap.from_list('custom_cmap', cmap_colors)

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%

r_idx = -1
up, ut, lat, lon, r, t, dt = read_flowmaps('hmi_rda_05_new_300')
ut = expand_grid_all_lats(ut, lat)[0]
up, lat, colat = expand_grid_all_lats(up, lat)
up, ut, r = up[:,r_idx][:,None], ut[:,r_idx][:,None], r[r_idx][None]
colat_rad = np.deg2rad(colat)
nt, nr, nlat, nlon = up.shape
lat_val = abs(lat)<=85.

# %%

infile = f'{GLOBAL_HS_FITS}'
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
### butterfly diagram
## Data from yuto

npz = np.load(f'{EXT_DATA_FOLDER}/bfly_smoothed.npz')
year = npz['arr_0']
latdeg = npz['arr_1']
bfly = npz['arr_2']

# %%

ffiles = glob.glob(f'{EF_DIR}/*.npz')
RS = 0
Rsun = 6.96e8  # radius of the sun in meters

ffiles_og = glob.glob(f'{SFF_DIR}/*.npz')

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

### averaging flows over small time intervals to reduce noise and contribution from things like supergranulation and torsional oscillations
factor_syn = 4
up_new = np.nanmean(up[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn, nlat, nlon), axis=1)
ut_new = np.nanmean(ut[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn, nlat, nlon), axis=1)
t_new = np.nanmean(t[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn), axis=1)
nt_new = len(t_new)

rs_full = np.nanmean(up_new * ut_new, axis=-1)  # Reynolds stress proxy, dimensions: [t,lat]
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
###### RS inertial frequency range

ac_type = 'old'
# fup = calculate_fft_custom_window(up, 'none', ac_type)
# fut = calculate_fft_custom_window(ut, 'none', ac_type)
# frs = fup * np.conj(fut)  # cross-spectrum
rs = up * ut  # Reynolds stress proxy in time domain
window = np.where(np.isfinite(up), 1.0, np.nan)
frs= calculate_fft_custom_window(rs, 'none', ac_type)
ac = find_amplitude_correction_old(up)
freq = calculate_frequency(nt, dt)
# freq_sh = np.fft.fftshift(freq)
## do we want to incclude the yearly stuff or not
freq_mask = (abs(freq)<=2*456) & (abs(freq)>31.7)
frs_filt = np.zeros_like(frs)
frs_filt[freq_mask] = frs[freq_mask]
rs_filt = np.fft.ifftn(frs_filt, axes=(0, -1)).real
rs_filt /= ac  # apply amplitude correction
rs_filt *= window  # apply window
rs_inertial = np.nanmean(rs_filt, axis=-1)  # average over longitude to get Reynolds stress proxy in time domain, dimensions: [t,lat]

# %%

rs_inertial_sm = gaussian_filter_nan(rs_inertial, sigma=(50,2), axes=(0,1))


# %%

fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
axs = axs.ravel()

_vm_der = 2
levels = [0.025]

_vm = np.nanmax(np.abs(RS))
axs[0].pcolormesh(t_cm, lat, RS.T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[0].text(0.5, 1.18, '(a) Reynolds Stress from modes', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[0].text(0.5, 1.03, r'$Q_{\theta\phi}^{\rm mode}$', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical', label='(m$^2$/s$^2$)')
axs[0].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

axs[1].pcolormesh(t_cm, lat, 1e7* RS_grad.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[1].text(0.5, 1.18, '(b) Acceleration from modes', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[1].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q_{\theta\phi}^{\rm mode} \right]$', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[1].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[1].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

# axs[2].pcolormesh(t_rsfull, lat, rs_full_sm.T, cmap=cmap_custom, shading='auto', rasterized=True, vmax=_vm, vmin=-_vm)
axs[2].pcolormesh(t, lat, rs_inertial_sm[:,-1].T, cmap=cmap_custom, shading='auto', rasterized=True, vmax=_vm, vmin=-_vm)
plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(m$^2$/s$^2$)')
axs[2].text(0.5, 1.18, '(c) Total Reynolds Stress', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[2].text(0.5, 1.03, r'$Q_{\theta\phi}^{\rm tot}$', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[2].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

axs[3].pcolormesh(t_rsfull, lat, 1e7* RS_full_grad.T, cmap='bwr', shading='auto', rasterized=True, vmax=_vm_der, vmin=-_vm_der)
plt.colorbar(axs[3].collections[0], ax=axs[3], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[3].text(0.5, 1.18, '(d) Total Reynolds Stress Acceleration', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[3].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q_{\theta\phi}^{\rm tot} \right]$', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[3].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

for a in axs:
    ell = Ellipse((2019, 75), width=7, height=25,
                angle=0, edgecolor='dimgrey', facecolor='none',
                linewidth=2, alpha=0.8, zorder=5)
    a.add_patch(ell)

axs[0].set_xlim(t_new.min(), t_new.max())
axs[0].set_yticks(np.arange(-90,91,30))
axs[0].set_ylabel('Latitude')
axs[2].set_ylabel('Latitude')
axs[2].set_xlabel('Time (years)')
axs[3].set_xlabel('Time (years)')
axs[3].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[3].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/RS_derivative_22_filt.pdf', bbox_inches='tight')
plt.show()

# %%

# %%

fig, axs = plt.subplots(3, 2, figsize=(10, 12), sharex=True, sharey=True)
axs = axs.ravel()

_vm_der = 1

RS_mr = RS - np.nanmean(RS, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
_vm = np.nanmax(np.abs(RS_mr))
axs[0].pcolormesh(t_cm, lat, RS_mr.T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[0].text(0.5, 1.18, '(a) Reynolds Stress from modes', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[0].text(0.5, 1.03, r'$\delta_t Q_{\theta\phi}^{\rm mode}$', transform=axs[0].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical', label='(m$^2$/s$^2$)')
axs[0].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)

# #### the results are same, no need to do it again
# # RS_grad_mr = np.zeros_like(RS_mr)
# # for j in range(RS_mr.shape[0]):
# #     RS_grad_mr[j] = -np.gradient(RS_mr[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])
# # RS_grad_mr[:, abs(lat)>85.] = np.nan

RS_grad_mr = RS_grad - np.nanmean(RS_grad, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[1].pcolormesh(t_cm, lat, 1e7 * RS_grad_mr.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[1].text(0.5, 1.18, '(b) Acceleration from modes', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[1].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta \delta_t Q_{\theta\phi}^{\rm mode} \right]$', transform=axs[1].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[1].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


rs_full_sm_mr = rs_full_sm - np.nanmean(rs_full_sm, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[2].pcolormesh(t_rsfull, lat, rs_full_sm_mr.T, cmap=cmap_custom, shading='auto', rasterized=True, vmax=_vm, vmin=-_vm)
plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(m$^2$/s$^2$)')
axs[2].text(0.5, 1.18, '(c) Total Reynolds Stress', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[2].text(0.5, 1.03, r'$\delta_t Q_{\theta\phi}^{\rm tot}$', transform=axs[2].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[2].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


RS_full_grad_mr = RS_full_grad - np.nanmean(RS_full_grad, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[3].pcolormesh(t_rsfull, lat, 1e7 * RS_full_grad_mr.T, cmap='bwr', shading='auto', rasterized=True, vmax=_vm_der, vmin=-_vm_der)
plt.colorbar(axs[3].collections[0], ax=axs[3], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
axs[3].text(0.5, 1.18, '(d) Total Reynolds Stress Acceleration', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[3].text(0.5, 1.03, r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta\delta_t Q_{\theta\phi}^{\rm tot} \right]$', transform=axs[3].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
axs[3].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


_vm = 4
axs[4].set_ylim(-90,90)
axs[4].pcolormesh(tmesh_years, latMesh[1:-1], 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*om_varsm)[:,1:-1].T, cmap='jet', shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[4].text(0.5, 1.18, '(e) Zonal Flows', transform=axs[4].transAxes, ha='center', va='bottom', fontsize=14, fontfamily='serif')
axs[4].text(0.5, 1.03, r'$R_\odot\sin\theta \delta_t\Omega$', transform=axs[4].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
plt.colorbar(axs[4].collections[0], ax=axs[4], orientation='vertical', label='(m/s)')
axs[4].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6,alpha=0.8)


dom_var_mr = dom_var - np.nanmean(dom_var, axis=0)[None,:]  # remove temporal mean to focus on oscillatory component
axs[5].pcolormesh(tmesh_years, latMesh, 1e7 * 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*dom_var_mr).T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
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

axs[0].set_xlim(t_new.min(), t_new.max())
axs[4].set_yticks(np.arange(-90,91,30))
axs[0].set_ylabel('Latitude')
axs[2].set_ylabel('Latitude')
axs[4].set_ylabel('Latitude')
axs[4].set_xlabel('Time (years)')
axs[5].set_xlabel('Time (years)')
axs[4].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[4].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/zonalFlows_vs_RS_GH32_filt.pdf', bbox_inches='tight')
plt.show()

# %%
