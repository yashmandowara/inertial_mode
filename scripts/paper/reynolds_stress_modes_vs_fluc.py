# %% ## packages and declerations

import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from astropy.io import fits
from inertial_mode.config import (EF_DIR, EXT_DATA_FOLDER, FIG_DIR,
                                  GLOBAL_HS_FITS, MAIN_FOLDER_fd05, ensure_dir)
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import (expand_grid_all_lats,
                                       nansmooth_gaussian, read_flowmaps)
from inertial_mode.plotting_helpers import (gaussian_filter_nan,
                                            math_ticklabel0,
                                            mathdegree_ticklabel,
                                            mathdegree_ticklabel0)
from matplotlib.colors import LinearSegmentedColormap

# cmap_colors = [
#     (0, '#0000ff'),  # blue
#     (0.48, "#00ff00"),  # green
#     (0.5, '#ffffff'),  # white
#     (0.52, "#ebef0c"),  # yellow
#     (1, '#ff0000')  # red
# ]
cmap_colors = [
    # (0,    '#08306b'),  # dark navy
    (0, "#0000ff"),  # blue
    # (0.35, '#4dac26'),  # green  ← distinct hue jump
    (0.48, "#6feebfbd"),  # pale green
    (0.5,  '#f7f7f7'),  # off-white
    (0.52, "#f0e51d"),  # pale pink
    # (0.65, '#d01c8b'),  # magenta ← distinct hue jump
    (1, '#ca0020'),  # red
    # (1,    '#67001f'),  # dark maroon
]
cmap_custom = LinearSegmentedColormap.from_list('custom_cmap', cmap_colors)

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 100
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
# %% ## flowmaps

r_idx = -1
up, ut, lat, lon, r, t, dt = read_flowmaps('hmi_rda_05_new_300')
ut = expand_grid_all_lats(ut, lat)[0]
up, lat, colat = expand_grid_all_lats(up, lat)
up, ut, r = up[:,r_idx][:,None], ut[:,r_idx][:,None], r[r_idx][None]
colat_rad = np.deg2rad(colat)
nt, nr, nlat, nlon = up.shape
lat_val = abs(lat)<=85.
DT = 3840; dttt = 960
Rsun = 6.96e8  # radius of the sun in meters

# %% rotation data from GH

infile = f'{GLOBAL_HS_FITS}'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx])) # r[r_idx], 1.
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
tmesh = t_days
tmesh_years = t_days / 365.25 + 1977

# compute time step (seconds) assuming roughly uniform sampling
Nt = om_varsm.shape[0]
t_seconds = (tmesh_years - tmesh_years[0]) * 365.25 * 86400.0
Dt = np.median(np.diff(t_seconds))

# FFT-based time derivative: d/dt <-> (i*omega) * FFT
fft_data = np.fft.fft(om_var, axis=0)
freqs = np.fft.fftfreq(Nt, d=Dt) # cycles per second
omega = 2.0 * np.pi * freqs      # angular frequency (rad/s)
deriv_fft = (1j * omega)[:, None] * fft_data
mask = abs(freqs) <= 1/(3*365.25*86400)
deriv_fft[~mask, :] = 0
dom_var_fft = np.fft.ifft(deriv_fft, axis=0).real
dom_var = dom_var_fft

# %% ## extracted modes

ffiles = glob.glob(f'{EF_DIR}/*.npz')
RS = 0

for f in ffiles:
    data = np.load(f)
    rs_all = data['rs_sm_mavg']
    RS += rs_all

t_cm = data['t_cm_mavg']
n_split = len(t_cm)

### duphi/dt = (-1/r)(2 cot_theta RS + dRS/dtheta)
RS_grad = np.zeros((n_split, nlat))
for j in range(n_split):
    RS_grad[j] = -np.gradient(RS[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])
    # RS_grad[j] = -1/((np.sin(colat_rad))**2 *Rsun*r[r_idx]) * project_onto_legendre_1c(RS[j]*(np.sin(colat_rad))**2, lat, symmetry='-', method='l_fix', l_cutoff=25)[0]

RS[:, ~lat_val] = np.nan
RS_grad[:, ~lat_val] = np.nan

# %% ## RS_tot

### averaging flows over small time intervals to reduce noise and contribution from things like supergranulation and torsional oscillations
factor_syn = 1
up_new = np.nanmean(up[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn, nlat, nlon), axis=1)
ut_new = np.nanmean(ut[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn, nlat, nlon), axis=1)
t_new = np.nanmean(t[:factor_syn*(nt//factor_syn)].reshape(nt//factor_syn, factor_syn), axis=1)
nt_new = len(t_new)

# ### removing longitude average to reduce the contribution from the mean flow (Zonal flows and Meridional circulation) and focus on the oscillatory component
# up_new = up_new - np.nanmean(up_new, axis=-1, keepdims=True)
# ut_new = ut_new - np.nanmean(ut_new, axis=-1, keepdims=True)

rs_full = np.nanmean(up_new * ut_new, axis=-1)  # Reynolds stress proxy, dimensions: [t,lat]
# mask_rsfull = np.isnan(rs_full)
factor_72 = int(192/factor_syn)
rs_full_sm1 = np.nanmean(rs_full[:factor_72*(nt_new//factor_72)].reshape(nt_new//factor_72,factor_72,nlat), axis=1)  # average in 72-day bins
rs_full_sm1 = (rs_full_sm1-rs_full_sm1[:,::-1])/2.  # anti-symmetrize about the equator
t_rsfull = np.nanmean(t_new[:factor_72*(nt_new//factor_72)].reshape(nt_new//factor_72,factor_72), axis=1)
rs_full_sm = gaussian_filter_nan(rs_full_sm1, sigma=(5,1), axes=(0,1))
# gaussian_filter_nan used to zero the caller's NaNs in place; rs_full_sm1 is
# reused below (panel (e) and the RSS_act/RSS_quiet means) and relies on that.
rs_full_sm1 = np.nan_to_num(rs_full_sm1)

RS_full_grad = np.zeros_like(rs_full_sm)
for j in range(rs_full_sm.shape[0]):
    RS_full_grad[j] = -np.gradient(rs_full_sm[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])

rs_full_sm[:, ~lat_val] = np.nan
RS_full_grad[:, ~lat_val] = np.nan

## Non symmetrized
rs_full_unsym = np.nanmean(rs_full[:factor_72*(nt_new//factor_72)].reshape(nt_new//factor_72,factor_72,nlat), axis=1)
rs_full_unsym = gaussian_filter_nan(rs_full_unsym, sigma=(5,1), axes=(0,1))

RS_full_unsym_grad = np.zeros_like(rs_full_unsym)
for j in range(rs_full_unsym.shape[0]):
    RS_full_unsym_grad[j] = -np.gradient(rs_full_unsym[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])

rs_full_unsym[:, ~lat_val] = np.nan
RS_full_unsym_grad[:, ~lat_val] = np.nan

# %% ### RS_MZ interplay of torsional oscillation/zonal flows and meridional circulation

folder = f'{MAIN_FOLDER_fd05}/'
lat_og = np.load(folder + 'metadata.npz')['lat']

## aproach 1: use the raw data to compute the constant offset for the meridional circulation, then add it back to the interpolated data to get the full meridional circulation, and then compute the Reynolds stress proxy from the full meridional circulation and zonal flows. This approach is necessary because the raw files still have 1 year systematics
# ut_raw = -fits.getdata(folder + 'uy_stony_raw.fits')[:,-1]
# ut_raw = expand_grid_all_lats(ut_raw, lat_og)[0]
# mc_const = np.nanmean(ut_raw, axis=(0,-1))

# ut_st = -fits.getdata(folder + 'BBuy_stony_intp.fits')[:,-1]
# ut_st = expand_grid_all_lats(ut_st, lat_og)[0]
# ut_mc = np.nanmean(ut_st, axis=(-1)) + mc_const

# up_st = fits.getdata(folder + 'BBux_stony_intp.fits')[:,-1]
# up_st = expand_grid_all_lats(up_st, lat_og)[0]
# up_zf = np.nanmean(up_st, axis=-1) - np.nanmean(up_st, axis=(0,-1))

# up_raw = fits.getdata(folder + 'ux_stony_raw.fits')[:,-1]
# up_raw_zf = up_raw - np.nanmean(up_raw, axis=(0), keepdims=True)

# ## using this approach as its simpler and has similar results
# ## approach 2: using raw data only, and hoping that the longitudinal averaging removes the systematics. This approach is less ideal because the raw data has more noise and systematics, but it serves as a sanity check for the first approach
# ut_raw = -fits.getdata(folder + 'uy_stony_raw.fits')[:,-1]
# ut_raw = expand_grid_all_lats(ut_raw, lat_og)[0]
# ut_mc = np.nanmean(ut_raw, axis=(-1))

# up_raw = fits.getdata(folder + 'ux_stony_raw.fits')[:,-1]
# up_raw = expand_grid_all_lats(up_raw, lat_og)[0]
# up_zf = np.nanmean(up_raw, axis=-1) - np.nanmean(up_raw, axis=(0,-1))

# ## approach 3
# ut_raw = -fits.getdata(folder + 'uy_stony_raw.fits')[:,-1]
# ut_raw = expand_grid_all_lats(ut_raw, lat_og)[0]
# mc_const = np.nanmean(ut_raw, axis=(0,-1))

# ut_st = -fits.getdata(folder + 'BBuy_stony_intp.fits')[:,-1]
# ut_st = expand_grid_all_lats(ut_st, lat_og)[0]
# ut_mc = np.nanmean(ut_st, axis=(-1)) + mc_const

# up_raw = fits.getdata(folder + 'ux_stony_raw.fits')[:,-1]
# up_raw = expand_grid_all_lats(up_raw, lat_og)[0]
# up_zf = np.nanmean(up_raw, axis=-1) - np.nanmean(up_raw, axis=(0,-1))


## approach 4: using zonal flows from GH and MC from RDA
## we interpolate the zonal flows to the latitude and time grid of the RDA meridional circulation, and then compute the Reynolds stress proxy from the interpolated zonal flows and the RDA meridional circulation
ut_raw = -fits.getdata(folder + 'uy_stony_raw.fits')[:,-1]
ut_raw = expand_grid_all_lats(ut_raw, lat_og)[0]
ut_mc = np.nanmean(ut_raw, axis=(-1))

zf_GH = 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*om_varsm)
_zf_GH_fn = RegularGridInterpolator(
    (tmesh_years, latMesh), zf_GH, method='linear', bounds_error=False, fill_value=np.nan
)
_TT, _LL = np.meshgrid(t, lat, indexing='ij')
up_zf = _zf_GH_fn((_TT, _LL))  # shape: (len(t_rsfull), len(lat))

rs_zfmc0 = ut_mc * up_zf
rs_zfmc0_bin = np.nanmean(rs_zfmc0[:factor_72*(nt//factor_72)].reshape(nt//factor_72,factor_72,nlat), axis=1)
rs_zfmc0_bin_sm = gaussian_filter_nan(rs_zfmc0_bin, sigma=(5,1), axes=(0,1))

rs_zfmc0_grad = np.zeros_like(rs_zfmc0_bin_sm)
for j in range(rs_zfmc0_bin_sm.shape[0]):
    rs_zfmc0_grad[j] = -np.gradient(rs_zfmc0_bin_sm[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])

rs_zfmc0_bin_sm[:, ~lat_val] = np.nan
rs_zfmc0_grad[:, ~lat_val] = np.nan

# %% ### butterfly diagram
## Data from yuto

npz = np.load(f'{EXT_DATA_FOLDER}/bfly_smoothed.npz')
year = npz['arr_0']
latdeg = npz['arr_1']
bfly = npz['arr_2']

# %% ## 4x2
## Main plot

fig, axs = plt.subplots(4, 2, figsize=(12, 14), sharex=True, sharey=True)
axs = axs.ravel()

_vm_der = 3
_vm     = 4
levels  = [0.025]

im = axs[0].pcolormesh(tmesh_years, latMesh[1:-1],
    1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*om_varsm)[:,1:-1].T,
    cmap='RdBu_r', shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[0].text(0.02, 0.96, '(a)', transform=axs[0].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[0], label=r'$r\sin\theta\;\Delta\Omega$ (m/s)')
axs[0].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

im = axs[1].pcolormesh(tmesh_years, latMesh,
    1e7*1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*dom_var).T,
    cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[1].text(0.02, 0.96, '(b)', transform=axs[1].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[1], label=r'$r\sin\theta\;\frac{\partial \Omega}{\partial t}$ ($10^{-7}$ m/s$^2$)')
axs[1].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

_vm = np.nanmax(np.abs(RS))

im = axs[2].pcolormesh(t_cm, lat, RS.T,
    cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[2].text(0.02, 0.96, '(c)', transform=axs[2].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[2], label=r'$Q^{\rm modes}$ (m$^2$/s$^2$)')
axs[2].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

im = axs[3].pcolormesh(t_cm, lat, 1e7*RS_grad.T,
    cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[3].text(0.02, 0.96, '(d)', transform=axs[3].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[3], label=r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q^{\rm modes} \right]$ ($10^{-7}$ m/s$^2$)')
axs[3].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

im = axs[4].pcolormesh(t_rsfull, lat, rs_full_sm1.T,
    cmap=cmap_custom, shading='auto', rasterized=True, vmax=_vm, vmin=-_vm)
axs[4].text(0.02, 0.96, '(e)', transform=axs[4].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[4], label=r'$Q^{\rm fluc}$ (m$^2$/s$^2$)')
axs[4].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

im = axs[5].pcolormesh(t_rsfull, lat, 1e7*RS_full_grad.T,
    cmap='bwr', shading='auto', rasterized=True, vmax=_vm_der, vmin=-_vm_der)
axs[5].text(0.02, 0.96, '(f)', transform=axs[5].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[5], label=r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q^{\rm fluc} \right]$ ($10^{-7}$ m/s$^2$)')
axs[5].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

im = axs[6].pcolormesh(t_rsfull, lat, rs_zfmc0_bin_sm.T,
    cmap=cmap_custom, shading='auto', rasterized=True, vmin=-65, vmax=65)
axs[6].text(0.02, 0.96, '(g)', transform=axs[6].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[6], label=r'$Q^{\rm MZ}$ (m$^2$/s$^2$)')

im = axs[7].pcolormesh(t_rsfull, lat, 1e7*rs_zfmc0_grad.T,
    cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[7].text(0.02, 0.96, '(h)', transform=axs[7].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axs[7], label=r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q^{\rm MC} \right]$ ($10^{-7}$ m/s$^2$)')

axs[0].set_xlim(t_new.min(), t_new.max())
axs[0].set_yticks(np.arange(-90, 91, 30))

for ax in axs:
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
    ax.tick_params(which='major', length=7, width=1.2)
    ax.tick_params(which='minor', length=4, width=0.9)

for ax in axs[6:]:
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    ax.set_xlabel('Time (years)')

for ax in axs[::2]:
    ax.set_ylabel('Latitude')

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/RS_derivative_42.pdf', bbox_inches='tight')
plt.show()

# %%

# # plot of RS from meridional circulation and zonal flows

# fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
# ax = ax.ravel()

# mesh = ax[0].pcolormesh(t_rsfull, lat, rs_zfmc0_bin_sm.T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-65, vmax=65)
# # ax[0].set_title(r'(a) $u_{\rm MC}u_{\rm ZF}$')
# ax[0].text(0.5, 1.03, r'(a) $Q^{\rm MC}$', transform=ax[0].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
# plt.colorbar(mesh, ax=ax[0], orientation='vertical', label='(m$^2$/s$^2$)')
# ax[0].set_xlabel('Time (years)')
# ax[0].set_ylabel('Latitude')

# mesh = ax[1].pcolormesh(t_rsfull, lat, 1e7 * rs_zfmc0_grad.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
# # ax[1].set_title(r'(b) $- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta u_{\rm MC}u_{\rm ZF} \right]$')
# ax[1].text(0.5, 1.03, r'(b) $- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta Q^{\rm MC} \right]$', transform=ax[1].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')
# plt.colorbar(mesh, ax=ax[1], orientation='vertical', label='($10^{-7}$ m/s$^2$)')
# ax[1].set_xlabel('Time (years)')

# ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
# ax[0].set_yticks(np.arange(-90,91,30))

# plt.tight_layout()
# plt.savefig(f'{FIG_DIR}/RS_MCZF.pdf', bbox_inches='tight')
# plt.show()

# %% ## RS latcuts

fig, ax = plt.subplots(1, 2, figsize=(10, 5), sharex=True)
ax = ax.ravel()
lat_good = abs(lat)<=80.

t_act = [t[2*dttt], t[2*dttt+DT]]
t_quiet = [t[7*dttt], t[7*dttt+DT]]
rs_full_act = np.nanmean(rs_full_sm[(t_rsfull>t_act[0]) & (t_rsfull<t_act[1])], axis=0)
rs_full_quiet = np.nanmean(rs_full_sm[(t_rsfull>t_quiet[0]) & (t_rsfull<t_quiet[1])], axis=0)
rs_full_unsym_act = np.nanmean(rs_full_unsym[(t_rsfull>t_act[0]) & (t_rsfull<t_act[1])], axis=0)
rs_full_unsym_quiet = np.nanmean(rs_full_unsym[(t_rsfull>t_quiet[0]) & (t_rsfull<t_quiet[1])], axis=0)

rs_mc_act = np.nanmean(rs_zfmc0_bin_sm[(t_rsfull>t_act[0]) & (t_rsfull<t_act[1])], axis=0)
rs_mc_quiet = np.nanmean(rs_zfmc0_bin_sm[(t_rsfull>t_quiet[0]) & (t_rsfull<t_quiet[1])], axis=0)

ax[0].plot(lat[lat_good], RS[2, lat_good], 'k-', lw=1.5, label=r'$Q^{\rm modes}$')
ax[0].plot(lat[lat_good], rs_full_act[lat_good], 'r-', lw=1.5, label=r'$Q^{\rm fluc}$')
ax[0].plot(lat[lat_good], rs_full_unsym_act[lat_good], 'r--', lw=1.2, alpha=0.7, label=r'$Q^{\rm fluc}$ (unsym.)')
ax[0].plot(lat[lat_good], rs_mc_act[lat_good], 'g-', lw=1.5, label=r'$Q^{\rm MC}$')
ax[0].set_xlabel('Latitude')
ax[0].set_title('(a) Active Sun ({:.1f}-{:.1f})'.format(*t_act), pad=20)

qs_idx = np.argmin(abs(t_cm[7] - t_rsfull))
ax[1].plot(lat[lat_good], RS[7, lat_good], 'k-', lw=1.5, label=r'$Q^{\rm modes}$')
ax[1].plot(lat[lat_good], rs_full_quiet[lat_good], 'r-', lw=1.5, label=r'$Q^{\rm fluc}$')
ax[1].plot(lat[lat_good], rs_full_unsym_quiet[lat_good], 'r--', lw=1.2, alpha=0.7, label=r'$Q^{\rm fluc}$ (unsym.)')
ax[1].plot(lat[lat_good], rs_mc_quiet[lat_good], 'g-', lw=1.5, label=r'$Q^{\rm MC}$')
ax[1].set_xlabel('Latitude')
ax[1].set_title('(b) Quiet Sun ({:.1f}-{:.1f})'.format(*t_quiet), pad=20)

ax[1].set_xlim(-90, 90)
ax[1].set_xticks(np.arange(-90,91,30))
ax[1].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
for a in ax:
    a.set_ylabel(r'$Q$ (m$^2$/s$^2$)')
    a.set_ylim(-70, 70)
    a.axhline(0, color='gray', linestyle='-', linewidth=0.8, zorder=-2)
    a.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    a.tick_params(which='major', length=7, width=1.2)
    a.tick_params(which='minor', length=4, width=0.9)

plt.tight_layout(rect=[0, 0.1, 1, 1])
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc='upper center', bbox_to_anchor=(0.5, 0.11),
           bbox_transform=fig.transFigure,
           frameon=False, ncol=4, fontsize=16)
plt.savefig(f'{FIG_DIR}/RS_latcuts.pdf', bbox_inches='tight')
plt.show()

# %% ## RS and dRS with time

fig, ax = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey='col')
ax = ax.ravel()

lat_foc = 72.5
lat_foc = np.argmin(abs(lat-lat_foc))
lat_idx = np.argmin(abs(lat[lat_foc]-latMesh))

rs_full_4yr, RS_full_grad_4yr, dom_var_4yr = [], [], []
rs_mc_4yr, rs_mc_grad_4yr = [], []
for j in range(len(t_cm)):
    rs_full_4yr.append(np.nanmean(rs_full_sm[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
    RS_full_grad_4yr.append(np.nanmean(RS_full_grad[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
    dom_var_4yr.append(np.nanmean(dom_var[(tmesh_years>t[j*dttt]) & (tmesh_years<t[j*dttt+DT]),lat_idx], axis=0))
    rs_mc_4yr.append(np.nanmean(rs_zfmc0_bin_sm[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
    rs_mc_grad_4yr.append(np.nanmean(rs_zfmc0_grad[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
rs_full_4yr = np.array(rs_full_4yr)
RS_full_grad_4yr = np.array(RS_full_grad_4yr)
dom_var_4yr = np.array(dom_var_4yr)
rs_mc_4yr = np.array(rs_mc_4yr)
rs_mc_grad_4yr = np.array(rs_mc_grad_4yr)

ax[0].plot(t_cm, RS[:,lat_foc], 'k.--', lw=1.5, ms=10, label=r'$Q^{\rm modes}$')
ax[0].plot(t_cm, rs_full_4yr, 'r.--', lw=1.5, ms=10, label=r'$Q^{\rm fluc}$')
ax[0].plot(t_cm, rs_mc_4yr, 'g.--', lw=1.5, ms=10, label=r'$Q^{\rm MC}$')
# ax[0].set_xlabel('Time (years)')
ax[0].set_ylabel(f'$\\lambda={lat[lat_foc]:.1f}\\degree$'+'\n'+r'$Q$ (m$^2$/s$^2$)')
# ax[0].set_title('(a) $\\lambda={:.1f}\\degree$'.format(lat[lat_foc]))
ax[0].text(0.1, 0.9, '(a)', transform=ax[0].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')

ax[1].plot(t_cm, 1e7 * RS_grad[:,lat_foc], 'k.-', lw=1.5, ms=10, label=r'$-\frac{1}{r\sin^2\!\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\!\theta\, Q^{\rm modes} \right]$')
ax[1].plot(t_cm, 1e7 * RS_full_grad_4yr, 'r.-', lw=1.5, ms=10, label=r'$-\frac{1}{r\sin^2\!\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\!\theta\, Q^{\rm fluc} \right]$')
ax[1].plot(t_cm, 1e7 * rs_mc_grad_4yr, 'g.-', lw=1.5, ms=10, label=r'$-\frac{1}{r\sin^2\!\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\!\theta\, Q^{\rm MC} \right]$')
ax[1].plot(t_cm, 1e7 * 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh[lat_idx]))*dom_var_4yr), 'b.-', lw=1.5, ms=10, label=r'$r\sin\theta\,\frac{\partial\Omega}{\partial t}$')
## r'$R_\odot\sin\theta\,\frac{\partial\Omega}{\partial t}$'


# ax[1].plot(t_cm, 1e7 * (rs_mc_grad_4yr + RS_full_grad_4yr), 'b--', lw=1.5, ms=10, label=r'Sum of all contributions')


ax[1].set_ylabel('Acceleration ($10^{-7}$ m/s$^2$)')
ax[1].text(0.1, 0.9, '(b)', transform=ax[1].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')

ax[1].set_xlim(t.min(), t.max())
ax[1].set_xticks(np.arange(2010, 2026, 5))
ax[1].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
for a in ax:
    a.axhline(0, color='gray', linestyle='-', linewidth=0.8)
    a.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))


lat_foc = 7.5
lat_foc = np.argmin(abs(lat-lat_foc))
lat_idx = np.argmin(abs(lat[lat_foc]-latMesh))

rs_full_4yr, RS_full_grad_4yr, dom_var_4yr, rs_mc_4yr, rs_mc_grad_4yr = [], [], [], [], []
for j in range(len(t_cm)):
    rs_full_4yr.append(np.nanmean(rs_full_sm[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
    RS_full_grad_4yr.append(np.nanmean(RS_full_grad[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
    dom_var_4yr.append(np.nanmean(dom_var[(tmesh_years>t[j*dttt]) & (tmesh_years<t[j*dttt+DT]),lat_idx], axis=0))
    rs_mc_4yr.append(np.nanmean(rs_zfmc0_bin_sm[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
    rs_mc_grad_4yr.append(np.nanmean(rs_zfmc0_grad[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT]),lat_foc], axis=0))
rs_full_4yr = np.array(rs_full_4yr)
RS_full_grad_4yr = np.array(RS_full_grad_4yr)
dom_var_4yr = np.array(dom_var_4yr)
rs_mc_4yr = np.array(rs_mc_4yr)
rs_mc_grad_4yr = np.array(rs_mc_grad_4yr)

ax[2].plot(t_cm, RS[:,lat_foc], 'k.--', lw=1.5, ms=10, label=r'$Q^{\rm modes}$')
ax[2].plot(t_cm, rs_full_4yr, 'r.--', lw=1.5, ms=10, label=r'$Q^{\rm fluc}$')
ax[2].plot(t_cm, rs_mc_4yr, 'g.--', lw=1.5, ms=10, label=r'$Q^{\rm MC}$')
ax[2].set_xlabel('Time (years)')
ax[2].set_ylabel(f'$\\lambda={lat[lat_foc]:.1f}\\degree$'+'\n'+r'$Q$ (m$^2$/s$^2$)')
# ax[2].set_title('(c) $\\lambda={:.1f}\\degree$'.format(lat[lat_foc]))
ax[2].text(0.1, 0.9, '(c)', transform=ax[2].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')

ax[3].plot(t_cm, 1e7 * RS_grad[:,lat_foc], 'k.-', lw=1.5, ms=10, label=r'$-\frac{1}{r\sin^2\!\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\!\theta\, Q^{\rm modes} \right]$')
ax[3].plot(t_cm, 1e7 * RS_full_grad_4yr, 'r.-', lw=1.5, ms=10, label=r'$-\frac{1}{r\sin^2\!\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\!\theta\, Q^{\rm fluc} \right]$')
ax[3].plot(t_cm, 1e7 * rs_mc_grad_4yr, 'g.-', lw=1.5, ms=10, label=r'$-\frac{1}{r\sin^2\!\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\!\theta\, Q^{\rm MC} \right]$')
ax[3].plot(t_cm, 1e7 * 1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh[lat_idx]))*dom_var_4yr), 'b.-', lw=1.5, ms=10, label=r'$R_\odot\sin\theta\,\frac{\partial\Omega}{\partial t}$')


# ax[3].plot(t_cm, 1e7 * (rs_mc_grad_4yr + RS_full_grad_4yr), 'b--', lw=1.5, ms=10, label=r'Sum of all contributions')


ax[3].set_xlabel('Time (years)')
ax[3].set_ylabel('Acceleration ($10^{-7}$ m/s$^2$)')
# ax[3].set_title('(d) Gradients at $\\lambda={:.1f}\\degree$'.format(lat[lat_foc]))
ax[3].text(0.1, 0.9, '(d)', transform=ax[3].transAxes, ha='center', va='bottom', fontsize=18, fontfamily='serif')

ax[3].set_xlim(t.min(), t.max())
ax[3].set_xticks(np.arange(2010, 2026, 5))
ax[3].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
for a in ax:
    a.axhline(0, color='gray', linestyle='-', linewidth=0.8)
    a.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    a.tick_params(which='major', length=7, width=1.2)
    a.tick_params(which='minor', length=4, width=0.9)

plt.tight_layout(rect=[0, 0.18, 1, 1])

handles_l, labels_l = ax[0].get_legend_handles_labels()
handles_r, labels_r = ax[1].get_legend_handles_labels()
fig.legend(handles_l, labels_l,
           loc='upper left', bbox_to_anchor=(0.03, 0.20),
           bbox_transform=fig.transFigure,
           frameon=False, ncol=2, fontsize=16)
fig.legend(handles_r, labels_r,
           loc='upper left', bbox_to_anchor=(0.38, 0.20),
           bbox_transform=fig.transFigure,
           frameon=False, ncol=2, fontsize=16)

plt.savefig(f'{FIG_DIR}/RS_timecuts.pdf', bbox_inches='tight')
plt.show()

# %% ## RS fluc and modes Erros before

cm_a, cm_q = 11, 6
t_act = [t[cm_a*dttt], t[cm_a*dttt+DT]]
t_quiet = [t[cm_q*dttt], t[cm_q*dttt+DT]]
# t_act = [2022, 2024]
# t_quiet = [2017, 2019]

RSS = rs_full_sm1

RSS_act1 = np.nanmean(RSS[(t_rsfull>t_act[0]) & (t_rsfull<t_act[1])], axis=0)
RSS_quiet1 = np.nanmean(RSS[(t_rsfull>t_quiet[0]) & (t_rsfull<t_quiet[1])], axis=0)

qsmA, erA = nansmooth_gaussian(RSS_act1, fwhm=np.sqrt(8*np.log(2))/2, return_sem=True, mode='constant', cval=0)
qsmQ, erQ = nansmooth_gaussian(RSS_quiet1, fwhm=np.sqrt(8*np.log(2))/2, return_sem=True, mode='constant', cval=0)

print(erA, erQ)

fig = plt.figure(figsize=(10, 9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])

ax00 = fig.add_subplot(gs[0, 0])
ax01 = fig.add_subplot(gs[0, 1], sharey=ax00)
ax10 = fig.add_subplot(gs[1, 0], sharex=ax00, sharey=ax00)
ax11 = fig.add_subplot(gs[1, 1], sharex=ax01, sharey=ax00)

cm_a, cm_q = 11, 6
t_act = [t[cm_a*dttt], t[cm_a*dttt+DT]]
t_quiet = [t[cm_q*dttt], t[cm_q*dttt+DT]]
# t_act = [2022, 2024]
# t_quiet = [2017, 2019]
# cm_a, cm_q = np.argmin(abs(t_cm-np.mean(t_act))), np.argmin(abs(t_cm-np.mean(t_quiet)))

ax = [ax00, ax01, ax10, ax11]
RSS = rs_full_sm      ### rs_full_unsym, rs_full_sm, rs_full_sm1

# rect_a = plt.Rectangle((t[cm_a*dttt], -90), t[cm_a*dttt+DT]-t[cm_a*dttt], 180, edgecolor='r', facecolor='none', alpha=1, linewidth=2)
# rect_q = plt.Rectangle((t[cm_q*dttt], -90), t[cm_q*dttt+DT]-t[cm_q*dttt], 180, edgecolor='b', facecolor='none', alpha=1, linewidth=2)

rect_a = plt.Rectangle((t_act[0], -88), t_act[1] - t_act[0], 176, edgecolor='r', facecolor='none', alpha=1, linewidth=2)
rect_q = plt.Rectangle((t_quiet[0], -88), t_quiet[1] - t_quiet[0], 176, edgecolor='b', facecolor='none', alpha=1, linewidth=2)

_vm = 65
mesh = ax[0].pcolormesh(t_rsfull, lat[lat_good], RSS[:,lat_good].T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
plt.colorbar(mesh, ax=ax[0], label=r'$Q^{\rm fluc}$ (m$^2$/s$^2$)')
ax[0].text(-0.2, 0.96, '(a)', transform=ax[0].transAxes, ha='left', va='top', fontsize=18, fontfamily='serif')
ax[0].set_ylabel('Latitude')
ax[0].add_patch(rect_a)
ax[0].add_patch(rect_q)


RSS_act = np.nanmean(RSS[(t_rsfull>t_act[0]) & (t_rsfull<t_act[1])], axis=0)
RSS_quiet = np.nanmean(RSS[(t_rsfull>t_quiet[0]) & (t_rsfull<t_quiet[1])], axis=0)
ax[1].plot(RSS_act[lat_good], lat[lat_good], 'r-', lw=1.5, label=f'${t_act[0]:.0f}-{t_act[1]%2000:.0f}$')
ax[1].plot(RSS_quiet[lat_good], lat[lat_good], 'b-', lw=1.5, label=f'${t_quiet[0]:.0f}-{t_quiet[1]%2000:.0f}$')
ax[1].text(-0.2, 0.96, '(b)', transform=ax[1].transAxes, ha='left', va='top', fontsize=18, fontfamily='serif')
ax[1].set_xlim(-90, 90)
ax[1].axhline(0, color='k', linestyle='-', linewidth=0.8)
ax[1].axvline(0, color='k', linestyle='-', linewidth=0.8)
ax[1].legend(loc='lower left', fontsize=13, framealpha=0, bbox_to_anchor=(0.02, 0.2), borderpad=0)
ax[1].set_ylabel('Latitude')


# mesh = ax[2].pcolormesh(t_cm, lat[lat_good], RS[:,lat_good].T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
nn_idx = np.argmin(np.abs(t_rsfull[:, None] - t_cm[None, :]), axis=1)
RS_nn = RS[nn_idx]
mesh = ax[2].pcolormesh(t_rsfull, lat[lat_good], RS_nn[:,lat_good].T, cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
plt.colorbar(mesh, ax=ax[2], label=r'$Q^{\rm modes}$ (m$^2$/s$^2$)')
ax[2].text(-0.2, 0.96, '(c)', transform=ax[2].transAxes, ha='left', va='top', fontsize=18, fontfamily='serif')
ax[2].set_xlabel('Time (years)')
ax[2].set_ylabel('Latitude')
ax[2].annotate('', xy=((t[cm_a*dttt]+t[cm_a*dttt+DT])/2, 80), xytext=((t[cm_a*dttt]+t[cm_a*dttt+DT])/2, 88), arrowprops=dict(color='r', headwidth=10, headlength=10), fontsize=14, color='r')
ax[2].annotate('', xy=((t[cm_q*dttt]+t[cm_q*dttt+DT])/2, 80), xytext=((t[cm_q*dttt]+t[cm_q*dttt+DT])/2, 88), arrowprops=dict(color='b', headwidth=10, headlength=10), fontsize=14, color='b')


ax[3].plot(RS[cm_a,lat_good], lat[lat_good], 'r-', lw=1.5, label=f'${t[cm_a*dttt]:.0f}-{t[cm_a*dttt+DT]%2000:.0f}$')
ax[3].plot(RS[cm_q,lat_good], lat[lat_good], 'b-', lw=1.5, label=f'${t[cm_q*dttt]:.0f}-{t[cm_q*dttt+DT]%2000:.0f}$')
ax[3].text(-0.2, 0.96, '(d)', transform=ax[3].transAxes, ha='left', va='top', fontsize=18, fontfamily='serif')
ax[3].set_xlabel('$Q$ (m$^2$/s$^2$)')
ax[3].axhline(0, color='k', linestyle='-', linewidth=0.8)
ax[3].axvline(0, color='k', linestyle='-', linewidth=0.8)
ax[3].legend(loc='lower right', fontsize=13, framealpha=0, borderpad=0)
ax[3].set_ylabel('Latitude')
ax[3].set_xticks([-80, -40, 0, 40, 80])

ax[-1].set_yticks(np.arange(-90, 91, 30))
ax[-1].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))

for a in ax:
    a.set_ylim(-90, 90)
    a.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    a.tick_params(which='major', length=7, width=1)
    a.tick_params(which='minor', length=4, width=0.8)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig(f'{FIG_DIR}/fig9.pdf', bbox_inches='tight')

print('Qmodes act, quiet:', np.nanmax(RS[cm_a]), np.nanmax(RS[cm_q]))
print('Qtot act, quiet:', np.nanmax(RSS_act), np.nanmax(RSS_quiet))

# %% ## dRS/dt and latitudinal gradient of RS

fig = plt.figure(figsize=(9, 9))
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])

ax00 = fig.add_subplot(gs[0, 0])
ax01 = fig.add_subplot(gs[0, 1])
ax10 = fig.add_subplot(gs[1, 0], sharex=ax00, sharey=ax00)
ax11 = fig.add_subplot(gs[1, 1], sharex=ax01, sharey=ax01)

ax = [ax00, ax01, ax10, ax11]
rs_tot_mz = 1e7*(RS_full_unsym_grad + rs_zfmc0_grad)
# _vmder =

im = ax[0].pcolormesh(tmesh_years, latMesh,
    1e7*1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*dom_var).T,
    cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
ax[0].text(-0.2, 0.96, '(a)', transform=ax[0].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=ax[0], label=r'$r\sin\theta\;\frac{\partial \Omega}{\partial t}$ ($10^{-7}$ m/s$^2$)')
# ax[0].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

im = ax[2].pcolormesh(t_rsfull, lat, rs_tot_mz.T,
    cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
ax[2].text(-0.2, 0.96, '(c)', transform=ax[2].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=ax[2], label=r'$- \frac{1}{r\sin^2\theta} \frac{\partial}{\partial\theta} \left[ \sin^2\theta (Q^{\rm fluc} + Q^{\rm mean}) \right]$ ($10^{-7}$ m/s$^2$)')
# ax[2].contour(year, latdeg, bfly.T, levels=levels, colors='k', linewidths=0.6, alpha=0.8)

ax[2].set_xlim(t.min(), t.max())
ax[2].set_yticks(np.arange(-90, 91, 30))
ax[2].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[2].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

colors = ['k', 'k', 'g', 'g'][::-1]

lat_60 = [50, 70]
lat_15 = [5, 25]
rect_a = plt.Rectangle((t.min(), lat_60[0]), t.max()-t.min(), lat_60[1]-lat_60[0], edgecolor=colors[0], facecolor='none', alpha=1, linewidth=2)
ax[0].add_patch(rect_a)
rect_b = plt.Rectangle((t.min(), lat_15[0]), t.max()-t.min(), lat_15[1]-lat_15[0], edgecolor=colors[1], facecolor='none', alpha=1, linewidth=2)
ax[0].add_patch(rect_b)
rect_c = plt.Rectangle((t.min(), lat_60[0]), t.max()-t.min(), lat_60[1]-lat_60[0], edgecolor=colors[2], facecolor='none', alpha=1, linewidth=2)
ax[2].add_patch(rect_c)
rect_d = plt.Rectangle((t.min(), lat_15[0]), t.max()-t.min(), lat_15[1]-lat_15[0], edgecolor=colors[3], facecolor='none', alpha=1, linewidth=2)
ax[2].add_patch(rect_d)


ax[1].plot(tmesh_years, 1e7*1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*dom_var)[:, (latMesh>=lat_60[0]) & (latMesh<=lat_60[1])].mean(axis=1), color=colors[0], lw=1.5, ms=10, label=r'$\lambda={:.0f}\degree$-$\lambda={:.0f}\degree$'.format(*lat_60))
ax[1].plot(t_rsfull, rs_tot_mz[:, (lat>=lat_60[0]) & (lat<=lat_60[1])].mean(axis=1), color=colors[2], lw=1.5, ms=10)
ax[1].text(0.02, 0.08, f'(b) ${lat_60[0]}\\degree\\leq \\lambda\\leq {lat_60[1]}\\degree$', transform=ax[1].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')


ax[3].plot(tmesh_years, 1e7*1e-9*(2*np.pi*Rsun*r[r_idx]*np.cos(np.deg2rad(latMesh))*dom_var)[:, (latMesh>=lat_15[0]) & (latMesh<=lat_15[1])].mean(axis=1), color=colors[1], lw=1.5, ms=10, label=r'$\lambda={:.0f}\degree$-$\lambda={:.0f}\degree$'.format(*lat_15))
ax[3].plot(t_rsfull, rs_tot_mz[:, (lat>=lat_15[0]) & (lat<=lat_15[1])].mean(axis=1), color=colors[3], lw=1.5, ms=10)
ax[3].text(0.02, 0.96, f'(d) ${lat_15[0]}\\degree\\leq \\lambda\\leq {lat_15[1]}\\degree$', transform=ax[3].transAxes, ha='left', va='top', fontsize=14, fontweight='bold')

ax[1].set_xlim(t.min(), t.max())
ax[2].set_xlabel('Time (years)')
ax[3].set_xlabel('Time (years)')

plt.tight_layout()

plt.savefig(f'{FIG_DIR}/dMZ_dRSALL.pdf', bbox_inches='tight')
# %% qtot- qmodes

plt.plot(lat[lat_good], RSS_act[lat_good]-RS[cm_a,lat_good], label='Active')
plt.plot(lat[lat_good], RSS_quiet[lat_good]-RS[cm_q,lat_good], label='Quiet')
plt.legend()
plt.xlabel('Latitude')
plt.ylabel(r'$Q^{\rm fluc} - Q^{\rm modes}$ (m$^2$/s$^2$)')
# plt.title('Difference between total and modes contributions to $Q_{\\theta\\phi}$')
plt.axhline(0, color='k', linestyle='-', linewidth=0.8)
plt.axvline(0, color='k', linestyle='-', linewidth=0.8)
plt.xlim(-90, 90)
plt.ylim(-65, 65)
plt.grid()
# %% Thesis discussion QMZ

_vvm = 50
im = plt.pcolormesh(t_rsfull, lat, rs_zfmc0_bin_sm.T,
    cmap=cmap_custom, shading='auto', rasterized=True, vmin=-_vvm, vmax=_vvm)
ax = plt.gca()
plt.colorbar(im, ax=ax, label=r'$Q^{\rm mean}$ (m$^2$/s$^2$)')
plt.xlabel('Time (years)')
plt.ylabel('Latitude')

ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel0))

plt.savefig(f'{FIG_DIR}/Q_MZ.pdf', bbox_inches='tight')

# %%

fig, ax = plt.subplots(1, 1, figsize=(5,4), sharex=True, sharey='col')

lat_band = (67.5, 77.5)
lat_foc = (lat >= lat_band[0]) & (lat <= lat_band[1])

rs_full_4yr = []
for j in range(len(t_cm)):
    rs_full_4yr.append(np.nanmean(rs_full_sm[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT])][:,lat_foc]))

ax.plot(t_cm, np.nanmean(RS[:,lat_foc], axis=1), 'r.--', lw=1.5, ms=10, label=r'$Q^{\rm modes}$')
ax.plot(t_cm, rs_full_4yr, 'k.--', lw=1.5, ms=10, label=r'$Q^{\rm fluc}$')
ax.set_ylabel(f'${lat_band[0]}\\degree\\leq\\lambda\\leq{lat_band[1]}\\degree$'+'\n'+r'$Q$ (m$^2$/s$^2$)')

ax.axhline(0, color='gray', linestyle='-', linewidth=0.8)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax.tick_params(which='major', length=7, width=1.2)
ax.tick_params(which='minor', length=4, width=0.9)
ax.set_xticks(np.arange(2010, 2026, 5))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
plt.legend()

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig10.pdf', bbox_inches='tight')
plt.show()
# %%
