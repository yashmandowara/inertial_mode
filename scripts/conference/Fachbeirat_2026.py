# %% #### Packages
import glob, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from inertial_mode.config import EF_DIR, EXT_DATA_FOLDER, FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import expand_grid_all_lats, read_flowmaps
from inertial_mode.plotting_helpers import (gaussian_filter_nan,
                                            math_ticklabel0,
                                            mathdegree_ticklabel)
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
import pandas as pd

plt.rcParams['font.size'] = 14
# plt.rcParams['font.family'] = 'serif'
# plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%    #### Read files

f_ss = pd.read_csv(f'{EXT_DATA_FOLDER}/SN_m_tot_V2.0.csv', delimiter=';', header=None)
t_ss = np.asarray(f_ss[2])
n_ss = np.asarray(f_ss[3])

ffiles = glob.glob(f'{EF_DIR}/k*.npz')
ffiles = sorted(ffiles, key=os.path.getmtime)
# ffiles = ffiles[-5:] + ffiles[:-5] ##temporary fix to move last 5 files to top
print(ffiles[0], '\n', np.load(ffiles[0]).files)

RS = []
_cl_arr = []
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = data['m']
    rs = data['rs']
    RS.append(rs)
    modetype = data['modetype']
    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    crit_lat = data['crit_lat_surf']
    _cl_arr.append(crit_lat)

# %%    #### All RS together side-by-side

RS=np.asarray(RS)

_cl_arr_plot = np.asarray(_cl_arr).copy()
# Define the colors at various points
cmap_colors = [
    (0, "#2222ffe4"),  # blue
    (0.41, "#00ff00"),  # green
    (0.5, '#ffffff'),  # white
    (0.59, "#ffff00"),  # yellow
    (1, "#fe2f2fde")  # red
]

# Create the custom colormap
cmap = LinearSegmentedColormap.from_list('custom_cmap', cmap_colors)
# cmap='bwr'

RS_vis = RS.copy()
RS_vis[np.abs(RS_vis) < 1e-6] = np.nan
_vm = np.floor(np.nanmax(RS_vis))+1

RS_vis[1], RS_vis[2] = RS_vis[2], RS_vis[1].copy()
_cl_arr_plot[1], _cl_arr_plot[2] = _cl_arr_plot[2], _cl_arr_plot[1].copy()

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 5.5), constrained_layout=True)
mesh = ax.pcolormesh(np.arange(len(RS))+1, lat[lat_val], np.asarray(RS_vis[:,lat_val]).T, cmap=cmap, rasterized=True, norm=SymLogNorm(linthresh=0.5, linscale=1, vmin=-_vm, vmax=_vm, base=10))
ax.plot(np.arange(len(RS))+1, _cl_arr_plot, color='magenta', linestyle='--', linewidth=1, label='Critical layer')
ax.plot(np.arange(len(RS))+1, -_cl_arr_plot, color='magenta', linestyle='--', linewidth=1)
ax.axvline(5.5, color='k', linestyle='-', linewidth=1, alpha=0.7)
ax.axvline(8.5, color='k', linestyle='--', linewidth=1, alpha=0.7)


ax.set_yticks(np.arange(-90, 91, 30))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax.set_ylabel('Latitude')
ax.set_xlabel('Azimuthal Order, $m$', labelpad=25)
ax.legend(fontsize=10)

ax.set_ylim(-90, 90)
ax.set_xlim(0.5, 16.5)
ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())
ax.set_xticks(np.arange(1, 17))
ax.set_xticklabels([1,2]+[None]*3+[3,4,5]+[None]*8)
ax_top.set_xticks(np.arange(1, 17))
ax_top.set_xticklabels([None]*2+[1,2,3]+[None]*3+[6,7,8,9,10,11,12,13])

ax.tick_params(axis='x', which='minor', bottom=False, top=False)
ax_top.tick_params(axis='x', which='minor', bottom=False, top=False)

# --- Bottom group annotations ---
# y < 0 is below the bottom axis (needs clip_on=False)
ax.text(1.5,  -0.12, 'HL$+$', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=12, clip_on=False)
ax.text(7.5,  -0.12, 'ER$+$', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=12, clip_on=False)

# --- Top group annotations ---
# y > 1 is above the top axis
ax_top.text(4.0,  1.12, 'HL$-$', transform=ax_top.get_xaxis_transform(), ha='center', va='bottom', fontsize=12, clip_on=False)
ax_top.text(12.5, 1.12, 'ER$+$', transform=ax_top.get_xaxis_transform(), ha='center', va='bottom', fontsize=12, clip_on=False)


cb = fig.colorbar(mesh, ax=ax, label='$Q$ [m$^2$s$^{-2}$]', orientation='horizontal', location='top')
cb_ticks = [-_vm, -1,  0,  1,  _vm]
cb.locator = mticker.FixedLocator(cb_ticks)
cb.update_ticks()
cb.set_ticklabels([str(tick) for tick in cb_ticks])
cb.ax.xaxis.set_major_locator(mticker.FixedLocator(cb_ticks))
cb.ax.xaxis.set_minor_locator(mticker.NullLocator())
cb.ax.xaxis.set_major_formatter(mticker.FixedFormatter([f'$-{_vm}$', '$-1$', '$0$', '$1$', f'${_vm}$']))

cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${int(x)}$'))

plt.savefig(f'{FIG_DIR}/FB2026_RSAT.png', bbox_inches='tight', dpi=300)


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




# %% ## RS fluc and modes Erros before

lat_good = abs(lat)<=80.
RSS = rs_full_sm1



# Colorbar gets its own column so both panels share the same width
fig = plt.figure(figsize=(4,7))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.025], height_ratios=[0.35, 1, 1], wspace=0.08)
ax_ss = fig.add_subplot(gs[0, 0])
ax00 = fig.add_subplot(gs[1, 0], sharex=ax_ss)
ax10 = fig.add_subplot(gs[2, 0], sharex=ax_ss)
cax = fig.add_subplot(gs[1, 1])
ax = [ax00, ax10]

ss_mask = (t_ss >= t[0]) & (t_ss <= t[-1])
ax_ss.plot(t_ss[ss_mask], n_ss[ss_mask], 'k-', lw=1)
ax_ss.set_ylabel('SSN')
ax_ss.set_ylim(bottom=0)
ax_ss.tick_params(labelbottom=False)

RSS = rs_full_sm      ### rs_full_unsym, rs_full_sm, rs_full_sm1

rectt = plt.Rectangle((t[0], 67.5), t[-1]-t[0], 10, edgecolor='k', facecolor='none', alpha=1, linewidth=1.3)

_vm = 65
mesh = ax[0].pcolormesh(t_rsfull, lat[lat_good], RSS[:,lat_good].T, cmap=cmap, shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
plt.colorbar(mesh, cax=cax, label=r'$Q^{\rm fluc}$ (m$^2$/s$^2$)')
ax[0].set_ylabel('Latitude')
ax[0].add_patch(rectt)
ax[0].set_yticks(np.arange(-90, 91, 30))
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[0].set_ylim(-90, 90)
ax[0].tick_params(labelbottom=False)




lat_band = (67.5, 77.5)
lat_foc = (lat >= lat_band[0]) & (lat <= lat_band[1])

rs_full_4yr = []
for j in range(len(t_cm)):
    rs_full_4yr.append(np.nanmean(rs_full_sm[(t_rsfull>t[j*dttt]) & (t_rsfull<t[j*dttt+DT])][:,lat_foc]))

ax[1].plot(t_cm, np.nanmean(RS[:,lat_foc], axis=1), 'r.--', lw=1.5, ms=10, label=r'$Q^{\rm modes}$')
ax[1].plot(t_cm, rs_full_4yr, 'k.--', lw=1.5, ms=10, label=r'$Q^{\rm fluc}$')
ax[1].set_ylabel(f'${lat_band[0]}\\degree\\leq\\lambda\\leq{lat_band[1]}\\degree$'+'\n'+r'$Q$ (m$^2$/s$^2$)')

ax[1].axhline(0, color='gray', linestyle='-', linewidth=0.8)
ax[1].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[1].tick_params(which='major', length=7, width=1.2)
ax[1].tick_params(which='minor', length=4, width=0.9)
ax[1].set_xticks(np.arange(2010, 2026, 5))
ax[1].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[1].legend(loc='upper left', bbox_to_anchor=(0.03, 1.05), ncol=1, frameon=False)

for a in [ax_ss] + ax:
    a.set_xlim(t[0], t[-1])
    a.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    a.tick_params(which='major', length=7, width=1)
    a.tick_params(which='minor', length=4, width=0.8)

# plt.tight_layout(rect=[0, 0.03, 1, 1])

plt.savefig(f'{FIG_DIR}/FB2026_unfiltRS.png', bbox_inches='tight')

# %%
