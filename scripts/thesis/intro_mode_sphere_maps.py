# %%

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from inertial_mode.config import EF_DIR, FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import calculate_vort_and_div_shtns

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

ffiles = [f'{EF_DIR}/k_{f}.npz' for f in [1, 13]]

projs = [
    ccrs.Orthographic(central_longitude=180, central_latitude=60),
    ccrs.Orthographic(central_longitude=180, central_latitude=0),
]

# %%

_vm_arr  = [2.5, 3]
_scale   = [1e-7, 1e-8]
lmax     = 30
upsample = 4   # interpolation factor
lat_stream = [[45, 90], [-30, 30]]

fig = plt.figure(figsize=(5, 10))
gs = gridspec.GridSpec(2, 2, width_ratios=[1, 0.05], figure=fig, wspace=0.08, hspace=0.1)
ax   = [fig.add_subplot(gs[0, 0], projection=projs[0]),
        fig.add_subplot(gs[1, 0], projection=projs[1])]
caxs = [fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 1])]

for i in range(2):
    f = ffiles[i]
    data = np.load(f)
    crit_lat = data['crit_lat_surf']
    lat = data['lat']
    lat_val = abs(lat)<=85.
    lon = data['lon']
    filtr = data['filtr']
    colat_rad = np.deg2rad(90 - lat)
    p = data['pfit']
    freq = data['freq']
    freq_fit = data['freq_fit']
    A, B, gamma, nu0 = data['A'], data['B'], data['gamma'], data['nu0']
    do_fit = data['do_fit']
    freq_filt = data['freq_filt']
    m = data['m']
    lat_val = abs(lat) <= 85
    modetype = data['modetype']
    sym_p, sym_t = data['sym_p'], data['sym_t']
    y_1d = data['y_1d']

    up_sm2d = data['up_sm2d']
    ut_sm2d = data['ut_sm2d']
    vort = calculate_vort_and_div_shtns(up_sm2d[None], ut_sm2d[None], 90.-lat, lon, lmax, lmax)[0][0]

    # interpolate vorticity to finer grid for smooth background
    lat_g = lat[lat_val]
    # sort lat ascending (required by RegularGridInterpolator)
    sort_idx = np.argsort(lat_g)
    lat_g = lat_g[sort_idx]
    vort_g = vort[-1, lat_val][sort_idx]
    # wrap longitude: append one extra column so interpolation covers 0→360 with no seam
    dlon = lon[1] - lon[0]
    lon_ext  = np.append(lon, lon[-1] + dlon)
    # scale to O(1) first: the cubic spline solver has an absolute tolerance and returns 0 for |zeta| ~ 1e-8
    vort_ext = np.hstack([vort_g, vort_g[:, :1]]) / _scale[i]
    lat_fine = np.linspace(lat_g.min(), lat_g.max(), len(lat_g) * upsample)
    lon_fine = np.linspace(lon_ext.min(), lon_ext.max(), len(lon_ext) * upsample)
    lon_fine_2d, lat_fine_2d = np.meshgrid(lon_fine, lat_fine)
    interp = RegularGridInterpolator((lat_g, lon_ext), vort_ext,
                                     method='cubic', bounds_error=False, fill_value=np.nan)
    vort_fine = interp((lat_fine_2d, lon_fine_2d))

    im = ax[i].pcolormesh(lon_fine, lat_fine, vort_fine, transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
    # if i==0:
    lat_streamplot = (lat<=lat_stream[i][1]) & (lat>=lat_stream[i][0])
    speed = np.sqrt(up_sm2d[-1,lat_streamplot]**2 + ut_sm2d[-1,lat_streamplot]**2)
    lw = 2.5 * speed / np.nanmax(speed)
    ax[i].streamplot(lon, lat[lat_streamplot], up_sm2d[-1,lat_streamplot], -ut_sm2d[-1,lat_streamplot], transform=ccrs.PlateCarree(), density=1.1, color='k', linewidth=lw, zorder=2, arrowstyle='->', arrowsize=1.2)


    gl = ax[i].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    exp = int(np.log10(_scale[i]))
    fig.colorbar(im, cax=caxs[i], label=rf'$\zeta_r$ [$10^{{{exp}}}$ s$^{{-1}}$]')

    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])
    ax[i].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())

    ax[i].text(-0.08, 0.5, f'$m={m}$ {modetype}\n$\\nu={np.round(nu0,1)}$ nHz', transform=ax[i].transAxes, ha='right', va='center', fontsize=14, rotation=90)

    div = calculate_vort_and_div_shtns(up_sm2d[None], ut_sm2d[None], 90.-lat, lon, lmax, lmax)[1][0]
    dh = np.nanmax(div[-1, abs(lat)<=75.])
    vorth = np.nanmax(vort[-1, abs(lat)<=75.])
    vr = -dh * 1.5e8 # m/s
    print(f'vr = {vr:.2f} m/s for m={m}, {modetype}, nu={nu0:.1f} nHz')
    print(f'ratio = {dh/vorth:.3f} for m={m}, {modetype}, nu={nu0:.1f} nHz')
    dl = np.nanmax(div[-1, abs(lat)<=40.])
    vortl = np.nanmax(vort[-1, abs(lat)<=40.])
    print(f'ratio = {dl/vortl:.3f} for m={m}, {modetype}, nu={nu0:.1f} nHz')

plt.savefig(f'{FIG_DIR}/ef_intro.pdf', bbox_inches='tight')
plt.show()

# %%

fig = plt.figure(figsize=(6, 4))
ax = fig.add_subplot(111, projection=projs[1])

gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.5,color='k',linestyle='-')
gl.xlocator = plt.MultipleLocator(5)
gl.ylocator = plt.MultipleLocator(5)

# %%
