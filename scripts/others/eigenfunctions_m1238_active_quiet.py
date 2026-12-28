# %%

import numpy as np
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from inertial_mode.config import EF_DIR, FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import (calculate_vort_and_div_shtns,
                                       get_eigenfunction_2d)

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

ffiles = [f'{EF_DIR}/k_{f}.npz' for f in [1, 4, 6, 11]]

# %%

_vm_arr = [2.5, 1, 4, 3]
_scale = [1e-7, 1e-7, 1e-8, 1e-8]
lmax = 30
#### mode k 1-4 figure:{f:ef1-4}
fig = plt.figure(figsize=(8, 10))
gs = gridspec.GridSpec(4, 4, width_ratios=[1, 1, 1, 0.05], figure=fig, wspace=0.05, hspace=0.1)

clat = np.asarray([[60]*3, [60]*3, [60]*3, [30]*3])
clon = np.asarray([[0]*4, [0]*4, [0]*4]).T
axs = []
for i in np.arange(4):
    for j in np.arange(3):
        ax = fig.add_subplot(gs[i, j], projection=ccrs.Orthographic(central_longitude=clon[i, j], central_latitude=clat[i, j]))
        axs.append(ax)
axs = np.array(axs).reshape(4, 3)

rot_a = np.deg2rad(95+22)
rot_q = np.deg2rad(-40)

caxs = [fig.add_subplot(gs[i, 3]) for i in range(4)]
for i in np.arange(4):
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
    upa_sm = data['upa_sm']
    uta_sm = data['uta_sm']
    upq_sm = data['upq_sm']
    utq_sm = data['utq_sm']

    upa_sm2d = get_eigenfunction_2d(np.exp(1j*rot_a)* upa_sm, m, lon)
    uta_sm2d = get_eigenfunction_2d(np.exp(1j*rot_a)* uta_sm, m, lon)
    upq_sm2d = get_eigenfunction_2d(np.exp(1j*rot_q)* upq_sm, m, lon)
    utq_sm2d = get_eigenfunction_2d(np.exp(1j*rot_q)* utq_sm, m, lon)

    ## black fillings for no data
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])

    vort = calculate_vort_and_div_shtns(up_sm2d[None], ut_sm2d[None], 90.-lat, lon, lmax, lmax)[0][0]
    im = axs[i, 0].pcolormesh(lon, lat[lat_val], vort[-1,lat_val]/_scale[i], transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
    axs[i, 0].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    axs[i, 0].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    axs[i, 0].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = axs[i, 0].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    vorta = calculate_vort_and_div_shtns(upa_sm2d[None], uta_sm2d[None], 90.-lat, lon, lmax, lmax)[0][0]
    axs[i, 1].pcolormesh(lon, lat[lat_val], vorta[-1,lat_val]/_scale[i], transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
    axs[i, 1].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    axs[i, 1].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    axs[i, 1].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = axs[i, 1].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    vortq = calculate_vort_and_div_shtns(upq_sm2d[None], utq_sm2d[None], 90.-lat, lon, lmax, lmax)[0][0]
    axs[i, 2].pcolormesh(lon, lat[lat_val], vortq[-1,lat_val]/_scale[i], transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
    axs[i, 2].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    axs[i, 2].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    axs[i, 2].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = axs[i, 2].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    axs[i, 0].text(-0.08, 0.5, f'$m={m}$ {modetype}\n$\\nu={np.round(nu0,1)}$ nHz', transform=axs[i, 0].transAxes, ha='right', va='center', fontsize=14, rotation=90)

    if _scale[i] == 1e-7:
        fig.colorbar(im, cax=caxs[i], label=r'$\zeta_r$ [$10^{-7}$ s$^{-1}$]', shrink=0.9)
    elif _scale[i] == 1e-8:
        fig.colorbar(im, cax=caxs[i], label=r'$\zeta_r$ [$10^{-8}$ s$^{-1}$]', shrink=0.9)

axs[0, 0].set_title(r'$2010-25$', pad=10, fontsize=14)
axs[0, 1].set_title(r'$2012-14$', pad=10, fontsize=14)
axs[0, 2].set_title(r'$2018-20$', pad=10, fontsize=14)

plt.savefig(f'{FIG_DIR}/ef_m1238.pdf', bbox_inches='tight')

# %%

# _vm_arr = [3, 3, 3, 3]
# _scale = [1e-8, 1e-8, 1e-8, 1e-8]
# lmax = 30
# #### mode k 1-4 figure:{f:ef1-4}
# fig = plt.figure(figsize=(8, 10))
# gs = gridspec.GridSpec(4, 4, width_ratios=[1, 1, 1, 0.05], figure=fig, wspace=0.05, hspace=0.1)

# clat = np.asarray([[60]*3, [60]*3, [60]*3, [30]*3])
# clon = np.asarray([[0]*4, [0]*4, [0]*4]).T
# axs = []
# for i in np.arange(4):
#     for j in np.arange(3):
#         ax = fig.add_subplot(gs[i, j], projection=ccrs.Orthographic(central_longitude=clon[i, j], central_latitude=clat[i, j]))
#         axs.append(ax)
# axs = np.array(axs).reshape(4, 3)

# rot_a = np.deg2rad(95+22)
# rot_q = np.deg2rad(-40)

# caxs = [fig.add_subplot(gs[i, 3]) for i in range(4)]
# for i in np.arange(4):
#     f = ffiles[i]
#     data = np.load(f)
#     crit_lat = data['crit_lat_surf']
#     lat = data['lat']
#     lat_val = abs(lat)<=85.
#     lon = data['lon']
#     filtr = data['filtr']
#     colat_rad = np.deg2rad(90 - lat)
#     p = data['pfit']
#     freq = data['freq']
#     freq_fit = data['freq_fit']
#     A, B, gamma, nu0 = data['A'], data['B'], data['gamma'], data['nu0']
#     do_fit = data['do_fit']
#     freq_filt = data['freq_filt']
#     m = data['m']
#     lat_val = abs(lat) <= 85
#     modetype = data['modetype']
#     sym_p, sym_t = data['sym_p'], data['sym_t']
#     y_1d = data['y_1d']

#     up_sm2d = data['up_sm2d']
#     ut_sm2d = data['ut_sm2d']
#     upa_sm = data['upa_sm']
#     uta_sm = data['uta_sm']
#     upq_sm = data['upq_sm']
#     utq_sm = data['utq_sm']

#     upa_sm2d = get_eigenfunction_2d(np.exp(1j*rot_a)* upa_sm, m, lon)
#     uta_sm2d = get_eigenfunction_2d(np.exp(1j*rot_a)* uta_sm, m, lon)
#     upq_sm2d = get_eigenfunction_2d(np.exp(1j*rot_q)* upq_sm, m, lon)
#     utq_sm2d = get_eigenfunction_2d(np.exp(1j*rot_q)* utq_sm, m, lon)

#     ## black fillings for no data
#     lat1 = 90 * np.ones_like(lon)
#     lat2 = 86.25 * np.ones_like(lon)
#     polygon_lons = np.concatenate([lon, lon[::-1]])
#     polygon_lats = np.concatenate([lat1, lat2[::-1]])

#     div = calculate_vort_and_div_shtns(up_sm2d[None], ut_sm2d[None], 90.-lat, lon, lmax, lmax)[1][0]
#     im = axs[i, 0].pcolormesh(lon, lat[lat_val], div[-1,lat_val]/_scale[i], transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
#     axs[i, 0].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
#     axs[i, 0].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
#     axs[i, 0].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
#     gl = axs[i, 0].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
#     gl.xlocator = plt.MultipleLocator(60)
#     gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

#     diva = calculate_vort_and_div_shtns(upa_sm2d[None], uta_sm2d[None], 90.-lat, lon, lmax, lmax)[1][0]
#     axs[i, 1].pcolormesh(lon, lat[lat_val], diva[-1,lat_val]/_scale[i], transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
#     axs[i, 1].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
#     axs[i, 1].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
#     axs[i, 1].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
#     gl = axs[i, 1].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
#     gl.xlocator = plt.MultipleLocator(60)
#     gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

#     divq = calculate_vort_and_div_shtns(upq_sm2d[None], utq_sm2d[None], 90.-lat, lon, lmax, lmax)[1][0]
#     axs[i, 2].pcolormesh(lon, lat[lat_val], divq[-1,lat_val]/_scale[i], transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm_arr[i], vmax=_vm_arr[i])
#     axs[i, 2].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
#     axs[i, 2].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
#     axs[i, 2].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
#     gl = axs[i, 2].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
#     gl.xlocator = plt.MultipleLocator(60)
#     gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

#     axs[i, 0].text(-0.08, 0.5, f'$m={m}$ {modetype}\n$\\nu={np.round(nu0,1)}$ nHz', transform=axs[i, 0].transAxes, ha='right', va='center', fontsize=14, rotation=90)

#     if _scale[i] == 1e-7:
#         fig.colorbar(im, cax=caxs[i], label=r'$\delta_h$ [$10^{-7}$ s$^{-1}$]', shrink=0.9)
#     elif _scale[i] == 1e-8:
#         fig.colorbar(im, cax=caxs[i], label=r'$\delta_h$ [$10^{-8}$ s$^{-1}$]', shrink=0.9)

# axs[0, 0].set_title(r'$2010-25$', pad=10, fontsize=14)
# axs[0, 1].set_title(r'$2012-14$', pad=10, fontsize=14)
# axs[0, 2].set_title(r'$2018-20$', pad=10, fontsize=14)

# plt.savefig(f'{FIG_DIR}/efdiv_m1238.pdf', bbox_inches='tight')
# %%


ffiles6 = [f'{EF_DIR}/k_{f}.npz' for f in [1, 4, 6, 2, 3, 5]]

lmax = 30
fig, ax = plt.subplots(2, 3, figsize=(8, 8), subplot_kw={'projection': ccrs.Orthographic(central_longitude=0, central_latitude=60)}, constrained_layout=True)
plt.subplots_adjust(hspace=0.22)
ax = ax.flatten()

for i in np.arange(len(ax)):
    f = ffiles6[i]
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

    ## black fillings for no data
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])

    vort = calculate_vort_and_div_shtns(up_sm2d[None], ut_sm2d[None], 90.-lat, lon, lmax, lmax)[0][0]
    _scale = np.floor(np.log10(np.max(np.abs(vort[-1,lat_val]))))
    _vm = np.max(np.abs(vort[-1,lat_val])) / 10**_scale
    im = ax[i].pcolormesh(lon, lat[lat_val], vort[-1,lat_val]/10**_scale, transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm, vmax=_vm)
    ax[i].fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax[i].plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax[i].plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax[i].gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])

    ucmax = np.nanmax(np.abs(vort[-1,(abs(lat)>=60) & (abs(lat)<=80)]))  # max |zeta| at 60-80 deg
    lcmax = np.nanmax(np.abs(vort[-1,(abs(lat)<15)]))  # max |zeta| below 15 deg
    print(f"m={m}, nu0={nu0:.2f} nHz, umax={ucmax:.2e}, lmax={lcmax:.2e}, ratio={ucmax/lcmax:.2f}")

    cb = plt.colorbar(im, ax=ax[i], shrink=0.9, orientation='horizontal', location='top')
    cb.set_label(f'$m={m}$ {modetype}\n$\\nu={np.round(nu0,1)}$ nHz'+'\n'+f"$\\zeta'$ [$10^{{{int(_scale)}}}$ s$^{{-1}}$]", labelpad=5, fontsize=17)

plt.savefig(f'{FIG_DIR}/ef_m123x2.pdf', bbox_inches='tight')

# %%

lmax = 30
fig, ax = plt.subplots(1, 1, figsize=(6, 8), subplot_kw={'projection': ccrs.Orthographic(central_longitude=0, central_latitude=60)}, constrained_layout=True)
plt.subplots_adjust(hspace=0.22)



f = ffiles[2]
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

## black fillings for no data
lat1 = 90 * np.ones_like(lon)
lat2 = 86.25 * np.ones_like(lon)
polygon_lons = np.concatenate([lon, lon[::-1]])
polygon_lats = np.concatenate([lat1, lat2[::-1]])

vort = calculate_vort_and_div_shtns(up_sm2d[None], ut_sm2d[None], 90.-lat, lon, lmax, lmax)[0][0]
_scale = np.floor(np.log10(np.max(np.abs(vort[-1,lat_val]))))
_vm = np.max(np.abs(vort[-1,lat_val])) / 10**_scale
im = ax.pcolormesh(lon, lat[lat_val], vort[-1,lat_val]/10**_scale, transform=ccrs.PlateCarree(), cmap='bwr', rasterized=True, vmin=-_vm, vmax=_vm)
ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
gl.xlocator = plt.MultipleLocator(60)
gl.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])

lat_streamplot = (abs(lat)<=85)
speed = np.sqrt(up_sm2d[-1,lat_streamplot]**2 + ut_sm2d[-1,lat_streamplot]**2)
lw = 2.5 * speed / np.nanmax(speed)
ax.streamplot(lon, lat[lat_streamplot], up_sm2d[-1,lat_streamplot], -ut_sm2d[-1,lat_streamplot], transform=ccrs.PlateCarree(), density=1.1, color='k', linewidth=lw, zorder=2, arrowstyle='->', arrowsize=1.2)


cb = plt.colorbar(im, ax=ax, shrink=0.9, orientation='horizontal', location='top')
cb.set_label(f'$m={m}$ Equatorial Rossby mode\n $\\nu={np.round(nu0,1)}$ nHz'+'\n'+f"$\\zeta$ [$10^{{{int(_scale)}}}$ s$^{{-1}}$]", labelpad=5, fontsize=17)

plt.savefig(f'{FIG_DIR}/ef_m3_outro.png', bbox_inches='tight', dpi=300)

# %%
