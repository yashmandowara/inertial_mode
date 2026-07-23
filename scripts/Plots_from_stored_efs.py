# %%
import glob, os
import numpy as np
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from inertial_mode import *

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

save_fig = True

# %%
ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k*.npz')
ffiles = sorted(ffiles, key=os.path.getmtime)
# ffiles = ffiles[-5:] + ffiles[:-5] ##temporary fix to move last 5 files to top
print(ffiles[0], '\n', np.load(ffiles[0]).files)

# %%
proj_n45 = ccrs.Orthographic(central_longitude=0, central_latitude=45)
# proj_n15 = ccrs.Orthographic(central_longitude=0, central_latitude=15)
proj_0 = ccrs.Orthographic(central_longitude=0, central_latitude=15)
proj_arr = [proj_n45]*5 + [proj_0]*11
_vm_arr = [10, 4, 4, 4] + [2] + [1]*3 + [2]*8
_rm_arr = [30, 7, 7, 7, 4, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7]
# 44.23696156648795
# 59.55904783278694
# 9.066506861748033
# 13.261394096806566
# 5.550752391004763
# 2.2562176955962374
# 0.8336995308227876
# 0.49262170679461936
# 0.6282524259360498
# 1.1216807692788635
# 0.6825543345306436
# 1.161868841283993
# 0.6910596962620449
# 0.7988273130848366
# 0.6440584868126822
# 0.695439568133371

# %% [markdown]
# # EF plot start

# %%
#### mode k 1-4 figure:{f:ef1-4}
fig = plt.figure(figsize=(12, 14))
gs = gridspec.GridSpec(8, 4, figure=fig, wspace=0.35, hspace=0.2, height_ratios=[1, 0.1, 1, 1, 0.08, 0.1, 1, 0.08])
for i in np.arange(4):
    axi = i - 0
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
    ut_err_r, ut_err_i = data['ut_err_r'], data['ut_err_i']
    up_err_r, up_err_i = data['up_err_r'], data['up_err_i']
    rs_2d = data['rs_2d']
    rs_err = data['rs_err']

    _vm = _vm_arr[i]
    _rm = _rm_arr[i]

    ## black fillings for no data
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])

    ### row zero
    ax = fig.add_subplot(gs[0,axi])
    style1, = plt.plot(np.fft.fftshift(freq), np.fft.fftshift(p), color='k', linewidth=1)
    style2, = plt.plot(np.nan, np.nan, color='orange')
    if do_fit==True:
        style2, = plt.plot(np.sort(freq[freq_fit]), compute_lorentz_ln(np.sort(freq[freq_fit]), nu0, np.log(gamma), np.log(A), np.log(B)), color='orange')
    else:
        plt.scatter(nu0, A, color='orange', marker='o', s=20)
    style3 = ax.axvline(freq_filt[0], color='r', linestyle='--', linewidth=1)
    ax.axvline(freq_filt[1], color='r', linestyle='--', linewidth=1)
    ax.text(0.02, 0.9, f'$k={i+1}$\n', transform=ax.transAxes, ha='left', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='none', alpha=0))
    ax.set_xlabel('Frequency [nHz]', fontsize=14)
    ax.yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax.minorticks_on()
    ax.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True)
    if axi==0:
        ax.set_ylabel('Power [m$^2$s$^{-2}$nHz$^{-1}$]', fontsize=14)
    if gamma < 10:
        ax.set_xlim(-300, 100)
    else:
        ax.set_xlim(-450, 150)
    ax.set_ylim(0, p[freq_fit].max()*1.1)

    ### labels
    # style4 = ax.axvline(np.nan, color='magenta', linestyle='--', linewidth=1)
    handles, labels = [style1, style2, style3], ['Power (averaged over $\\lambda$)', 'Lorentzian fit', 'Frequency filter']
    if axi==0:
        fig.legend(handles, labels, loc='center', framealpha=1, borderpad=0, edgecolor='none', fontsize=12, ncols=4, bbox_to_anchor=(0.48, 0.96))


    ### v_THETA 2D
    if axi==0:
        ax = fig.add_subplot(gs[2,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[2,axi], projection=proj_arr[i])
    ax.pcolormesh(lon, lat[lat_val], ut_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ### v_PHI 2D
    if axi==0:
        ax = fig.add_subplot(gs[3,axi], frameon=False)
        ax.set_ylabel('$v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[3,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], up_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    ### row one
    ax = fig.add_subplot(gs[4,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m/s]', labelpad=-10)
    cb.set_ticks([-_vm, _vm])
    cb.ax.tick_params(labelsize=10)


    ### RS 2D
    if axi==0:
        ax = fig.add_subplot(gs[6,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[6,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], rs_2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_rm, vmax=_rm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ax = fig.add_subplot(gs[7,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m$^2$s$^{-2}$]', labelpad=-10)
    cb.set_ticks([-_rm, _rm])
    cb.ax.tick_params(labelsize=10)

if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/EFs_k1-4.pdf', bbox_inches='tight')
    plt.close('all')

# %%
#### mode k 5-8 figure:{f:ef5-8}
fig = plt.figure(figsize=(12, 14))
gs = gridspec.GridSpec(8, 4, figure=fig, wspace=0.35, hspace=0.2, height_ratios=[1, 0.1, 1, 1, 0.08, 0.1, 1, 0.08])
for i in np.arange(4,8):
    axi = i - 4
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
    ut_err_r, ut_err_i = data['ut_err_r'], data['ut_err_i']
    up_err_r, up_err_i = data['up_err_r'], data['up_err_i']
    rs_2d = data['rs_2d']
    rs_err = data['rs_err']

    _vm = _vm_arr[i]
    _rm = _rm_arr[i]

    ## black fillings for no data
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])



    ### row zero
    ax = fig.add_subplot(gs[0,axi])
    style1, = plt.plot(np.fft.fftshift(freq), np.fft.fftshift(p), color='k', linewidth=1)
    if do_fit==True:
        style2, = plt.plot(np.sort(freq[freq_fit]), compute_lorentz_ln(np.sort(freq[freq_fit]), nu0, np.log(gamma), np.log(A), np.log(B)), color='orange')
    else:
        plt.scatter(nu0, A, color='orange', marker='o', s=20)
    style3 = ax.axvline(freq_filt[0], color='r', linestyle='--', linewidth=1)
    ax.axvline(freq_filt[1], color='r', linestyle='--', linewidth=1)
    #ax.set_title(f'$k={i+1}$\n'+f"$m={m}$ {modetype} \n $\\nu={np.round(data['nu0'],1)}$ nHz \n"+y_1d, pad=10)
    ax.text(0.02, 0.9, f'$k={i+1}$\n', transform=ax.transAxes, ha='left', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='none', alpha=0))
    ax.set_xlabel('Frequency [nHz]', fontsize=14)
    ax.yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax.minorticks_on()
    ax.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True)

    if axi==0:
        ax.set_ylabel('Power [m$^2$s$^{-2}$nHz$^{-1}$]', fontsize=14)
    if gamma < 10:
        ax.set_xlim(-400, 0)
    else:
        ax.set_xlim(-450, 150)
    ax.set_ylim(0, p[freq_fit].max()*1.1)

    ### labels
    # style4 = ax.axvline(np.nan, color='magenta', linestyle='--', linewidth=1)
    handles, labels = [style1, style2, style3], ['Power (averaged over $\\lambda$)', 'Lorentzian fit', 'Frequency filter']
    if axi==0:
        fig.legend(handles, labels, loc='center', framealpha=1, borderpad=0, edgecolor='none', fontsize=12, ncols=4, bbox_to_anchor=(0.48, 0.96))



    ### v_THETA 2D
    if axi==0:
        ax = fig.add_subplot(gs[2,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[2,axi], projection=proj_arr[i])
    ax.pcolormesh(lon, lat[lat_val], ut_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ### v_PHI 2D
    if axi==0:
        ax = fig.add_subplot(gs[3,axi], frameon=False)
        ax.set_ylabel('$v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[3,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], up_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    ### row one
    ax = fig.add_subplot(gs[4,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m/s]', labelpad=-10)
    cb.set_ticks([-_vm, _vm])
    cb.ax.tick_params(labelsize=10)


    ### RS 2D
    if axi==0:
        ax = fig.add_subplot(gs[6,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[6,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], rs_2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_rm, vmax=_rm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ax = fig.add_subplot(gs[7,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m$^2$s$^{-2}$]', labelpad=-10)
    cb.set_ticks([-_rm, _rm])
    cb.ax.tick_params(labelsize=10)


if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/EFs_k5-8.pdf', bbox_inches='tight')
    plt.close('all')

# %%
#### mode k 9-12 figure:{f:ef9-12}
fig = plt.figure(figsize=(12, 14))
gs = gridspec.GridSpec(8, 4, figure=fig, wspace=0.35, hspace=0.2, height_ratios=[1, 0.1, 1, 1, 0.08, 0.1, 1, 0.08])
for i in np.arange(8, 12):
    axi = i - 8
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
    ut_err_r, ut_err_i = data['ut_err_r'], data['ut_err_i']
    up_err_r, up_err_i = data['up_err_r'], data['up_err_i']
    rs_2d = data['rs_2d']
    rs_err = data['rs_err']

    _vm = _vm_arr[i]
    _rm = _rm_arr[i]

    ## black fillings for no data
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])



    ### row zero
    ax = fig.add_subplot(gs[0,axi])
    style1, = plt.plot(np.fft.fftshift(freq), np.fft.fftshift(p), color='k', linewidth=1)
    if do_fit==True:
        style2, = plt.plot(np.sort(freq[freq_fit]), compute_lorentz_ln(np.sort(freq[freq_fit]), nu0, np.log(gamma), np.log(A), np.log(B)), color='orange')
    else:
        plt.scatter(nu0, A, color='orange', marker='o', s=20)
    style3 = ax.axvline(freq_filt[0], color='r', linestyle='--', linewidth=1)
    ax.axvline(freq_filt[1], color='r', linestyle='--', linewidth=1)
    #ax.set_title(f'$k={i+1}$\n'+f"$m={m}$ {modetype} \n $\\nu={np.round(data['nu0'],1)}$ nHz \n"+y_1d, pad=10)
    ax.text(0.02, 0.9, f'$k={i+1}$\n', transform=ax.transAxes, ha='left', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='none', alpha=0))
    ax.set_xlabel('Frequency [nHz]', fontsize=14)
    ax.yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax.minorticks_on()
    ax.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True)
    if axi==0:
        ax.set_ylabel('Power [m$^2$s$^{-2}$nHz$^{-1}$]', fontsize=14)
    ax.set_xlim(-450, 150)
    ax.set_ylim(0, p[freq_fit].max()*1.1)

    ### labels
    # style4 = ax.axvline(np.nan, color='magenta', linestyle='--', linewidth=1)
    handles, labels = [style1, style2, style3], ['Power (averaged over $\\lambda$)', 'Lorentzian fit', 'Frequency filter']
    if axi==0:
        fig.legend(handles, labels, loc='center', framealpha=1, borderpad=0, edgecolor='none', fontsize=12, ncols=4, bbox_to_anchor=(0.48, 0.96))




    ### v_THETA 2D
    if axi==0:
        ax = fig.add_subplot(gs[2,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[2,axi], projection=proj_arr[i])
    ax.pcolormesh(lon, lat[lat_val], ut_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ### v_PHI 2D
    if axi==0:
        ax = fig.add_subplot(gs[3,axi], frameon=False)
        ax.set_ylabel('$v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[3,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], up_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    ### row one
    ax = fig.add_subplot(gs[4,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m/s]', labelpad=-10)
    cb.set_ticks([-_vm, _vm])
    cb.ax.tick_params(labelsize=10)


    ### RS 2D
    if axi==0:
        ax = fig.add_subplot(gs[6,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[6,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], rs_2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_rm, vmax=_rm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ax = fig.add_subplot(gs[7,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m$^2$s$^{-2}$]', labelpad=-10)
    cb.set_ticks([-_rm, _rm])
    cb.ax.tick_params(labelsize=10)


if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/EFs_k9-12.pdf', bbox_inches='tight')
    plt.close('all')

# %%
#### mode k 13-16 figure:{f:ef13-16}
fig = plt.figure(figsize=(12, 14))
gs = gridspec.GridSpec(8, 4, figure=fig, wspace=0.35, hspace=0.2, height_ratios=[1, 0.1, 1, 1, 0.08, 0.1, 1, 0.08])
for i in np.arange(12, 16):
    axi = i - 12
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
    ut_err_r, ut_err_i = data['ut_err_r'], data['ut_err_i']
    up_err_r, up_err_i = data['up_err_r'], data['up_err_i']
    rs_2d = data['rs_2d']
    rs_err = data['rs_err']

    _vm = _vm_arr[i]
    _rm = _rm_arr[i]

    ## black fillings for no data
    lat1 = 90 * np.ones_like(lon)
    lat2 = 86.25 * np.ones_like(lon)
    polygon_lons = np.concatenate([lon, lon[::-1]])
    polygon_lats = np.concatenate([lat1, lat2[::-1]])



    ### row zero
    ax = fig.add_subplot(gs[0,axi])
    style1, = plt.plot(np.fft.fftshift(freq), np.fft.fftshift(p), color='k', linewidth=1)
    if do_fit==True:
        style2, = plt.plot(np.sort(freq[freq_fit]), compute_lorentz_ln(np.sort(freq[freq_fit]), nu0, np.log(gamma), np.log(A), np.log(B)), color='orange')
    else:
        plt.scatter(nu0, A, color='orange', marker='o', s=20)
    style3 = ax.axvline(freq_filt[0], color='r', linestyle='--', linewidth=1)
    ax.axvline(freq_filt[1], color='r', linestyle='--', linewidth=1)
    #ax.set_title(f'$k={i+1}$\n'+f"$m={m}$ {modetype} \n $\\nu={np.round(data['nu0'],1)}$ nHz \n"+y_1d, pad=10)
    ax.text(0.02, 0.9, f'$k={i+1}$\n', transform=ax.transAxes, ha='left', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='none', alpha=0))
    ax.text(0.5, 0.9, f'$k={i+1}$\n', transform=ax.transAxes, ha='center', va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='none', alpha=0))
    ax.set_xlabel('Frequency [nHz]', fontsize=14)
    ax.yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax.minorticks_on()
    ax.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True)

    if axi==0:
        ax.set_ylabel('Power [m$^2$s$^{-2}$nHz$^{-1}$]', fontsize=14)
    ax.set_xlim(-450, 150)
    ax.set_ylim(0, p[freq_fit].max()*1.1)

    ### labels
    # style4 = ax.axvline(np.nan, color='magenta', linestyle='--', linewidth=1)
    handles, labels = [style1, style2, style3], ['Power (averaged over $\\lambda$)', 'Lorentzian fit', 'Frequency filter']
    if axi==0:
        fig.legend(handles, labels, loc='center', framealpha=1, borderpad=0, edgecolor='none', fontsize=12, ncols=4, bbox_to_anchor=(0.48, 0.96))


    # ## empty space
    # ax = fig.add_subplot(gs[1,axi])
    # ax.axis('off')


    ### v_THETA 2D
    if axi==0:
        ax = fig.add_subplot(gs[2,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[2,axi], projection=proj_arr[i])
    ax.pcolormesh(lon, lat[lat_val], ut_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ### v_PHI 2D
    if axi==0:
        ax = fig.add_subplot(gs[3,axi], frameon=False)
        ax.set_ylabel('$v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[3,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], up_sm2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_vm, vmax=_vm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])

    ### row one
    ax = fig.add_subplot(gs[4,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m/s]', labelpad=-10)
    cb.set_ticks([-_vm, _vm])
    cb.ax.tick_params(labelsize=10)


    ### RS 2D
    if axi==0:
        ax = fig.add_subplot(gs[6,axi], frameon=False)
        ax.set_ylabel('$v_{\\theta}v_{\\phi}$', fontsize=16, labelpad=20)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[6,axi], projection=proj_arr[i])
    mesh = ax.pcolormesh(lon, lat[lat_val], rs_2d[-1,lat_val], transform=ccrs.PlateCarree(), cmap='bwr', vmin=-_rm, vmax=_rm, rasterized=True)
    ax.fill(polygon_lons, polygon_lats, color='k', alpha=1, transform=ccrs.PlateCarree())
    ax.plot(np.linspace(-180,180,1000), [abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    ax.plot(np.linspace(-180,180,1000), [-abs(crit_lat)]*1000, color='magenta', linestyle='--', linewidth=1.5, transform=ccrs.Geodetic())
    gl = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.35,color='k',linestyle='-')
    gl.xlocator = plt.MultipleLocator(60)
    gl.ylocator = mticker.FixedLocator([-60, -30,  0, 30, 60])


    ax = fig.add_subplot(gs[7,axi])
    cb = plt.colorbar(mesh, cax=ax, orientation='horizontal', location='bottom', shrink=0.8)
    cb.set_label('[m$^2$s$^{-2}$]', labelpad=-10)
    cb.set_ticks([-_rm, _rm])
    cb.ax.tick_params(labelsize=10)


if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/EFs_k13-16.pdf', bbox_inches='tight')
    plt.close('all')

# %% [markdown]
# ## Eigenfunction plots done

# %%
###### RRRRRRSSSSSSSS figure:{f:RS1D}

fig, ax = plt.subplots(4, 4, figsize=(12, 12), sharex=True)
for i in range(4):
    ax[-1, i].set_xlabel('Latitude', fontsize=14)
    ax[-1, i].set_xticks(np.arange(-90, 91, 30))
    ax[-1, i].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
    ax[i, 0].set_ylabel('$Q_{\\theta\\phi,k}$ [m$^2$s$^{-2}$]', fontsize=14)

RS = []
RSA = []
RSQ = []
RS_ERR = []
_cl_arr = []
ax = ax.ravel()
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = data['m']
    rs = data['rs']
    RS.append(rs)
    modetype = data['modetype']
    rs_err = data['rs_err']
    rsa = data['rsa']
    RSA.append(rsa)
    rsq = data['rsq']
    RSQ.append(rsq)
    RS_ERR.append(rs_err)
    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    crit_lat = data['crit_lat_surf']
    _cl_arr.append(crit_lat)
    ax[j].plot(lat[lat_val], rs[lat_val], 'k-', label='Full Period $(2010-25)$')
    ax[j].plot(lat[lat_val], rsa[lat_val], 'r-', lw=1, alpha=0.7, label='Active Sun $(2012-14)$')
    ax[j].plot(lat[lat_val], rsq[lat_val], 'b-', lw=1, alpha=0.7, label='Quiet Sun $(2018-20)$')
    ax[j].fill_between(lat[lat_val], (rs-rs_err)[lat_val], (rs+rs_err)[lat_val], color='grey', alpha=0.5)
    ax[j].grid(True, linestyle='--', alpha=0.5)
    ax[j].set_xlim(0, 90)
    ax[j].set_xticks(np.arange(0, 91, 15))
    _rm = 1.1 * np.nanmax(np.abs(np.concatenate((rs[lat_val], rsa[lat_val], rsq[lat_val]))))
    ax[j].set_ylim(-_rm, _rm)
    ax[j].minorticks_on()
    ax[j].tick_params(which='both', direction='in', labelsize=14)
    ax[j].yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax[j].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
    ax[j].set_title(f'$k={j+1}$' + '\n' + f'$m={m}$ {modetype}', fontsize=14)
    ax[j].axvline(crit_lat, color='magenta', linestyle='--', lw=1)
    ax[j].axvline(-crit_lat, color='magenta', linestyle='--', lw=1)
    ax[j].axhline(0, color='k', linestyle='-', lw=0.5)
    # ax[j].axvline(0, color='k', linestyle='-', lw=0.5)

plt.tight_layout()
ax[j].legend(bbox_to_anchor=(0, -0.38), loc='lower right', framealpha=1, edgecolor='none', ncols=3, fontsize=14)
if save_fig:
    fig.savefig('/scratch/seismo/mandowara/2025_07/RS_1D.pdf', bbox_inches='tight')
    plt.close('all')

# %% [markdown]
# # RS sum modes all

# %%
# from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# ####### label f:RSsum for the paper

# RS=np.asarray(RS)
# RSA=np.asarray(RSA)
# RSQ=np.asarray(RSQ)
# # RS_ERR_net = np.sqrt(np.sum(np.asarray(RS_ERR)**2, axis=0))  # assuming errors are independent and similar for all three datasets

# plt.figure(figsize=(5,4))
# plt.plot(lat[lat_val], RS.sum(axis=0)[lat_val], 'k-', label='Full $(2010-25)$')
# plt.plot(lat[lat_val], RSA.sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7, label='Active $(2012-14)$')
# plt.plot(lat[lat_val], RSQ.sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7, label='Quiet $(2018-20)$')

# plt.legend(framealpha=1, edgecolor='none')
# # plt.grid(True, linestyle='--', alpha=0.5)
# plt.xlim(-90, 90)
# plt.xticks(np.arange(-90, 91, 45))
# plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
# plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# plt.xlabel('Latitude', fontsize=14)
# plt.ylabel('$Q_{\\theta\\phi}^{\\rm modes}$ [m$^2$s$^{-2}$]')
# plt.title('Reynolds stress of 16 modes', fontsize=14)
# plt.axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
# plt.axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)

# # Create an inset axis
# ax = plt.gca()
# axins = inset_axes(ax, width="60%", height="35%", loc='lower right', borderpad=1.4)

# # Plot the same data in the inset
# axins.plot(lat[lat_val], RS.sum(axis=0)[lat_val], 'k-')
# axins.plot(lat[lat_val], RSA.sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7)
# axins.plot(lat[lat_val], RSQ.sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7)
# axins.axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
# axins.axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)

# # Set zoomed-in limits (adjust as needed for your data)
# axins.set_xlim(-45, 45)
# axins.set_ylim(-4,4)
# # axins.grid(True, linestyle='--', alpha=0.5)

# # Remove tick labels for clarity
# axins.set_yticks([-3, 0, 3])
# axins.set_yticklabels([-3, 0, 3])
# axins.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
# axins.set_xticks([-30, 0, 30])
# axins.set_xticklabels([-30, 0, 30])
# axins.xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel0))
# axins.tick_params(labelsize=10)

# mark_inset(ax, axins, loc1=1, loc2=3, fc="none", ec="0.5")

# if save_fig:
#     plt.savefig('/scratch/seismo/mandowara/2025_07/RS_1D_sum.pdf', bbox_inches='tight')
#     # plt.close('all')

# %%
###### label f:RSsum for the paper
RS=np.asarray(RS)
RSA=np.asarray(RSA)
RSQ=np.asarray(RSQ)

fig, ax = plt.subplots(2, 1, figsize=(5,8))

ax[0].plot(lat[lat_val], RS.sum(axis=0)[lat_val], 'k-', label='Full $(2010-25)$')
ax[0].plot(lat[lat_val], RSA.sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7, label='Active $(2012-14)$')
ax[0].plot(lat[lat_val], RSQ.sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7, label='Quiet $(2018-20)$')

ax[0].legend(framealpha=1, edgecolor='none')
# plt.grid(True, linestyle='--', alpha=0.5)
ax[0].set_xlim(-90, 90)
ax[0].set_xticks(np.arange(-90, 91, 45))
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[1].set_xlabel('Latitude', fontsize=14)
ax[0].set_ylabel('$Q_{\\theta\\phi}^{\\rm modes}$ [m$^2$s$^{-2}$]')
# ax[0].set_title('Reynolds stress of 16 modes', fontsize=14)
ax[0].axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax[0].axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)


# Plot the same data in the inset
ax[1].plot(lat[lat_val], RS.sum(axis=0)[lat_val], 'k-')
ax[1].plot(lat[lat_val], RSA.sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7)
ax[1].plot(lat[lat_val], RSQ.sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7)
ax[1].axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax[1].axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)

# Set zoomed-in limits (adjust as needed for your data)
ax[1].set_xlim(-45, 45)
ax[1].set_ylim(-4,4)
# axins.grid(True, linestyle='--', alpha=0.5)

# Remove tick labels for clarity
ax[1].set_yticks(np.arange(-4, 5, 2))
ax[1].set_yticklabels(np.arange(-4, 5, 2))
ax[1].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[1].set_xticks(np.arange(-45, 46, 15))
ax[1].set_xticklabels(np.arange(-45, 46, 15))
ax[1].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel0))
ax[1].set_ylabel('$Q_{\\theta\\phi}^{\\rm modes}$ [m$^2$s$^{-2}$]')


if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/RS_1D_sum.pdf', bbox_inches='tight')
    # plt.close('all')

# %% [markdown]
# # RS all together stacked side-by-side

# %%
### for figure:{f:rs_allto}
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import FancyBboxPatch
RS=np.asarray(RS)
RSA=np.asarray(RSA)
RSQ=np.asarray(RSQ)

_cl_arr = np.asarray(_cl_arr)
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
RSA_vis = RSA.copy()
RSQ_vis = RSQ.copy()
# Set small values to NaN for better visualization
RS_vis[np.abs(RS_vis) < 1e-6] = np.nan
RSA_vis[np.abs(RSA_vis) < 1e-6] = np.nan
RSQ_vis[np.abs(RSQ_vis) < 1e-6] = np.nan
_vm = 24

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 4), sharex=True, sharey=True)
# mesh = ax.pcolormesh(np.arange(len(RS))+1, lat[lat_val], np.asarray(RS_vis[:,lat_val]).T, cmap=cmap, rasterized=True, vmin=-_vm, vmax=_vm)
mesh = ax.pcolormesh(np.arange(len(RS))+1, lat[lat_val], np.asarray(RS_vis[:,lat_val]).T, cmap=cmap, rasterized=True, norm=SymLogNorm(linthresh=0.5, linscale=1, vmin=-_vm, vmax=_vm, base=10))
ax.plot(np.arange(len(RS))+1, _cl_arr, color='magenta', linestyle='--', linewidth=1, label='Critical latitude')
ax.plot(np.arange(len(RS))+1, -_cl_arr, color='magenta', linestyle='--', linewidth=1)
ax.axvline(5.5, color='k', linestyle='-', linewidth=1, alpha=0.7)
ax.axvline(8.5, color='k', linestyle='--', linewidth=1, alpha=0.7)
ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${int(x)}$'))
ax.set_yticks(np.arange(-90, 91, 30))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax.set_ylabel('Latitude')
ax.set_xlabel('Index $k$')
ax.legend(fontsize=10)
ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
ax.set_ylim(-90, 90)
ax.set_xlim(0.5, 16.5)

cb = fig.colorbar(mesh, ax=ax, label='$Q_{\\theta\\phi,k}$ [m$^2$s$^{-2}$]')
cb_ticks = [-_vm, -1,  0,  1,  _vm]
cb.locator = mticker.FixedLocator(cb_ticks)
cb.update_ticks()
cb.set_ticklabels([str(tick) for tick in cb_ticks])
cb.ax.yaxis.set_major_locator(mticker.FixedLocator(cb_ticks))
cb.ax.yaxis.set_minor_locator(mticker.NullLocator())
cb.ax.yaxis.set_major_formatter(mticker.FixedFormatter([f'$-{_vm}$', '$-1$', '$0$', '$1$', f'${_vm}$']))

cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${int(x)}$'))


def add_curly_brace(ax, xspan, y, text, height=0.3, width=0.2, text_offset=0.1, fontsize=11):
    """Draw a curly brace above the plot between xspan (tuple), at height y."""
    x0, x1 = xspan
    xm = (x0 + x1) / 2
    # Draw the curly brace using a FancyBboxPatch with 'round' boxstyle
    brace = FancyBboxPatch((x0, y), x1 - x0, height, boxstyle="round,pad=0.2,rounding_size=0.15",
                           linewidth=1.5, edgecolor='k', facecolor='k', mutation_aspect=0.2)
    ax.add_patch(brace)
    ax.text(xm, y + height + text_offset, text, ha='center', va='bottom', fontsize=fontsize)

# Set y position above the plot (in data coordinates)
y_brace = lat[lat_val].max() + 5

add_curly_brace(ax, (0, 5.5), y_brace, 'HL'+'\n'+r'$1\leq m\leq 3$', height=5, width=0.2)
add_curly_brace(ax, (5.5, 8.5), y_brace, 'ER'+'\n'+r'$3\leq m\leq 5$', height=5, width=0.2)
add_curly_brace(ax, (8.5, 16), y_brace, 'ER'+'\n'+r'$m\geq 6$', height=5, width=0.2)

plt.tight_layout()

if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/RS_all_together.pdf', bbox_inches='tight')

# %%
RS = np.asarray(RS)
RS_ERR = np.asarray(RS_ERR)
RS_eq = np.sum(RS[5:], axis=0)
rs_err_eq = np.sqrt(np.sum(RS_ERR[5:]**2, axis=0))
plt.plot(lat[lat_val], RS_eq[lat_val], 'k-', label='equatorial sum')
plt.fill_between(lat[lat_val], (RS_eq - rs_err_eq)[lat_val], (RS_eq + rs_err_eq)[lat_val], color='grey', alpha=0.5, label='error')
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim(-90, 90)
plt.minorticks_on()
plt.axhline(0, color='k', linestyle='-', lw=0.5)
plt.axvline(0, color='k', linestyle='-', lw=0.5)
plt.xticks(np.arange(-90, 91, 30))
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
plt.tick_params(which='both', direction='in')
plt.xlabel('Latitude')
plt.ylabel(r'$Q_{\theta\phi,k}$ [m$^2$s$^{-2}$]')
plt.title('$\sum Q_{\\theta\\phi,k}$ for Equatorial Modes', fontsize=16, pad=10)

# %%
# for all modes
RS_all = np.sum(RS, axis=0)
rs_err_all = np.sqrt(np.sum(rs_err**2, axis=0))
plt.plot(lat[lat_val], RS_all[lat_val], 'k-', label='all modes sum')
plt.fill_between(lat[lat_val], (RS_all - rs_err_all)[lat_val], (RS_all + rs_err_all)[lat_val], color='grey', alpha=0.5, label='error')
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim(-90, 90)
plt.minorticks_on()
plt.axhline(0, color='k', linestyle='-', lw=0.5)
plt.axvline(0, color='k', linestyle='-', lw=0.5)
plt.xticks(np.arange(-90, 91, 30))
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
plt.tick_params(which='both', direction='in')
plt.xlabel('Latitude')
plt.ylabel(r'$Q_{\theta\phi,k}$ [m$^2$s$^{-2}$]')
plt.title('$\sum Q_{\\theta\\phi,k}$ for All Modes', fontsize=16, pad=10)

# %%
Rsun = 695700000.0  # in meters
RS_all_coeffs = legendre_coefficients(np.cos(np.deg2rad(90-lat)), RS_all * np.sin(np.deg2rad(90-lat)), 37)
dRS_all_coeffs = np.polynomial.legendre.Legendre(RS_all_coeffs).deriv()
dRS_all = dRS_all_coeffs(np.cos(np.deg2rad(90-lat)))/(np.sin(np.deg2rad(90-lat))*Rsun*0.99725)
plt.plot(lat[lat_val], dRS_all[lat_val], 'k-', label='derivative of all modes sum')
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim(-90, 90)
plt.minorticks_on()
plt.axhline(0, color='k', linestyle='-', lw=0.5)
plt.axvline(0, color='k', linestyle='-', lw=0.5)
plt.xticks(np.arange(-90, 91, 30))
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
plt.tick_params(which='both', direction='in')
plt.xlabel('Latitude')
plt.ylabel('$\\nabla\\cdot \\sum Q_{\\theta\\phi,k}$ [ms$^{-2}$]')
plt.title('$\\nabla\\cdot\\sum Q_{\\theta\\phi,k}$ for All Modes', fontsize=16, pad=10)

# %%
Rsun = 6.96e8  # in meters
RS_all_coeffs = legendre_coefficients(np.cos(np.deg2rad(90-lat)), RS_all * np.sin(np.deg2rad(90-lat)), 37)
dRS_all_coeffs = np.polynomial.legendre.Legendre(RS_all_coeffs).deriv()
dRS_all = dRS_all_coeffs(np.cos(np.deg2rad(90-lat)))/(np.sin(np.deg2rad(90-lat))*Rsun*0.99725)
plt.plot(lat[lat_val], dRS_all[lat_val]*365.25*86400, 'k.-', label='derivative of all modes sum')
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim(-90, 90)
# plt.ylim(-15,11)
plt.minorticks_on()
plt.axhline(0, color='k', linestyle='-', lw=0.5)
plt.axvline(0, color='k', linestyle='-', lw=0.5)
plt.xticks(np.arange(-90, 91, 30))
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
plt.tick_params(which='both', direction='in')
plt.xlabel('Latitude')
plt.ylabel('$\\nabla\\cdot Q_{\\theta\\phi,k}$ [m/s per year]')
plt.title('$\\nabla\\cdot\\sum Q_{\\theta\\phi,k}$ for All Modes', fontsize=16, pad=10)

# %%
1/(7e8 * np.sin(np.deg2rad(90))) * 1e9 /(2*np.pi)

# %%
######## OTHER quantities

fig, ax = plt.subplots(4, 4, figsize=(10, 10), sharex=True)
for i in range(4):
    ax[-1, i].set_xlabel('Latitude')
    ax[-1, i].set_xticks(np.arange(-90, 91, 30))
    ax[-1, i].set_xticklabels([f'{int(x)}°' for x in np.arange(-90, 91, 30)])
    ax[i, 0].set_ylabel(r'$u_\phi$ $[m/s]$')
ax = ax.ravel()
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = data['m']
    rs_err = data['rs_err']
    modetype = data['modetype']
    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    up_err_r, up_err_i = data['up_err_r'], data['up_err_i']
    ut_err_r, ut_err_i = data['ut_err_r'], data['ut_err_i']
    up_ef = data['up_sm']
    ut_ef = data['ut_sm']
    crit_lat = data['crit_lat_surf']
    # ax[j].plot(lat[lat_val], up_ef.real[-1,lat_val], 'r-')
    # ax[j].plot(lat[lat_val], up_ef.imag[-1,lat_val], 'b-')
    # ax[j].plot(lat[lat_val], ut_err_r[lat_val], 'r-')
    # ax[j].plot(lat[lat_val], ut_err_i[lat_val], 'b-')

    ax[j].plot(lat[lat_val], rs_err[lat_val], 'k-')

    ax[j].grid(True, linestyle='--', alpha=0.5)
    ax[j].set_xlim(-90, 90)
    ax[j].minorticks_on()
    ax[j].tick_params(which='both', direction='in')
    ax[j].set_title(rf'$m={m}$ {modetype}, $\nu_h={np.round(nu0,2)}$')
    ax[j].axvline(crit_lat, color='magenta', linestyle='--', alpha=0.6)
    ax[j].axvline(-crit_lat, color='magenta', linestyle='--', alpha=0.6)


plt.tight_layout()
# fig.savefig('/scratch/seismo/mandowara/2025_06/RS_1D.pdf', bbox_inches='tight')

# %%
######## figure:{f:legendre_coeffs}

fig, ax = plt.subplots(4, 4, figsize=(10, 10), sharex=True)
for i in range(4):
    ax[-1, i].set_xlabel('$l$')
    ax[i, 0].set_ylabel('$|C_{j,l}|^2$')
ax = ax.ravel()
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = data['m']
    modetype = data['modetype']
    nu0 = data['nu0']
    l_up = data['l_arr']
    l_ut = data['l_arr']
    mask_up = data['mask']
    mask_ut = data['mask']
    fl_up = data['fl_up']
    fl_ut = data['fl_ut']
    sym_t = data['sym_t']

    if sym_t == '+':
        l_up = l_up[1::2]
        fl_up = fl_up[1::2]
        mask_up = mask_up[1::2]
        l_ut = l_ut[::2]
        fl_ut = fl_ut[::2]
        mask_ut = mask_ut[::2]
    elif sym_t == '-':
        l_up = l_up[0::2]
        fl_up = fl_up[0::2]
        mask_up = mask_up[0::2]
        l_ut = l_ut[1::2]
        fl_ut = fl_ut[1::2]
        mask_ut = mask_ut[1::2]

    ax[j].plot(l_up, abs(fl_up)**2, 'r.-', label='$\\phi$')
    ax[j].plot(l_ut, abs(fl_ut)**2, 'b.-', label='$\\theta$')
    ax[j].fill_between(l_up[mask_up], 0, abs(fl_up[mask_up])**2, color='r', alpha=0.3)
    ax[j].fill_between(l_ut[mask_ut], 0, abs(fl_ut[mask_ut])**2, color='b', alpha=0.3)

    ax[j].legend()
    ax[j].grid(True, linestyle='--', alpha=0.5)
    ax[j].semilogy()
    ax[j].set_xticks([0,10,20,30])
    ax[j].minorticks_on()
    ax[j].tick_params(which='both', direction='in')
    ax[j].set_title(f'$k={j+1}$, $m={m}$'+'\n'+f'{modetype} $\\nu_k={np.round(nu0,1)}$ nHz', fontsize=14)

plt.tight_layout()
if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/Legendre_coeffs.pdf', bbox_inches='tight')

# %%
######## figure:{f:legendre_coeffs} rs

try:
    fig, ax = plt.subplots(4, 4, figsize=(10, 10), sharex=True)
    for i in range(4):
        ax[-1, i].set_xlabel('$l$')
        ax[i, 0].set_ylabel('$|C_{j,l}|^2$')
    ax = ax.ravel()
    for j, f in enumerate(ffiles):
        data = np.load(f)
        m = data['m']
        rs_err = data['rs_err']
        modetype = data['modetype']
        lat = data['lat']
        lat_val = abs(lat)<=85
        nu0 = data['nu0']
        l_rs = data['l_arr']
        mask = data['mask']
        fl_rs = data['fl_rs']
        ax[j].plot(l_rs[1::2], abs(fl_rs[1::2])**2, 'r.-', label='$\\phi$')
        ax[j].fill_between(l_rs[mask][1::2], 0, abs(fl_rs[mask][1::2])**2, color='k', alpha=0.3)
        ax[j].legend()
        ax[j].grid(True, linestyle='--', alpha=0.5)
        ax[j].set_ylim(bottom=0)
        # ax[j].semilogy()
        ax[j].set_xticks([0,10,20,30])
        ax[j].minorticks_on()
        ax[j].tick_params(which='both', direction='in')
        ax[j].set_title(f'$k={j+1}$, $m={m}$'+'\n'+f'{modetype} $\\nu_k={np.round(nu0,1)}$ nHz', fontsize=14)


    plt.tight_layout()
    if save_fig:
        plt.savefig('/scratch/seismo/mandowara/2025_07/Legendre_coeffs_rs.pdf', bbox_inches='tight')

except:
    print("Using the independent uphi utheta script")
    pass

# %% [markdown]
# # Last cell for plots (yet)

# %%
######## OTHER quantities

fig, ax = plt.subplots(4, 4, figsize=(10, 10), sharex=True)
for i in range(4):
    ax[-1, i].set_xlabel('Latitude')
    ax[-1, i].set_xticks(np.arange(-90, 91, 30))
    ax[-1, i].set_xticklabels([f'{int(x)}°' for x in np.arange(-90, 91, 30)])
    ax[i, 0].set_ylabel(r'$u_\phi$ $[m/s]$')
ax = ax.ravel()
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = int(f.split('_')[-3])
    modetype = f.split('_')[-2]
    if modetype == 'hp+':
        modetype = 'HL$-$'
    elif modetype == 'lt+':
        modetype = 'ER$+$'
    elif modetype == 'hp-':
        modetype = 'HL$+$'
    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    # ut_ef = data['ut_ef']
    err_t = data['err_t']
    err_p = data['err_p']
    # err_t = data['err_t']
    # rs = data['rs']
    crit_lat = data['crit_lat_surf']
    #### data['rs_err'][-1]
    #### 0.5 * (np.sqrt(err_pr**2 * ut_ef.real**2 + err_tr**2 * up_ef.real**2) + np.sqrt(err_pi**2 * ut_ef.imag**2 + err_ti**2 * up_ef.imag**2))[-1]
    #### 0.5 * np.sqrt(err_p**2 * abs(ut_ef)**2 + err_t**2 * abs(up_ef)**2)[-1]
    ax[j].plot(lat[lat_val], err_p[-1,lat_val], 'r-')
    ax[j].plot(lat[lat_val], err_t[-1,lat_val], 'b-')
    # ax[j].fill_between(lat[lat_val], (up_ef.real-err_p)[-1,lat_val], (up_ef.real+err_p)[-1,lat_val], color='r', alpha=0.5)
    # ax[j].fill_between(lat[lat_val], (up_ef.imag-err_p)[-1,lat_val], (up_ef.imag+err_p)[-1,lat_val], color='b', alpha=0.5)
    ax[j].grid(True, linestyle='--', alpha=0.5)
    ax[j].set_xlim(-90, 90)
    ax[j].minorticks_on()
    ax[j].tick_params(which='both', direction='in')
    ax[j].set_title(rf'$m={m}$ {modetype}, $\nu_h={np.round(nu0,2)}$')
    ax[j].axvline(crit_lat, color='magenta', linestyle='--', alpha=0.6)
    ax[j].axvline(-crit_lat, color='magenta', linestyle='--', alpha=0.6)


plt.tight_layout()
# fig.savefig('/scratch/seismo/mandowara/2025_06/RS_1D.pdf', bbox_inches='tight')

# %%
######## OTHER quantities

fig, ax = plt.subplots(4, 4, figsize=(10, 10), sharex=True)
for i in range(4):
    ax[-1, i].set_xlabel('Latitude')
    ax[-1, i].set_xticks(np.arange(-90, 91, 30))
    ax[-1, i].set_xticklabels([f'{int(x)}°' for x in np.arange(-90, 91, 30)])
    ax[i, 0].set_ylabel(r'$u_\phi$ $[m/s]$')
ax = ax.ravel()
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = int(f.split('_')[-3])
    modetype = f.split('_')[-2]
    if modetype == 'hp+':
        modetype = 'HL$-$'
    elif modetype == 'lt+':
        modetype = 'ER$+$'
    elif modetype == 'hp-':
        modetype = 'HL$+$'
    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    ut_ef = data['ut_ef']
    up_ef = data['up_ef']
    err_p = data['err_p']
    err_t = data['err_t']
    up_2d = get_eigenfunction_2d(up_ef, m, data['lon'])
    ut_2d = get_eigenfunction_2d(ut_ef, m, data['lon'])
    print(np.nanmax(up_2d * ut_2d))
    # # rs = data['rs']
    # crit_lat = data['crit_lat_surf']
    # #### data['rs_err'][-1]
    # #### 0.5 * (np.sqrt(err_pr**2 * ut_ef.real**2 + err_tr**2 * up_ef.real**2) + np.sqrt(err_pi**2 * ut_ef.imag**2 + err_ti**2 * up_ef.imag**2))[-1]
    # #### 0.5 * np.sqrt(err_p**2 * abs(ut_ef)**2 + err_t**2 * abs(up_ef)**2)[-1]
    # ax[j].plot(lat[lat_val], err_p[-1,lat_val], 'r-')
    # ax[j].plot(lat[lat_val], err_t[-1,lat_val], 'b-')
    # # ax[j].fill_between(lat[lat_val], (up_ef.real-err_p)[-1,lat_val], (up_ef.real+err_p)[-1,lat_val], color='r', alpha=0.5)
    # # ax[j].fill_between(lat[lat_val], (up_ef.imag-err_p)[-1,lat_val], (up_ef.imag+err_p)[-1,lat_val], color='b', alpha=0.5)
    # ax[j].grid(True, linestyle='--', alpha=0.5)
    # ax[j].set_xlim(-90, 90)
    # ax[j].minorticks_on()
    # ax[j].tick_params(which='both', direction='in')
    # ax[j].set_title(rf'$m={m}$ {modetype}, $\nu_h={np.round(nu0,2)}$')
    # ax[j].axvline(crit_lat, color='magenta', linestyle='--', alpha=0.6)
    # ax[j].axvline(-crit_lat, color='magenta', linestyle='--', alpha=0.6)


plt.tight_layout()
# fig.savefig('/scratch/seismo/mandowara/2025_06/RS_1D.pdf', bbox_inches='tight')

# %%
# files = ['/scratch/seismo/mandowara/2025_06/mc_old_60_SFF_gamma_novd/hmi_rda_05_new_300_1_hp+_-89.0.npz',
#          '/scratch/seismo/mandowara/2025_06/mc_old_72.5_SFF_gamma_novd/hmi_rda_05_new_300_1_hp+_-89.0.npz']

# files = ['/scratch/seismo/mandowara/2025_06/mc_old_60_SFF_gamma_novd/hmi_rda_05_new_300_1_hp-_-87.0.npz',
#          '/scratch/seismo/mandowara/2025_06/mc_old_72.5_SFF_gamma_novd/hmi_rda_05_new_300_1_hp-_-87.0.npz']

files = ['/scratch/seismo/mandowara/2025_06/mc_old_60_SFF_gamma_novd/hmi_rda_05_new_300_13_lt+_-72.0.npz',
         '/scratch/seismo/mandowara/2025_06/mc_old_72.5_SFF_gamma_novd/hmi_rda_05_new_300_13_lt+_-72.0.npz']

for f in files:
    data = np.load(f)
    plt.plot(data['t'], abs(data['time_dep']))

# %%
for f in ffiles:
    data = np.load(f)
    m = int(f.split('_')[-3])
    modetype = f.split('_')[-2]
    lat = data['lat']
    up_ef, colat = data['up_ef'], 90-data['lat']
    ut_ef, lon = data['ut_ef'], data['lon']
    up2d = get_eigenfunction_2d(up_ef, m, lon)
    ut2d = get_eigenfunction_2d(ut_ef, m, lon)
    LAT, LON = np.meshgrid(data['lat'], data['lon'], indexing='ij')

    print(m, modetype, data['nu0'], data['gamma'], data['crit_lat'], lat[np.unravel_index(np.argmax(np.sqrt(up2d**2+ut2d**2)), up2d.shape)[1]], np.max(np.sqrt(up2d**2+ut2d**2)), lat[np.unravel_index(np.argmax(data['rs']), data['rs'].shape)[0]], np.max(data['rs']))

# %%
r_idx = -1
cutoff = [24, 22, 24, 28, 26, 24, 24, 20, 14, 10, 10, 10, 10, 10, 10, 10]
assert len(ffiles) == len(cutoff), "Mismatch in number of files and cutoff values"
q_sm_total = 0
q_total = 0
for f, cut in zip(ffiles, cutoff):
    data = np.load(f)
    m = int(f.split('_')[-3])
    modetype = f.split('_')[-2]
    lat = data['lat']
    up_ef, colat = data['up_ef'], 90-data['lat']
    ut_ef, lon = data['ut_ef'], data['lon']
    lat_val = abs(lat)<=80

    p_coeffs = legendre_coefficients(np.cos(np.deg2rad(colat)), up_ef, degree=36)
    t_coeffs = legendre_coefficients(np.cos(np.deg2rad(colat)), ut_ef, degree=36)
    L = np.arange(len(p_coeffs))

    fig, ax = plt.subplots(1, 4, figsize=(14, 4))
    if modetype == 'hp+':
        sttr = 'HL-'
    elif modetype == 'hp-':
        sttr = 'HL+'
    else:
        sttr = 'ER+'

    ax[0].set_title(f'$m=${m}, {sttr}, $\\nu={data["nu0"]:.2f}$ nHz, $\\theta_c=${data["crit_lat"]:.1f}$^\\circ$', fontsize=10)
    if modetype == 'hp+':
        ax[0].plot(L[::2], abs(np.asarray(p_coeffs[::2]))**2, label='$u_\\phi$')
        ax[0].plot(L[1::2], abs(np.asarray(t_coeffs[1::2]))**2, label='$u_\\theta$')
    else:
        ax[0].plot(L[1::2], abs(np.asarray(p_coeffs[1::2]))**2, label='$u_\\phi$')
        ax[0].plot(L[::2], abs(np.asarray(t_coeffs[::2]))**2, label='$u_\\theta$')

    if modetype[:-1]=='hp':
        ax[0].axhline(abs(p_coeffs[cut])**2, color='magenta', linestyle='--', label='cutoff')
    else:
        ax[0].axhline(abs(t_coeffs[cut])**2, color='magenta', linestyle='--', label='cutoff')
    ax[0].set_xlabel('$l$')
    ax[0].set_ylabel('$|C_l|^2$')
    ax[0].set_xticks(np.arange(0, 37, 4))
    ax[0].axvline(L[cut], color='b', linestyle='--', label='cutoff')
    ax[0].legend(fontsize=8)
    ax[0].tick_params(axis='both', which='major', labelsize=10)
    ax[0].minorticks_on()
    ax[0].grid(linestyle='--', linewidth=0.5)
    ax[0].set_ylim(bottom=0)

    ax[1].plot(lat[lat_val], up_ef[r_idx][lat_val].real, label='up real')
    ax[1].plot(lat[lat_val], up_ef[r_idx][lat_val].imag, label='up imag')
    up_sm = -np.polynomial.legendre.legval(np.cos(np.deg2rad(colat)), p_coeffs)
    ax[1].plot(lat[lat_val], up_sm[r_idx][lat_val].real, label='up smooth real')
    ax[1].plot(lat[lat_val], up_sm[r_idx][lat_val].imag, label='up smooth imag')
    ax[1].set_title('$u_\\phi$')
    ax[1].set_xlabel('Latitude (degrees)')
    ax[1].legend(fontsize=8)
    ax[1].set_xlim(-90, 90)
    ax[1].set_xticks(np.arange(-90, 91, 30))
    ax[1].tick_params(axis='both', which='major', labelsize=10)
    ax[1].minorticks_on()
    ax[1].grid(linestyle='--', linewidth=0.5)
    ax[1].axvline(data['crit_lat'], color='k', linestyle='--')#, label='critical latitude')

    ax[2].plot(lat[lat_val], ut_ef[r_idx][lat_val].real, label='ut real')
    ax[2].plot(lat[lat_val], ut_ef[r_idx][lat_val].imag, label='ut imag')
    ut_sm = -np.polynomial.legendre.legval(np.cos(np.deg2rad(colat)), t_coeffs)
    ax[2].plot(lat[lat_val], ut_sm[r_idx][lat_val].real, label='ut smooth real')
    ax[2].plot(lat[lat_val], ut_sm[r_idx][lat_val].imag, label='ut smooth imag')
    ax[2].set_title('$u_\\theta$')
    ax[2].set_xlabel('Latitude (degrees)')
    ax[2].legend(fontsize=8)
    ax[2].set_xlim(-90, 90)
    ax[2].set_xticks(np.arange(-90, 91, 30))
    ax[2].tick_params(axis='both', which='major', labelsize=10)
    ax[2].minorticks_on()
    ax[2].grid(linestyle='--', linewidth=0.5)
    ax[2].axvline(data['crit_lat'], color='k', linestyle='--')#, label='critical latitude')

    q_sm = 0.5*(ut_sm.real*up_sm.real+ut_sm.imag*up_sm.imag)[r_idx]
    q_sm_total += q_sm
    q_total += data['rs']
    ax[3].plot(lat[lat_val], data['rs'][lat_val], label='$Q_{\\theta\\phi,k}$')
    ax[3].plot(lat[lat_val], q_sm[lat_val], label='$Q_{\\theta\\phi,k}$ smooth')
    ax[3].set_title('Reynolds stress')
    ax[3].legend(fontsize=8)
    ax[3].set_xlabel('Latitude (degrees)')
    ax[3].set_xlim(-90, 90)
    ax[3].set_xticks(np.arange(-90, 91, 30))
    ax[3].tick_params(axis='both', which='major', labelsize=10)
    ax[3].minorticks_on()
    ax[3].grid(linestyle='--', linewidth=0.5)
    ax[3].axvline(data['crit_lat'], color='k', linestyle='--')#, label='critical latitude')
    plt.tight_layout()
    # plt.close('all')

    # up2d = get_eigenfunction_2d(up_ef, m, lon)
    # ut2d = get_eigenfunction_2d(ut_ef, m, lon)
    # LAT, LON = np.meshgrid(data['lat'], data['lon'], indexing='ij')

    # plt.figure()
    # plt.pcolormesh(LON, LAT, np.sqrt(up2d**2+ut2d**2), shading='auto')
    # plt.colorbar()
    # plt.title(f'{m} {modetype} {data["nu0"]:.3f} {data["gamma"]:.3f} {data["crit_lat"]:.1f}')
    # plt.xlabel('Longitude (degrees)')
    # plt.ylabel('Latitude (degrees)')
    # plt.show()

# %%
print(np.asarray(q_sm_total))
print(np.asarray(q_total))

# %%
for f in ['/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_1_hp-_-87.0.npz',
          '/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_2_hp+_-172.0.npz',
          '/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_3_lt+_-265.0.npz']:
    data = np.load(f)
    up_ef, ut_ef = data['up_ef'], data['ut_ef']
    up_ef2d = get_eigenfunction_2d(up_ef, int(f[53]), lon)
    ut_ef2d = get_eigenfunction_2d(ut_ef, int(f[53]), lon)
    lat, lon = data['lat'], data['lon']
    v_rms = (1/4*np.pi)**0.5 * np.sqrt(np.sum((up_ef2d**2 + ut_ef2d**2)[-1]*np.sin(np.deg2rad(90-lat))[:,None]))*np.deg2rad(2.5)
    print('m=',f[53],':',v_rms)

# %%
for f in ['/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_1_hp-_-87.0.npz']:
    data = np.load(f)
    lat, lon = data['lat'], data['lon']
    uv_ef, ud_ef = data['uv_ef'], data['ud_ef']
    up_ef, ut_ef = data['up_ef'], data['ut_ef']
    colat = 90 - lat
    lat_val = abs(lat)<=80
    lmmax = 36
    up_ef2d = get_eigenfunction_2d(up_ef, int(f[53]), lon)
    ut_ef2d = get_eigenfunction_2d(ut_ef, int(f[53]), lon)
    uv_ef2d = get_eigenfunction_2d(uv_ef, int(f[53]), lon)
    ud_ef2d = get_eigenfunction_2d(ud_ef, int(f[53]), lon)
    v_ef2d, d_ef2d = calculate_vort_and_div_shtns(up_ef2d[None], ut_ef2d[None], colat, lon, lmmax, lmmax)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    mesh = ax[0].pcolormesh(lon, lat[lat_val], v_ef2d[0,0,lat_val], shading='auto', cmap='RdBu_r')
    plt.colorbar(mesh, ax=ax[0])
    ax[0].set_title('Calculated')
    mesh = ax[1].pcolormesh(lon, lat[lat_val], uv_ef2d[0,lat_val], shading='auto', cmap='RdBu_r')
    plt.colorbar(mesh, ax=ax[1])
    ax[1].set_title('Extracted')
#     mesh = ax[2].pcolormesh(lon, lat[lat_val], v_ef2d[0,0,lat_val] - uv_ef2d[0,lat_val], shading='auto', cmap='RdBu_r')
#     plt.colorbar(mesh, ax=ax[2])
#     ax[2].set_title('Difference')
    ax[2].plot((1.414*np.sqrt(np.mean(abs(v_ef2d[0,0,lat_val])**2,axis=-1)))-(1.414*np.sqrt(np.mean(abs(uv_ef2d[0,lat_val])**2,axis=-1))), lat[lat_val], label='uv')

# %%
import matplotlib.pyplot as plt
import numpy as np
data = np.load('/scratch/seismo/mandowara/2025_06/others/hmi_rda_15_new_1_p-_-12.npz')
plt.plot(data['lat'], abs(data['up_ef'])[-1], label='up_ef')
plt.plot(data['lat'], abs(data['ut_ef'])[-1], label='ut_ef')

# %%
import matplotlib.pyplot as plt
import numpy as np

data = np.load('/scratch/seismo/mandowara/2025_06/test/hmi_rda_05_new_300_3_lt+_-265.0.npz')

up_ef = data['up_ef']
ut_ef = data['ut_ef']
rs = data['rs']
lon = data['lon']
lat = data['lat']
colat = 90 - lat
err_p = data['err_p']
err_t = data['err_t']
rs_err = data['rs_err']
crit_lat = data['crit_lat_surf']
up_all = data['up_all']
ut_all = data['ut_all']
rs_all = data['rs_all']

# %%
np.std(up_all, axis=0)

# %%
plt.plot(np.std(up_all[:,-1], axis=0), label='1')
plt.plot(np.std(up_all[:,-1].real, axis=0), label='2')
plt.plot(np.std(up_all[:,-1].imag, axis=0), label='3')
plt.legend()

# %%
import glob

ff = glob.glob('/scratch/seismo/mandowara/2025_06/*/hmi_rda_05_new_300_3_lt+_-265.0.npz')
for f in ff:
    data = np.load(f)
    try:
        err_p = data['err_p']
        err_t = data['err_t']
        rs_err = data['rs_err']
    except:
        pass

    plt.plot(lat, err_p[-1], label=f'{f.split("/")[-2]} up')
plt.legend()

# %%
for tt in np.array_split(data['t'], 4):
    print(tt, np.mean(tt))

# %%
up_sm = smooth_legendre_percentile(lat, up_ef, 0.95, '-', 37)
ut_sm = smooth_legendre_percentile(lat, ut_ef, 0.95, '-', 37)
err_p_all = np.std(up_all[:,-1], axis=0)/1.414
err_t_all = np.std(ut_all[:,-1], axis=0)/1.414
rs_err_all = np.std(rs_all, axis=0)
lat_val = abs(lat) <= 85

plt.figure(figsize=(7, 6))
# plt.plot(lat, up_ef[-1].real, label='up real', color='r')
# plt.plot(lat, up_ef[-1].imag, label='up imag', color='b')
# plt.fill_between(lat, up_ef[-1].real - err_p[-1], up_ef[-1].real + err_p[-1], color='r', alpha=0.3, edgecolor='none')
# plt.fill_between(lat, up_ef[-1].imag - err_p[-1], up_ef[-1].imag + err_p[-1], color='b', alpha=0.3, edgecolor='none')

plt.plot(lat[lat_val], up_sm.real[-1, lat_val], label='up smooth real', color='r')
plt.plot(lat[lat_val], up_sm.imag[-1, lat_val], label='up smooth imag', color='b')
plt.fill_between(lat, (up_sm.real - err_p)[-1], (up_sm.real + err_p)[-1], color='r', alpha=0.3, edgecolor='none')
plt.fill_between(lat, (up_sm.imag - err_p)[-1], (up_sm.imag + err_p)[-1], color='b', alpha=0.3, edgecolor='none')

# plt.plot(lat[lat_val], rs[lat_val], label='Reynolds stress', color='k')
# plt.fill_between(lat[lat_val], (rs - rs_err)[-1,lat_val], (rs + rs_err)[-1,lat_val], color='grey', alpha=0.5, edgecolor='none')
# plt.plot(lat[lat_val], up_sm.real[-1, lat_val], label='up smooth real', color='r')
# plt.plot(lat[lat_val], up_sm.imag[-1, lat_val], label='up smooth imag', color='b')
# plt.fill_between(lat[lat_val], (up_sm.real - err_p_all)[-1, lat_val], (up_sm.real + err_p_all)[-1, lat_val], color='r', alpha=0.3, edgecolor='none')
# plt.fill_between(lat[lat_val], (up_sm.imag - err_p_all)[-1, lat_val], (up_sm.imag + err_p_all)[-1, lat_val], color='b', alpha=0.3, edgecolor='none')
# plt.plot(lat[lat_val], rs[lat_val], label='Reynolds stress', color='k')
# plt.fill_between(lat[lat_val], (rs - rs_err_all)[lat_val], (rs + rs_err_all)[lat_val], color='grey', alpha=0.5, edgecolor='none')

plt.axhline(0, color='k', linestyle='-', linewidth=0.35)
plt.axvline(0, color='k', linestyle='-', linewidth=0.35)
plt.xlabel('Latitude')
plt.ylabel('$u_\\phi$ [m/s]')
plt.title('v_PHI Eigenfunction')
plt.legend()
