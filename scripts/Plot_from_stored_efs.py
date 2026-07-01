# %% ## packages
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

# %% ## read files
ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k*.npz')
ffiles = sorted(ffiles, key=os.path.getmtime)
# ffiles = ffiles[-5:] + ffiles[:-5] ##temporary fix to move last 5 files to top
print(ffiles[0], '\n', np.load(ffiles[0]).files)

# %% ## projections and colorbar limits
proj_n45 = ccrs.Orthographic(central_longitude=0, central_latitude=45)
# proj_n15 = ccrs.Orthographic(central_longitude=0, central_latitude=15)
proj_0 = ccrs.Orthographic(central_longitude=0, central_latitude=15)
proj_arr = [proj_n45]*5 + [proj_0]*11
_vm_arr = [10, 4, 4, 4] + [2] + [1]*3 + [2]*8
_rm_arr = [30, 7, 7, 7, 4, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7]


# %% [markdown]
# # EF plot start

# %% ### mode is sets of 4 figures:{f:ef1-4} .... so on

# xlim_ll = []
# xlim_ul = []

for I in np.arange(4):
    fig = plt.figure(figsize=(10, 11))
    gs = gridspec.GridSpec(8, 4, figure=fig, wspace=0.35, hspace=0.2, height_ratios=[1, 0.1, 1, 1, 0.08, 0.1, 1, 0.08])
    for i in np.arange(4*I, 4*I+4):
        axi = i - 4*I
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
        ax.text(0.02, 0.9, f'$m={m}$\n{modetype}', transform=ax.transAxes, ha='left', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='none', alpha=0))
        ax.set_xlabel('Frequency [nHz]', fontsize=12)
        ax.yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
        ax.minorticks_on()
        ax.tick_params(axis='both', which='both', top=False, bottom=True, left=True, right=False)
        ax.tick_params(axis='both', which='major', length=7)
        ax.tick_params(axis='both', which='minor', length=4)
        if axi==0:
            ax.set_ylabel('Power [m$^2$s$^{-2}$nHz$^{-1}$]', fontsize=12)
        if gamma < 10:
            ax.set_xlim(-300, 100)
        else:
            ax.set_xlim(-500, 50)
        if (i==2) or (i==3):
            ax.set_xlim(-450, 100)
        if i==4:
            ax.set_xlim(-550, 50)
        if i>=12:
            ax.set_xlim(-450, 150)
        ax.set_ylim(0, p[freq_fit].max()*1.1)

        ### labels
        # style4 = ax.axvline(np.nan, color='magenta', linestyle='--', linewidth=1)
        handles, labels = [style1, style2, style3], ['$P_j^\\pm$', 'Lorentzian fit', 'Frequency filter']
        if axi==0:
            fig.legend(handles, labels, loc='center', framealpha=1, borderpad=0, edgecolor='none', fontsize=12, ncols=4, bbox_to_anchor=(0.48, 0.90))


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
        plt.savefig(f'/scratch/seismo/mandowara/2025_07/EFs_k{4*I+1}-{4*I+4}.pdf', bbox_inches='tight')
        plt.close('all')

# %% [markdown]
# ## Eigenfunction plots done

# %% #### RRRRRRSSSSSSSS figure:{f:RS1D}

# t_act = [t[1*dttt], t[1*dttt+DT]]
# t_quiet = [t[7*dttt], t[7*dttt+DT]]

fig, ax = plt.subplots(4, 4, figsize=(12, 12), sharex=True)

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
    rsa = data['rs_sm_mavg'][2]#data['rsa']
    RSA.append(rsa)
    rsq = data['rs_sm_mavg'][7]#data['rsq']
    RSQ.append(rsq)
    RS_ERR.append(rs_err)
    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    crit_lat = data['crit_lat_surf']
    _cl_arr.append(crit_lat)
    ax[j].fill_between(lat[lat_val], (rs-rs_err)[lat_val], (rs+rs_err)[lat_val], color='grey', alpha=0.5, zorder=1, edgecolor='none')
    ax[j].plot(lat[lat_val], rsa[lat_val], 'r-', lw=1, alpha=0.7, zorder=2, label='Active Sun')
    ax[j].plot(lat[lat_val], rsq[lat_val], 'b-', lw=1, alpha=0.7, zorder=2, label='Quiet Sun')
    ax[j].plot(lat[lat_val], rs[lat_val], 'k-', lw=1.5, zorder=3, label='Full Period')
    # ax[j].grid(True, linestyle=':', alpha=0.35, lw=0.6)
    ax[j].set_xlim(0, 90)
    ax[j].set_xticks(np.arange(0, 91, 30))
    if j >= 12:
        ax[j].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
    _rm = 1.1 * np.nanmax(np.abs(np.concatenate((rs[lat_val], rsa[lat_val], rsq[lat_val]))))
    ax[j].set_ylim(-_rm, _rm)
    ax[j].minorticks_on()
    ax[j].tick_params(which='both', direction='out', labelsize=14)
    ax[j].tick_params(which='major', length=6)
    ax[j].tick_params(which='minor', length=3)
    ax[j].yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax[j].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

    ax[j].axvline(crit_lat, color='magenta', linestyle='--', lw=1, zorder=4)
    ax[j].axvline(-crit_lat, color='magenta', linestyle='--', lw=1, zorder=4)
    ax[j].axhline(0, color='k', linestyle='-', lw=0.5, zorder=4)

    if j % 4 == 0:
        ax[j].set_ylabel('$Q$ [m$^2$s$^{-2}$]', fontsize=14)
    if j <14:
        ax[j].text(0.02, 0.02, f'$m={m}$ {modetype}\n$\\nu_0={nu0:.1f}$ nHz', transform=ax[j].transAxes, ha='left', va='bottom', fontsize=14, bbox=dict(boxstyle='round', facecolor='white', edgecolor='none', alpha=1, pad=0), zorder=5)
    else:
        ax[j].text(0.98, 0.98, f'$m={m}$ {modetype}\n$\\nu_0={nu0:.1f}$ nHz', transform=ax[j].transAxes, ha='right', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='white', edgecolor='none', alpha=1, pad=0), zorder=5)
    if j >= 12:
        ax[j].set_xlabel('Latitude', fontsize=14)

# fig.supxlabel('Latitude', fontsize=14, y=0.02)

legend_handles = [
    plt.Line2D([0], [0], color='k', lw=1.5, label='Full Period'),
    plt.Line2D([0], [0], color='r', lw=1,   label='Active Sun'),
    plt.Line2D([0], [0], color='b', lw=1,   label='Quiet Sun'),
    plt.matplotlib.patches.Patch(facecolor='grey', alpha=0.5, edgecolor='none', label='Errorbar'),
    plt.Line2D([0], [0], color='magenta', ls='--', lw=1, label='Critical layer'),
]
fig.legend(handles=legend_handles, loc='lower center', ncols=5, bbox_to_anchor=(0.5, -0.01), framealpha=1, edgecolor='none', fontsize=13)
plt.tight_layout(rect=[0, 0.02, 1, 1])
if save_fig:
    fig.savefig('/scratch/seismo/mandowara/2025_07/RS_1D.pdf', bbox_inches='tight')
    plt.close('all')

# %% [markdown]
# # RS sum modes all

# %% #### label f:RSsum for the paper
RS=np.asarray(RS)
RSA=np.asarray(RSA)
RSQ=np.asarray(RSQ)

fig, ax = plt.subplots(2, 1, figsize=(5,8))

ax[0].plot(lat[lat_val], RS.sum(axis=0)[lat_val], 'k-', label='Full Period')
ax[0].plot(lat[lat_val], RSA.sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7, label='Active Sun')
ax[0].plot(lat[lat_val], RSQ.sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7, label='Quiet Sun')

ax[0].legend(framealpha=1, edgecolor='none')
# plt.grid(True, linestyle='--', alpha=0.5)
ax[0].set_xlim(-90, 90)
ax[0].set_xticks(np.arange(-90, 91, 45))
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[1].set_xlabel('Latitude', fontsize=14)
ax[0].set_ylabel('$Q^{\\rm modes}$ [m$^2$s$^{-2}$]', fontsize=14)
# ax[0].set_title('Reynolds stress of 16 modes', fontsize=14)
ax[0].axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax[0].axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax[0].plot([-45, 45, 45, -45, -45], [-4, -4, 4, 4, -4], color='grey', lw=1)


# Plot the same data in the inset
ax[1].plot(lat[lat_val], RS.sum(axis=0)[lat_val], 'k-', label='Full Period')
ax[1].plot(lat[lat_val], RSA.sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7, label='Active Sun')
ax[1].plot(lat[lat_val], RSQ.sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7, label='Quiet Sun')
ax[1].axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax[1].axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax[1].legend(framealpha=1, edgecolor='none', loc='lower right', bbox_to_anchor=(1.0, 0.0), borderpad=0, fontsize=12)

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
ax[1].set_ylabel('$Q^{\\rm modes}$ [m$^2$s$^{-2}$]', fontsize=14)

for a in ax:
    a.tick_params(which='both', direction='out', labelsize=14)
    a.tick_params(axis='both', which='major',  length=7)
    a.tick_params(which='minor', axis='both', length=4)


if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/RS_1D_sum.pdf', bbox_inches='tight')
    # plt.close('all')

# %% #### label f:RSsum (ER only) for the paper

fig, ax = plt.subplots(1, 1, figsize=(5,4))

ax.plot(lat[lat_val], RS[8:].sum(axis=0)[lat_val], 'k-', label='Full Period')
ax.plot(lat[lat_val], RSA[8:].sum(axis=0)[lat_val], 'r-', lw=1, alpha=0.7, label='Active Sun')
ax.plot(lat[lat_val], RSQ[8:].sum(axis=0)[lat_val], 'b-', lw=1, alpha=0.7, label='Quiet Sun')

ax.legend(framealpha=1, edgecolor='none', loc='lower right', borderpad=0)
# plt.grid(True, linestyle='--', alpha=0.5)
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 45))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax.set_xlabel('Latitude', fontsize=14)
ax.set_ylabel('$Q^{\\rm modes}$ [m$^2$s$^{-2}$]', fontsize=14)
ax.axvline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax.axhline(0, color='k', linestyle='--', lw=1, alpha=0.7)
ax.tick_params(which='both', direction='out', labelsize=14)
ax.tick_params(axis='both', which='major',  length=7)
ax.tick_params(which='minor', axis='both', length=4)
ax.text(0.02, 0.9, '$6 \\leq m \\leq 13$', transform=ax.transAxes, ha='left', va='top', fontsize=14, bbox=dict(boxstyle='round', facecolor='none', alpha=0))

if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/RS_1D_sum_ER.pdf', bbox_inches='tight')
    # plt.close('all')


# %%  ### for figure:{f:rs_allto}
# from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
# from matplotlib.patches import FancyBboxPatch
# RS=np.asarray(RS)
# RSA=np.asarray(RSA)
# RSQ=np.asarray(RSQ)

# _cl_arr = np.asarray(_cl_arr)
# # Define the colors at various points
# cmap_colors = [
#     (0, "#2222ffe4"),  # blue
#     (0.41, "#00ff00"),  # green
#     (0.5, '#ffffff'),  # white
#     (0.59, "#ffff00"),  # yellow
#     (1, "#fe2f2fde")  # red
# ]

# # Create the custom colormap
# cmap = LinearSegmentedColormap.from_list('custom_cmap', cmap_colors)
# # cmap='bwr'

# RS_vis = RS.copy()
# RSA_vis = RSA.copy()
# RSQ_vis = RSQ.copy()
# # Set small values to NaN for better visualization
# RS_vis[np.abs(RS_vis) < 1e-6] = np.nan
# RSA_vis[np.abs(RSA_vis) < 1e-6] = np.nan
# RSQ_vis[np.abs(RSQ_vis) < 1e-6] = np.nan
# _vm = 24

# fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 4), sharex=True, sharey=True)
# mesh = ax.pcolormesh(np.arange(len(RS))+1, lat[lat_val], np.asarray(RS_vis[:,lat_val]).T, cmap=cmap, rasterized=True, norm=SymLogNorm(linthresh=0.5, linscale=1, vmin=-_vm, vmax=_vm, base=10))
# ax.plot(np.arange(len(RS))+1, _cl_arr, color='magenta', linestyle='--', linewidth=1, label='Critical layer')
# ax.plot(np.arange(len(RS))+1, -_cl_arr, color='magenta', linestyle='--', linewidth=1)
# ax.axvline(5.5, color='k', linestyle='-', linewidth=1, alpha=0.7)
# ax.axvline(8.5, color='k', linestyle='--', linewidth=1, alpha=0.7)
# ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
# ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${int(x)}$'))
# ax.set_yticks(np.arange(-90, 91, 30))
# ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# ax.set_ylabel('Latitude')
# ax.set_xlabel('Index $k$')
# ax.legend(fontsize=10)
# ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
# ax.set_ylim(-90, 90)
# ax.set_xlim(0.5, 16.5)

# cb = fig.colorbar(mesh, ax=ax, label='$Q$ [m$^2$s$^{-2}$]')
# cb_ticks = [-_vm, -1,  0,  1,  _vm]
# cb.locator = mticker.FixedLocator(cb_ticks)
# cb.update_ticks()
# cb.set_ticklabels([str(tick) for tick in cb_ticks])
# cb.ax.yaxis.set_major_locator(mticker.FixedLocator(cb_ticks))
# cb.ax.yaxis.set_minor_locator(mticker.NullLocator())
# cb.ax.yaxis.set_major_formatter(mticker.FixedFormatter([f'$-{_vm}$', '$-1$', '$0$', '$1$', f'${_vm}$']))

# cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${int(x)}$'))


# def add_curly_brace(ax, xspan, y, text, height=0.3, width=0.2, text_offset=0.1, fontsize=11):
#     """Draw a curly brace above the plot between xspan (tuple), at height y."""
#     x0, x1 = xspan
#     xm = (x0 + x1) / 2
#     # Draw the curly brace using a FancyBboxPatch with 'round' boxstyle
#     brace = FancyBboxPatch((x0, y), x1 - x0, height, boxstyle="round,pad=0.2,rounding_size=0.15",
#                            linewidth=1.5, edgecolor='k', facecolor='k', mutation_aspect=0.2)
#     ax.add_patch(brace)
#     ax.text(xm, y + height + text_offset, text, ha='center', va='bottom', fontsize=fontsize)

# # Set y position above the plot (in data coordinates)
# y_brace = lat[lat_val].max() + 5

# add_curly_brace(ax, (0, 5.5), y_brace, 'HL'+'\n'+r'$1\leq m\leq 3$', height=5, width=0.2)
# add_curly_brace(ax, (5.5, 8.5), y_brace, 'ER'+'\n'+r'$3\leq m\leq 5$', height=5, width=0.2)
# add_curly_brace(ax, (8.5, 16), y_brace, 'ER'+'\n'+r'$6\leq m\leq 13$', height=5, width=0.2)

# plt.tight_layout()

# if save_fig:
#     plt.savefig('/scratch/seismo/mandowara/2025_07/RS_all_together.pdf', bbox_inches='tight')

# %%  ### for figure:{f:rs_allto} __v2
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import FancyBboxPatch
RS=np.asarray(RS)
RSA=np.asarray(RSA)
RSQ=np.asarray(RSQ)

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
_vm = 24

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


if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/RS_all_together.pdf', bbox_inches='tight')

# %% ##### figure:{f:legendre_coeffs} rs

plt.rcParams['xtick.top'] = False
plt.rcParams['ytick.right'] = False
fig, ax = plt.subplots(4, 4, figsize=(10, 10), sharex=True, sharey=True)
for i in range(4):
    ax[-1, i].set_xlabel(r'$\ell$')
    ax[ i, 0].set_ylabel(r'Normalized $|C_{j,\ell}|^2$')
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
    ax[j].plot(l_rs[1::2], abs(fl_rs[1::2])**2/np.max(abs(fl_rs[1::2])**2), 'r.-')
    ax[j].fill_between(l_rs[mask][1::2], 0, abs(fl_rs[mask][1::2])**2/np.max(abs(fl_rs[1::2])**2), color='k', alpha=0.3)
    ax[j].set_ylim(bottom=0)
    ax[j].set_xticks([0,10,20,30])
    ax[j].minorticks_on()
    ax[j].tick_params(which='major', length=7)
    ax[j].tick_params(which='minor', length=4)
    ax[j].set_title(f'$m={m}$ {modetype}'+'\n'+ f'$\\nu_0={np.round(nu0,1)}$ nHz', fontsize=14, pad=5)

plt.tight_layout()
if save_fig:
    plt.savefig('/scratch/seismo/mandowara/2025_07/Legendre_coeffs_rs.pdf', bbox_inches='tight')

plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
# %%

fig, ax = plt.subplots(4, 4, figsize=(12, 12), sharex=True, sharey=True)

ax = ax.ravel()
for j, f in enumerate(ffiles):
    data = np.load(f)
    m = data['m']
    up_sm = data['up_sm']
    ut_sm = data['ut_sm']
    modetype = data['modetype']
    upa = data['up_sm_mavg'][11]    #data['upa_sm']
    upq = data['up_sm_mavg'][6]     #data['upq_sm']
    uta = data['ut_sm_mavg'][11]    #data['uta_sm']
    utq = data['ut_sm_mavg'][6]     #data['utq_sm']

    lat = data['lat']
    lat_val = abs(lat)<=85
    nu0 = data['nu0']
    crit_lat = data['crit_lat_surf']

    # cora = (np.conjugate(uta) * upa).real/(np.nanmax(np.abs(uta)) * np.nanmax(np.abs(upa)))
    # corq = (np.conjugate(utq) * upq).real/(np.nanmax(np.abs(utq)) * np.nanmax(np.abs(upq)))
    # cor_full = (np.conjugate(ut_sm) * up_sm).real/(np.nanmax(np.abs(ut_sm)) * np.nanmax(np.abs(up_sm)))
    cora = (np.conjugate(uta) * upa).real/np.nanmax(np.abs(uta) * np.abs(upa))
    corq = (np.conjugate(utq) * upq).real/np.nanmax(np.abs(utq) * np.abs(upq))
    cor_full = (np.conjugate(ut_sm) * up_sm).real/np.nanmax(np.abs(ut_sm) * np.abs(up_sm))

    ax[j].plot(lat[lat_val], cora[lat_val], 'r-', lw=1, alpha=0.7, zorder=2, label='Active Sun')
    ax[j].plot(lat[lat_val], corq[lat_val], 'b-', lw=1, alpha=0.7, zorder=2, label='Quiet Sun')
    ax[j].plot(lat[lat_val], cor_full[-1,lat_val], 'k-', lw=1.5, zorder=3, label='Full Period')
    ax[j].set_xlim(0, 90)
    ax[j].set_xticks(np.arange(0, 91, 30))
    ax[j].minorticks_on()
    ax[j].tick_params(which='both', direction='out', labelsize=14)
    ax[j].tick_params(which='major', length=6)
    ax[j].tick_params(which='minor', length=3)
    ax[j].yaxis.set_major_locator(MaxTwoDecimalAutoLocator())
    ax[j].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
    ax[j].axvline(crit_lat, color='magenta', linestyle='--', lw=1, zorder=4)
    ax[j].axvline(-crit_lat, color='magenta', linestyle='--', lw=1, zorder=4)
    ax[j].axhline(0, color='k', linestyle='-', lw=0.5, zorder=4)
    ax[j].set_title(f'$m={m}$ {modetype}\n$\\nu_0={nu0:.1f}$ nHz', fontsize=14, pad=5)
    if j % 4 == 0:
        ax[j].set_ylabel('$Q$ [m$^2$s$^{-2}$]', fontsize=14)
    if j >= 12:
        ax[j].set_xlabel('Latitude', fontsize=14)
        ax[j].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))

# fig.supxlabel('Latitude', fontsize=14, y=0.02)

legend_handles = [
    plt.Line2D([0], [0], color='k', lw=1.5, label='Full Period'),
    plt.Line2D([0], [0], color='r', lw=1,   label='Active Sun'),
    plt.Line2D([0], [0], color='b', lw=1,   label='Quiet Sun'),
    plt.matplotlib.patches.Patch(facecolor='grey', alpha=0.5, edgecolor='none', label='Errorbar'),
    plt.Line2D([0], [0], color='magenta', ls='--', lw=1, label='Critical layer'),
]
fig.legend(handles=legend_handles, loc='lower center', ncols=5, bbox_to_anchor=(0.5, -0.01), framealpha=1, edgecolor='none', fontsize=13)
plt.tight_layout(rect=[0, 0.02, 1, 1])
if save_fig:
    fig.savefig('/scratch/seismo/mandowara/2025_07/vel_correlations.pdf', bbox_inches='tight')
    plt.close('all')

# %%
