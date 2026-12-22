# %%

#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from inertial_mode.config import DWN_DATA_FOLDER, FIG_DIR, SFF_DIR, ensure_dir
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats, read_flowmaps)
from inertial_mode.plotting_helpers import (math_ticklabel0,
                                            mathdegree_ticklabel)
import glob, os
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as mticker

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

cmap_colors = [
    (0, '#0000ff'),  # blue
    # (0.2, '#ffff00'),  # yellow
    (0.48, "#0af0f0"),  # green
    (0.5, '#ffffff'),  # white
    (0.52, "#ebef0c"),  # yellow
    # (0.8, '#00ffff'),  # cyan
    (1, '#ff0000')  # red
]

# Create the custom colormap
cmap = LinearSegmentedColormap.from_list('custom_cmap', cmap_colors)
# cmap='bwr'

def imshow1(ax, img, h):
    ny, nx = img.shape
    [xl,xh], [yl,yh] = WCS(h).wcs_pix2world([0.5, nx+0.5], [0.5, ny+0.5], 1)
    im = ax.imshow(img, origin='lower', interpolation='nearest', aspect='auto',
              clim=clim, cmap='gray', extent=[xl, xh, yl, yh])
    print (yl, yh, xl, xh)
    # ax.tick_params(axis='y', which='minor', left=False, right=False)
    # yticks = [-90,-60,-45,-30,-15,0,15,30,45,60,90]
    # ax.set_yticks(np.sin(np.deg2rad(yticks)))
    # ax.set_yticklabels(['$%g\\degree$' % (v) for v in yticks])
    # ax.set_ylim(-1,1)
    # ax.set_ylabel('Latitude')
    # ax.set_title(title)
    # l, b, w, h = ax.get_position().bounds
    # cax = fig.add_axes([l+1.03*w, b, 0.02*w, h])
    # fig.colorbar(im, cax=cax, ticks=MaxNLocator(nbins=2, symmetric=True))
    # cax.set_title('$B_r$ [G]', fontsize='medium')

clim = (-10,10)

infile = f'{DWN_DATA_FOLDER}/Br_reduced.fits'
hdus = fits.open(infile)

cdelt1_orig = 27.2753/3600
cdelt1_bin = 27.2753/36

# imshow1(axs[1], hdus['rebin'].data, hdus['rebin'].header,
#         f"Rebin $B_r$ (hmi.b_synoptic) from {cdelt1_orig:.4f} to {cdelt1_bin:.4f} day/pix\n($0.1\\degree\\rightarrow10\\degree$/pix in Carrington longitude)")

Br_syn = np.asarray(hdus['daily-sampling'].data)

x = np.linspace(2010.39, 2024.8, hdus['daily-sampling'].data.shape[1])
y = np.rad2deg(np.arcsin(np.linspace(-1, 1, hdus['daily-sampling'].data.shape[0])))
# axs[2].pcolormesh(x, y, Br_syn, rasterized=True, cmap='jet', shading='auto', vmax=10, vmin=-10)
# plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(G)')

# %%

r_idx     = -1
dataset   = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]

up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)
window = np.isfinite(up)

ac_type = 'old'
fup = calculate_fft_custom_window(up, 'none', ac_type)
fut = calculate_fft_custom_window(ut, 'none', ac_type)
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
dfreq = abs(freq[1] - freq[0])

ffiles = glob.glob(f'{SFF_DIR}/hmi_rda_05_new_300*.npz')
ffiles = sorted(ffiles, key=os.path.getmtime)
print(ffiles[0], '\n', np.load(ffiles[0]).files)

fup_filtered = np.zeros_like(fup)
fut_filtered = np.zeros_like(fut)
for f in ffiles:
    data = np.load(f)
    m = int(f.split('_')[-3])
    # if m >=3:
    #     break
    nu0 = data['nu0']
    filtr = data['filtr']
    maskp = (freq>=nu0-filtr) & (freq<=nu0+filtr)
    maskm = (freq>=-nu0-filtr) & (freq<=-nu0+filtr)
    fup_filtered[maskp,:,:,m] = fup[maskp,:,:,m]
    fup_filtered[maskm,:,:,-m] = fup[maskm,:,:,-m]
    fut_filtered[maskp,:,:,m] = fut[maskp,:,:,m]
    fut_filtered[maskm,:,:,-m] = fut[maskm,:,:,-m]
    break

# %%
up_filtr = np.fft.ifftn(fup_filtered, axes=(0, -1)).real
ut_filtr = np.fft.ifftn(fut_filtered, axes=(0, -1)).real

# %%
up_filtered = up_filtr * window
ut_filtered = ut_filtr * window

# %%

plt.pcolormesh(t, lat, np.nanmean(up_filtered * ut_filtered, axis=(1,-1)).T, cmap=cmap, shading='auto', vmin=-40,vmax=40, rasterized=True)
plt.colorbar(label='(m$^2$/s$^2$)')
plt.gca().set_yticks(np.arange(-90, 91, 30))
plt.ylim(-70,70)
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))


# %%

pup = up_filtered**2
put = ut_filtered**2
pu = pup + put

plt.pcolormesh(t, lat, np.nanmean(pu, axis=(1,-1)).T, cmap='Greys', shading='auto', vmin=0,vmax=200, rasterized=True)
plt.colorbar(label='(m$^2$/s$^2$)')


# %%

RS_svd = 0
power_svd = 0
for f in ffiles:
    data = np.load(f)
    m = int(f.split('_')[-3])
    efp_arr = data['efp_arr']
    eft_arr = data['eft_arr']
    RS_svd += 0.5*(efp_arr.real * eft_arr.real + efp_arr.imag * eft_arr.imag)
    power_svd += (abs(efp_arr)**2 + abs(eft_arr)**2)

# %%

bin_factor = 192 # use 192 for 72 days -- bins else 1
RS_plot = np.nanmean(np.reshape(RS_svd[:(nt//bin_factor)*bin_factor,r_idx], (nt//bin_factor, bin_factor, nlat)), axis=(1))
power_plot = np.nanmean(np.reshape(power_svd[:(nt//bin_factor)*bin_factor,r_idx], (nt//bin_factor, bin_factor, nlat)), axis=(1))
t_plot = np.mean(np.reshape(t[:(nt//bin_factor)*bin_factor], (nt//bin_factor, bin_factor)), axis=1)


# %%

fig, axs = plt.subplots(3, 1, figsize=(4, 8), sharey=True, sharex=True)
axs[0].pcolormesh(t_plot, lat, RS_plot.T, cmap='bwr', shading='auto', vmin=-80,vmax=80, rasterized=True)
axs[0].set_title('(a) Reynolds Stress')
# axs[0].set_xlabel('Time (years)')
axs[0].set_ylabel('Latitude')
cbar0 = plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical')
cbar0.set_label('(m$^2$/s$^2$)', fontsize=10)
cbar0.ax.tick_params(labelsize=9)

axs[1].pcolormesh(t_plot, lat, power_plot.T, cmap='Greys', shading='auto', vmin=0,vmax=500, rasterized=True)
axs[1].set_title('(b) Mode Power')
# axs[1].set_xlabel('Time (years)')
axs[1].set_ylabel('Latitude')
cbar1 = plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical')
cbar1.set_label('(m$^2$/s$^2$)', fontsize=10)
cbar1.ax.tick_params(labelsize=9)

axs[2].pcolormesh(x, y, Br_syn, rasterized=True, cmap='jet', shading='auto', vmax=10, vmin=-10)
axs[2].set_title('(c) $B_r$ Synoptic Map')
axs[2].set_xlabel('Time (years)')
axs[2].set_ylabel('Latitude')
cbar = plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical')
cbar.set_label('(G)', fontsize=10)
cbar.ax.tick_params(labelsize=9)

axs[2].set_yticks(np.arange(-90, 91, 30))
axs[2].set_ylim(-75,75)

axs[2].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[2].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.tight_layout()
fig.savefig(f'{FIG_DIR}/modepower&RS_fromSVD_vs_Br.pdf', bbox_inches='tight')
plt.show()

# %%

fig, axs = plt.subplots(3, 1, figsize=(4, 8), sharey=True, sharex=True)
axs[0].pcolormesh(t_plot, lat, RS_plot.T, cmap='bwr', shading='auto', vmin=-80,vmax=80, rasterized=True)
axs[0].set_title('(a) Reynolds Stress')
# axs[0].set_xlabel('Time (years)')
axs[0].set_ylabel('Latitude')
cbar0 = plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical')
cbar0.set_label('(m$^2$/s$^2$)', fontsize=10)
cbar0.ax.tick_params(labelsize=9)

axs[1].pcolormesh(t_plot, lat, power_plot.T, cmap='Greys', shading='auto', vmin=0,vmax=500, rasterized=True)
axs[1].set_title('(b) Mode Power')
# axs[1].set_xlabel('Time (years)')
axs[1].set_ylabel('Latitude')
cbar1 = plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical')
cbar1.set_label('(m$^2$/s$^2$)', fontsize=10)
cbar1.ax.tick_params(labelsize=9)

axs[2].pcolormesh(x, y, 0.5*(Br_syn-Br_syn[::-1]), rasterized=True, cmap='jet', shading='auto', vmax=10, vmin=-10)
axs[2].set_title('(c) $B_r$ Synoptic Map')
axs[2].set_xlabel('Time (years)')
axs[2].set_ylabel('Latitude')
cbar = plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical')
cbar.set_label('(G)', fontsize=10)
cbar.ax.tick_params(labelsize=9)

axs[2].set_yticks(np.arange(-90, 91, 30))
axs[2].set_ylim(-75,75)

axs[2].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[2].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.tight_layout()
fig.savefig(f'{FIG_DIR}/modepower&RS_fromSVD_vs_Br_antisym.pdf', bbox_inches='tight')
plt.show()

# %%
