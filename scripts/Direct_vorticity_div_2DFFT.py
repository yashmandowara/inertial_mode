# %%
# plots for paper, import packages
# plot_new_test.ipynb
#### Same problems as Direct_RS_calculation_2DFFT.py
## for vorticity and div: change lines 113,114,292

import json
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator
from scipy.interpolate import interp1d
import matplotlib.ticker as mticker
from scipy.interpolate import RegularGridInterpolator as RGI

from inertial_mode import *

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

def interpolate_to_new_grid(arr, x, y, x_new, y_new):
    interpolator = RegularGridInterpolator((x, y), arr, bounds_error=False, fill_value=0)
    # Create meshgrid for evaluation points

    X_new, Y_new = np.meshgrid(x_new, y_new, indexing='ij')
    points = np.stack([X_new.ravel(), Y_new.ravel()], axis=-1)

    # Interpolate and reshape back to (len(x_new), len(y_new))
    arr_new = interpolator(points).reshape(len(x_new), len(y_new))
    return arr_new

def bin_1d(v1d, lat, lat_val):
    # Bin v1d by 3
    lat_bin = np.reshape(lat[lat_val], (-1,3)).mean(axis=1)
    v1d_binned = np.zeros_like(lat_bin)
    n = len(lat[lat_val])
    idx_eq = np.argmin(abs(lat[lat_val]))
    for i in range(len(v1d_binned)):
        v1d_binned[i] = np.nanmean(v1d[3*i:3*i+3])
    return v1d_binned, lat_bin

def bin__1d(v, freq, bin_f):
    # Bin v by bin_f in frequency
    nf = len(freq)
    freq_bin = np.reshape(freq[:bin_f*(nf//bin_f)], (-1,bin_f)).mean(axis=1)
    v_bin = np.zeros((len(freq_bin), v.shape[1]))
    for i in range(len(freq_bin)):
        v_bin[i] = np.nanmean(v[bin_f*i:bin_f*(i+1)], axis=0)
    return v_bin, freq_bin


# %%

with open('/scratch/seismo/mandowara/dwn/files_from_zc/activity-range.json') as f:
    act_range = json.load(f)
list(act_range['upper'])

r_idx       = -1
dataset     = 'hmi_rda_05_new_300'#'gong_rda_15_new'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
lmmax = 30
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)

fname = '/scratch/seismo/mandowara/2025_07/vort_m1-14_2D.pdf'

##### Uncomment as per requirement #####
##### for full time period
_t = f'${int(t.min())}-{int(t.max())}$'
##### for quiet period
tQ = [2017.3, 2021.3]
t_mask = (t>=tQ[0]) & (t<=tQ[1])
upq, utq, vortq, divq, tq = up[t_mask], ut[t_mask], vort[t_mask], div[t_mask], t[t_mask]
_tq = f'${int(tq.min())}-{int(tq.max())}$'
##### for active period
tA = [2011.3, 2015.3]
t_mask = (t>=tA[0]) & (t<=tA[1])
upa, uta, vorta, diva, ta = up[t_mask], ut[t_mask], vort[t_mask], div[t_mask], t[t_mask]
_ta = f'${int(ta.min())}-{int(ta.max())}$'

nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)
u_factora= 2e-9 * dtt / (ta.shape[0] * nlon * nlon)
u_factorq= 2e-9 * dtt / (tq.shape[0] * nlon * nlon)

# %%

fvort = calculate_fft_custom_window(vort, 'none', 'old')
fdiv = calculate_fft_custom_window(div, 'none', 'old')
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
fvort_sh = np.fft.fftshift(fvort, axes=0)
fdiv_sh = np.fft.fftshift(fdiv, axes=0)

fvorta = calculate_fft_custom_window(vorta, 'none', 'old')
fdiva = calculate_fft_custom_window(diva, 'none', 'old')
freqa = calculate_frequency(ta.shape[0], dtt)
freqa_sh = np.fft.fftshift(freqa)
fvorta_sh = np.fft.fftshift(fvorta, axes=0)
fdiva_sh = np.fft.fftshift(fdiva, axes=0)

fvortq = calculate_fft_custom_window(vortq, 'none', 'old')
fdivq = calculate_fft_custom_window(divq, 'none', 'old')
freqq = calculate_frequency(tq.shape[0], dtt)
freqq_sh = np.fft.fftshift(freqq)
fvortq_sh = np.fft.fftshift(fvortq, axes=0)
fdivq_sh = np.fft.fftshift(fdivq, axes=0)

pvort, pdiv = abs(fvort_sh)**2 * u_factor, abs(fdiv_sh)**2 * u_factor
dfreq = np.abs(freq_sh[1] - freq_sh[0])
pvorta, pdiva = abs(fvorta_sh)**2 * u_factora, abs(fdiva_sh)**2 * u_factora
dfreqa = np.abs(freqa_sh[1] - freqa_sh[0])
pvortq, pdivq = abs(fvortq_sh)**2 * u_factorq, abs(fdivq_sh)**2 * u_factorq
dfreqq = np.abs(freqq_sh[1] - freqq_sh[0])
# rs, rsa, rsq = pvort, pvorta, pvortq
# fname = '/scratch/seismo/mandowara/2025_07/vort_m1-14_2D.pdf'
rs, rsa, rsq = pdiv, pdiva, pdivq
fname = '/scratch/seismo/mandowara/2025_07/div_m1-14_2D.pdf'

# %%

fig, ax = plt.subplots(ncols=1, nrows=3, figsize=(4.5, 9.5), sharey=True, sharex=True)
ax = ax.ravel()
plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)
cmap = 'Greys'
bina_f, binq_f, bin_f = 1, 1, 4
_vmax = 1e-15
M_first = 1             ## 1, 5
M_last = nlon//2        ## 5, nlon//2

v = np.nansum(rs[:,r_idx,:,M_first:M_last], axis=-1)
mesh = ax[0].pcolormesh(freq_sh, lat, v.T, shading='auto', cmap=cmap, vmin=0, vmax=_vmax, rasterized=True)

va = np.nansum(rsa[:,r_idx,:,M_first:M_last], axis=-1)
mesh = ax[1].pcolormesh(freqa_sh, lat, va.T, shading='auto', cmap=cmap, vmin=0, vmax=_vmax, rasterized=True)

vq = np.nansum(rsq[:,r_idx,:,M_first:M_last], axis=-1)
mesh = ax[2].pcolormesh(freqq_sh, lat, vq.T, shading='auto', cmap=cmap, vmin=0, vmax=_vmax, rasterized=True)

period_labels = ['Full period\n$2010-2025$', f'Active Sun\n${tA[0]}-{tA[1]}$', f'Quiet Sun\n${tQ[0]}-{tQ[1]}$']
panel_letters  = ['(a)', '(b)', '(c)']
for i, a in enumerate(ax):
    # a.text(0.97, 0.96, period_labels[i], transform=a.transAxes, va='top', ha='right', fontsize=12, bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2))
    a.text(-0.2, 0.96, panel_letters[i], transform=a.transAxes, va='top', ha='left', fontweight='bold')
    a.set_ylabel(period_labels[i] + '\nLatitude')

# ax[1].set_ylabel('Latitude')
ax[0].set_xlim(-400, 100)
ax[0].set_yticks(np.arange(-90, 80, 30))
ax[0].set_ylim(-90, 90)
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[2].set_xlabel('Frequency [nHz]')

# axc = fig.add_axes([0.16, 0.03, 0.81, 0.022])
# plt.colorbar(mesh, cax=axc, label=r'$\sum_m Q_{\theta\phi}$ [m$^2$s$^{-2}$nHz$^{-1}$]', orientation='horizontal')
cb = fig.colorbar(mesh, ax=ax.tolist(), location='top', pad=0.02)
cb.set_label(r'$\sum_{m=%d}^{%d} \delta_h$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
# cb.ax.xaxis.set_ticks(np.arange(0, 0.7, 0.2))
# cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))


# %% ## rescaling by m

fig, ax = plt.subplots(ncols=1, nrows=3, figsize=(4.5, 9.5), sharey=True, sharex=True)
ax = ax.ravel()
plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)

bina_f, binq_f, bin_f = 1, 1, 4
_vmax = 1
M_first = 5             ## 1, 5
M_last = nlon//2        ## 5, nlon//2

FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
FREQA_SH, LATA = np.meshgrid(freqa_sh, lat, indexing='ij')
FREQQ_SH, LATQ = np.meshgrid(freqq_sh, lat, indexing='ij')
v = 0.
va = 0.
vq = 0.
for m in range(M_first, M_last):
    rs_bin = np.reshape(rs[:(nt//m)*m,r_idx,:,m], (nt//m, m, len(lat))).sum(axis=1)
    freq_bin = np.reshape(freq_sh[:(nt//m)*m]/m, (nt//m, m)).mean(axis=1)
    trs = RGI((freq_bin, lat), rs_bin, method='linear', bounds_error=False, fill_value=0.)
    v += trs((FREQ_SH, LAT))
    rsa_bin = np.reshape(rsa[:(nta//m)*m,r_idx,:,m], (nta//m, m, len(lat))).sum(axis=1)
    freqa_bin = np.reshape(freqa_sh[:(nta//m)*m]/m, (nta//m, m)).mean(axis=1)
    trsa = RGI((freqa_bin, lat), rsa_bin, method='linear', bounds_error=False, fill_value=0.)
    va += trsa((FREQA_SH, LATA))
    rsq_bin = np.reshape(rsq[:(ntq//m)*m,r_idx,:,m], (ntq//m, m, len(lat))).sum(axis=1)
    freqq_bin = np.reshape(freqq_sh[:(ntq//m)*m]/m, (ntq//m, m)).mean(axis=1)
    trsq = RGI((freqq_bin, lat), rsq_bin, method='linear', bounds_error=False, fill_value=0.)
    vq += trsq((FREQQ_SH, LATQ))


v_bin = bin__1d(v, freq_sh, bin_f)[0]
freq_bin = bin__1d(v, freq_sh, bin_f)[1]
mesh = ax[0].pcolormesh(freq_bin, lat, v_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

mesh = ax[1].pcolormesh(freqa_sh, lat, va.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

mesh = ax[2].pcolormesh(freqq_sh, lat, vq.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

period_labels = ['Full period\n$2010-2025$', f'Active Sun\n${tA[0]}-{tA[1]}$', f'Quiet Sun\n${tQ[0]}-{tQ[1]}$']
panel_letters  = ['(a)', '(b)', '(c)']
for i, a in enumerate(ax):
    a.text(-0.2, 0.96, panel_letters[i], transform=a.transAxes, va='top', ha='left', fontweight='bold')
    a.set_ylabel(period_labels[i] + '\nLatitude')

# ax[1].set_ylabel('Latitude')
ax[0].set_xlim(-400, 100)
ax[0].set_yticks(np.arange(-90, 80, 30))
ax[0].set_ylim(-90, 90)
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[2].set_xlabel('Frequency [nHz]')

cb = fig.colorbar(mesh, ax=ax.tolist(), location='top', pad=0.02)
cb.set_label(r'$\sum_{m=%d}^{%d} u_\theta^*u_\phi$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
# cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
