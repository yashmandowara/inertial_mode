# %%

import numpy as np
from inertial_mode import *
import matplotlib.pyplot as plt
from astropy.io import fits
import json, glob
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap

def bin_2d(v, lat, lat_val, freq, bin_f):
    # Bin v by 3 in latitude and bin_f in frequency
    lat = lat[lat_val]
    v = v[:, lat_val]
    n = len(lat)
    nf = len(freq)
    lat_bin = np.reshape(lat, (-1,3)).mean(axis=1)
    freq_bin = np.reshape(freq[:bin_f*(nf//bin_f)], (-1,bin_f)).mean(axis=1)

    v_bin_lat = np.zeros((v.shape[0], len(lat_bin)))
    for i in range(len(lat_bin)):
        v_bin_lat[:,i] = np.nanmean(v[:,3*i:3*i+3], axis=1)

    v_bin = np.zeros((len(freq_bin), len(lat_bin)))
    for i in range(len(freq_bin)):
        v_bin[i] = np.nanmean(v_bin_lat[bin_f*i:bin_f*(i+1)], axis=0)

    return v_bin, lat_bin, freq_bin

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

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
cmap = 'bwr'

# %%

r_idx     = -1
dataset   = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]

tA = [2011.3, 2015.3]
t_mask = (t>=tA[0]) & (t<=tA[1])
upa, uta, ta = up[t_mask], ut[t_mask], t[t_mask]
tQ = [2017.3, 2021.3]
t_mask = (t>=tQ[0]) & (t<=tQ[1])
upq, utq, tq = up[t_mask], ut[t_mask], t[t_mask]

up = expand_grid_all_lats(up, lat)[0]
ut = expand_grid_all_lats(ut, lat)[0]
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
dfreq = abs(freq[1] - freq[0])

upa = expand_grid_all_lats(upa, lat)[0]
uta = expand_grid_all_lats(uta, lat)[0]
nta, nra, nlata, nlona = upa.shape
u_factora = 2e-9 * dtt / (nta * nlona * nlona)
freqa = calculate_frequency(nta, dtt)
freqa_sh = np.fft.fftshift(freqa)
dfreqa = abs(freqa[1] - freqa[0])

upq = expand_grid_all_lats(upq, lat)[0]
utq, lat, colat = expand_grid_all_lats(utq, lat)
ntq, nrq, nlataq, nlonaq = upq.shape
u_factorq = 2e-9 * dtt / (ntq * nlonaq * nlonaq)
freqq = calculate_frequency(ntq, dtt)
freqq_sh = np.fft.fftshift(freqq)
dfreqq = abs(freqq[1] - freqq[0])

lat_val = abs(lat) <= 85

ac_type = 'old'
fup = calculate_fft_custom_window(up, 'none', ac_type)
fut = calculate_fft_custom_window(ut, 'none', ac_type)
rs = (fut * np.conjugate(fup)).real * u_factor
rs_sh = np.fft.fftshift(rs, axes=0)
fupa = calculate_fft_custom_window(upa, 'none', ac_type)
futa = calculate_fft_custom_window(uta, 'none', ac_type)
rsa = (futa * np.conjugate(fupa)).real * u_factora
rsa_sh = np.fft.fftshift(rsa, axes=0)
fupq = calculate_fft_custom_window(upq, 'none', ac_type)
futq = calculate_fft_custom_window(utq, 'none', ac_type)
rsq = (futq * np.conjugate(fupq)).real * u_factorq
rsq_sh = np.fft.fftshift(rsq, axes=0)

# ac_type = 'old'
# rs = calculate_fft_custom_window(up*ut, 'none', ac_type).real * u_factor
# rs_sh = np.fft.fftshift(rs, axes=0)
# rsa = calculate_fft_custom_window(upa*uta, 'none', ac_type).real * u_factora
# rsa_sh = np.fft.fftshift(rsa, axes=0)
# rsq = calculate_fft_custom_window(upq*utq, 'none', ac_type).real * u_factorq
# rsq_sh = np.fft.fftshift(rsq, axes=0)


# %% ## direct summation

fig, ax = plt.subplots(ncols=1, nrows=3, figsize=(4.5, 9.5), sharey=True, sharex=True)
ax = ax.ravel()
plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)

bina_f, binq_f, bin_f = 1, 1, 4
_vmax = 0.6
M_first = 1             ## 1, 5
M_last = nlon//2        ## 5, nlon//2

v = np.nansum(rs_sh[:,r_idx,:,M_first:M_last], axis=-1)
# mesh = ax[0].pcolormesh(freq_sh, lat, v.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)
v_bin = bin__1d(v, freq_sh, bin_f)[0]
freq_bin = bin__1d(v, freq_sh, bin_f)[1]
mesh = ax[0].pcolormesh(freq_bin, lat, v_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

va = np.nansum(rsa_sh[:,r_idx,:,M_first:M_last], axis=-1)
mesh = ax[1].pcolormesh(freqa_sh, lat, va.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

vq = np.nansum(rsq_sh[:,r_idx,:,M_first:M_last], axis=-1)
mesh = ax[2].pcolormesh(freqq_sh, lat, vq.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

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
cb.set_label(r'$\sum_{m=%d}^{%d} u_\theta^*u_\phi$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

fname = '/scratch/seismo/mandowara/2025_07/reynold_stress_direct_all_carr.pdf'
plt.savefig(fname, bbox_inches='tight')
plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)
# %% ## rescaling by m

from scipy.interpolate import RegularGridInterpolator as RGI

fig, ax = plt.subplots(ncols=1, nrows=3, figsize=(4.5, 9.5), sharey=True, sharex=True)
ax = ax.ravel()
plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)

bina_f, binq_f, bin_f = 1, 1, 4
_vmax = 0.6
M_first = 1             ## 1, 5
M_last = 3        ## 5, nlon//2

FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
FREQA_SH, LATA = np.meshgrid(freqa_sh, lat, indexing='ij')
FREQQ_SH, LATQ = np.meshgrid(freqq_sh, lat, indexing='ij')
v = 0.
va = 0.
vq = 0.
for m in range(M_first, M_last):
    trs = RGI((freq_sh/m, lat), rs_sh[:,r_idx,:,m], method='linear', bounds_error=False, fill_value=0.)
    v += trs((FREQ_SH, LAT))
    trsa = RGI((freqa_sh/m, lat), rsa_sh[:,r_idx,:,m], method='linear', bounds_error=False, fill_value=0.)
    va += trsa((FREQA_SH, LATA))
    trsq = RGI((freqq_sh/m, lat), rsq_sh[:,r_idx,:,m], method='linear', bounds_error=False, fill_value=0.)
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
cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

fname = '/scratch/seismo/mandowara/2025_07/reynold_stress_direct_all_carr_rs.pdf'
plt.savefig(fname, bbox_inches='tight')
plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)

# %%
