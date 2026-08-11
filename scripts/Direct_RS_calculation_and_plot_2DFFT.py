# %%

import numpy as np
from inertial_mode import *
import matplotlib.pyplot as plt
from astropy.io import fits
import json, glob
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import CubicSpline
from scipy.interpolate import RegularGridInterpolator as RGI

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

tA = [2021.3, 2025.3]#[2011, 2013]
t_mask = (t>=tA[0]) & (t<=tA[1])
upa, uta, ta = up[t_mask], ut[t_mask], t[t_mask]
tQ = [2016.3, 2020.3]#[2017, 2019]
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

# %%

infile = '/data/seismo/zhichao/codes/proj_drot/dwnld-globalhs/output/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits'
hdus = fits.open(infile)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx]))
time_arr = np.array(hdus['time'].data)
time_arr_list = np.array([int(item[0][:4].decode('utf-8')) for item in time_arr])
om = np.nanmean(hdus['rot_nHz'].data, axis=0)
filt_om_t = (time_arr_list >= tA[0]) & (time_arr_list <= tA[1])
oma = np.nanmean(hdus['rot_nHz'].data[filt_om_t], axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
filt_om_t = (time_arr_list >= tQ[0]) & (time_arr_list <= tQ[1])
omq = np.nanmean(hdus['rot_nHz'].data[filt_om_t], axis=0)


# %% ## direct summation

# fig, ax = plt.subplots(ncols=1, nrows=3, figsize=(4.5, 9.5), sharey=True, sharex=True)
# ax = ax.ravel()
# plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)

# bina_f, binq_f, bin_f = 1, 1, 4
# _vmax = 0.6
# M_first = 1             ## 1, 5
# M_last = nlon//2        ## 5, nlon//2

# v = np.nansum(rs_sh[:,r_idx,:,M_first:M_last], axis=-1)
# # mesh = ax[0].pcolormesh(freq_sh, lat, v.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)
# v_bin = bin__1d(v, freq_sh, bin_f)[0]
# freq_bin = bin__1d(v, freq_sh, bin_f)[1]
# mesh = ax[0].pcolormesh(freq_bin, lat, v_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

# va = np.nansum(rsa_sh[:,r_idx,:,M_first:M_last], axis=-1)
# mesh = ax[1].pcolormesh(freqa_sh, lat, va.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

# vq = np.nansum(rsq_sh[:,r_idx,:,M_first:M_last], axis=-1)
# mesh = ax[2].pcolormesh(freqq_sh, lat, vq.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

# period_labels = ['Full period\n$2010-2025$', f'Active Sun\n${tA[0]}-{tA[1]}$', f'Quiet Sun\n${tQ[0]}-{tQ[1]}$']
# panel_letters  = ['(a)', '(b)', '(c)']
# for i, a in enumerate(ax):
#     # a.text(0.97, 0.96, period_labels[i], transform=a.transAxes, va='top', ha='right', fontsize=12, bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=2))
#     a.text(-0.2, 0.96, panel_letters[i], transform=a.transAxes, va='top', ha='left', fontweight='bold')
#     a.set_ylabel(period_labels[i] + '\nLatitude')

# # ax[1].set_ylabel('Latitude')
# ax[0].set_xlim(-400, 100)
# ax[0].set_yticks(np.arange(-90, 80, 30))
# ax[0].set_ylim(-90, 90)
# ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
# ax[2].set_xlabel('Frequency [nHz]')

# # axc = fig.add_axes([0.16, 0.03, 0.81, 0.022])
# # plt.colorbar(mesh, cax=axc, label=r'$\sum_m Q_{\theta\phi}$ [m$^2$s$^{-2}$nHz$^{-1}$]', orientation='horizontal')
# cb = fig.colorbar(mesh, ax=ax.tolist(), location='top', pad=0.02)
# cb.set_label(r'$\sum_{m=%d}^{%d} u_\theta^*u_\phi$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
# cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
# cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

# fname = '/scratch/seismo/mandowara/2025_07/reynold_stress_direct_all_carr.pdf'
# # plt.savefig(fname, bbox_inches='tight')
# # plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)
# %% ## rescaling by m

# fig, ax = plt.subplots(ncols=1, nrows=3, figsize=(4.5, 9.5), sharey=True, sharex=True)
# ax = ax.ravel()
# plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)

# bina_f, binq_f, bin_f = 1, 1, 4
# _vmax = 1
# M_first = 5             ## 1, 5
# M_last = nlon//2        ## 5, nlon//2

# FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
# FREQA_SH, LATA = np.meshgrid(freqa_sh, lat, indexing='ij')
# FREQQ_SH, LATQ = np.meshgrid(freqq_sh, lat, indexing='ij')
# v = 0.
# va = 0.
# vq = 0.
# for m in range(M_first, M_last):
#     rs_bin = np.reshape(rs_sh[:(nt//m)*m,r_idx,:,m], (nt//m, m, len(lat))).sum(axis=1)
#     freq_bin = np.reshape(freq_sh[:(nt//m)*m]/m, (nt//m, m)).mean(axis=1)
#     trs = RGI((freq_bin, lat), rs_bin, method='linear', bounds_error=False, fill_value=0.)
#     v += trs((FREQ_SH, LAT))
#     rsa_bin = np.reshape(rsa_sh[:(nta//m)*m,r_idx,:,m], (nta//m, m, len(lat))).sum(axis=1)
#     freqa_bin = np.reshape(freqa_sh[:(nta//m)*m]/m, (nta//m, m)).mean(axis=1)
#     trsa = RGI((freqa_bin, lat), rsa_bin, method='linear', bounds_error=False, fill_value=0.)
#     va += trsa((FREQA_SH, LATA))
#     rsq_bin = np.reshape(rsq_sh[:(ntq//m)*m,r_idx,:,m], (ntq//m, m, len(lat))).sum(axis=1)
#     freqq_bin = np.reshape(freqq_sh[:(ntq//m)*m]/m, (ntq//m, m)).mean(axis=1)
#     trsq = RGI((freqq_bin, lat), rsq_bin, method='linear', bounds_error=False, fill_value=0.)
#     vq += trsq((FREQQ_SH, LATQ))


# v_bin = bin__1d(v, freq_sh, bin_f)[0]
# freq_bin = bin__1d(v, freq_sh, bin_f)[1]
# mesh = ax[0].pcolormesh(freq_bin, lat, v_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

# mesh = ax[1].pcolormesh(freqa_sh, lat, va.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

# mesh = ax[2].pcolormesh(freqq_sh, lat, vq.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

# period_labels = ['Full period\n$2010-2025$', f'Active Sun\n${tA[0]}-{tA[1]}$', f'Quiet Sun\n${tQ[0]}-{tQ[1]}$']
# panel_letters  = ['(a)', '(b)', '(c)']
# for i, a in enumerate(ax):
#     a.text(-0.2, 0.96, panel_letters[i], transform=a.transAxes, va='top', ha='left', fontweight='bold')
#     a.set_ylabel(period_labels[i] + '\nLatitude')

# # ax[1].set_ylabel('Latitude')
# ax[0].set_xlim(-400, 100)
# ax[0].set_yticks(np.arange(-90, 80, 30))
# ax[0].set_ylim(-90, 90)
# ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
# ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
# ax[2].set_xlabel('Frequency [nHz]')

# cb = fig.colorbar(mesh, ax=ax.tolist(), location='top', pad=0.02)
# cb.set_label(r'$\sum_{m=%d}^{%d} u_\theta^*u_\phi$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
# # cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
# cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

# fname = '/scratch/seismo/mandowara/2025_07/reynold_stress_direct_all_carr_rs.pdf'
# # plt.savefig(fname, bbox_inches='tight')
# # plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)

# %% ## Interpolate the Differential rotation
latMesh_DR = np.concatenate((latMesh, -latMesh))
dr_sort = np.argsort(latMesh_DR)
latMesh_DR = latMesh_DR[dr_sort]
ind_rm = np.where(latMesh_DR == 0.0)[0][0]
latMesh_DR = np.delete(latMesh_DR, ind_rm)  # remove the zero latitude point to avoid duplication

DR_index = np.concatenate((om[r_index, :], om[r_index, :]))[dr_sort]
DR_index = np.delete(DR_index, ind_rm)  # remove the zero latitude point to avoid duplication
DR_intp_index = CubicSpline(latMesh_DR, DR_index, extrapolate=False)
DR_index_lat = DR_intp_index(lat)
DRa_index = np.concatenate((oma[r_index, :], oma[r_index, :]))[dr_sort]
DRa_index = np.delete(DRa_index, ind_rm)  # remove the zero latitude point to avoid duplication
DRa_intp_index = CubicSpline(latMesh_DR, DRa_index, extrapolate=False)
DRa_index_lat = DRa_intp_index(lat)
DRq_index = np.concatenate((omq[r_index, :], omq[r_index, :]))[dr_sort]
DRq_index = np.delete(DRq_index, ind_rm)  # remove the zero latitude point to avoid duplication
DRq_intp_index = CubicSpline(latMesh_DR, DRq_index, extrapolate=False)
DRq_index_lat = DRq_intp_index(lat)

# %% ## Plot the masked and rescaled RS in F-domain

# for m in np.arange(2,3):
#     _vmax = 1/m
#     rs_bin = np.reshape(rs_sh[:(nt//m)*m,r_idx,:,m][:,lat_val][::-1], (nt//m, m, len(lat[lat_val]))).sum(axis=1)
#     freq_bin = np.reshape(freq_sh[:(nt//m)*m]/m, (nt//m, m)).mean(axis=1)[::-1]
#     trs = CubicSpline(freq_bin, rs_bin, extrapolate=False, axis=0)
#     v = np.zeros((len(freq_sh), len(lat)))
#     v[:, lat_val] = trs(freq_sh)

#     fig = plt.figure(figsize=(13, 4))
#     gs = fig.add_gridspec(1, 4, width_ratios=[3, 3, 3, 0.5], wspace=0.3)
#     ax = [fig.add_subplot(gs[0, 0])]
#     ax += [fig.add_subplot(gs[0, i], sharey=ax[0]) for i in range(1, 3)]
#     ax_right = fig.add_subplot(gs[0, 3], sharey=ax[0])

#     mesh = ax[0].pcolormesh(freq_sh, lat, rs_sh[:, r_idx, :, m].T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax)
#     ax[0].plot(m*(DR_index_lat-456), lat, 'k--', lw=1.5)
#     ax[0].plot((m-1)*(DR_index_lat-456) - 424, lat, 'b--', lw=1.5)
#     ax[0].plot((m+1)*(DR_index_lat-456) + 424, lat, 'm--', lw=1.5)
#     ax[0].set_title('Original')

#     # v_bin = bin__1d(v, freq_sh, bin_f)[0]
#     # freq_bin = bin__1d(v, freq_sh, bin_f)[1]
#     mesh = ax[1].pcolormesh(freq_sh, lat, v.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)
#     ax[1].plot(m*(DR_index_lat-456)/m, lat, 'k--', lw=1.5)
#     ax[1].plot(((m-1)*(DR_index_lat-456) - 424)/m, lat, 'b--', lw=1.5)
#     ax[1].plot(((m+1)*(DR_index_lat-456) + 424)/m, lat, 'm--', lw=1.5)
#     ax[1].set_title('Rescaled by m')

#     ### mask = (FREQ_SH>(m-0.5)*(DR_index_lat-31.7)[None]) & (FREQ_SH<(m+0.5)*(DR_index_lat-31.7)[None])
#     lower_limit = (m*(DR_index_lat-456)/m + ((m-1)*(DR_index_lat-456) - 424)/m)/2
#     upper_limit = (m*(DR_index_lat-456)/m + ((m+1)*(DR_index_lat-456) + 424)/m)/2
#     mask = (FREQ_SH>lower_limit[None]) & (FREQ_SH<upper_limit[None])
#     v_masked = v.copy()
#     v_masked[~mask] = 0.
#     ax[2].pcolormesh(freq_sh, lat, v_masked.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)
#     ax[2].plot(m*(DR_index_lat-456)/m, lat, 'k--', lw=1.5)
#     ax[2].set_title('Masked')

#     ax[0].set_xlim(-300*m, 300*m)
#     ax[0].set_yticks(np.arange(-90, 80, 30))
#     ax[0].set_ylim(-90, 90)
#     ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
#     ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
#     ax[1].set_xlim(-300, 300)
#     ax[1].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
#     ax[2].set_xlim(-300, 300)
#     ax[2].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

#     ax[0].set_ylabel('Latitude')
#     ax[0].set_xlabel('Frequency [nHz]')
#     ax[1].set_xlabel('Frequency [nHz]')
#     ax[2].set_xlabel('Frequency [nHz]')

#     fig.colorbar(mesh, ax = ax, location='right', label=r'$ u_\theta(\theta,%d,\nu)^*u_\phi(\theta,%d,\nu)$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(m,m))

# %% ## Plot total masked and rescaled RS in F-domain, across all m


colors = [(0, "#FF0000"),
          (0.2, "#1A76DFCF"),
          (0.5, '#FFFFFF'),
          (0.8, '#35B779'),
          (1, '#FDE725')]
cmap_2 = LinearSegmentedColormap.from_list('diverging', colors)

lat_plot = lat_val # abs(lat) < 84.
FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
FREQA_SH, LATA = np.meshgrid(freqa_sh, lat, indexing='ij')
FREQQ_SH, LATQ = np.meshgrid(freqq_sh, lat, indexing='ij')
v_tot = 0.
va_tot = 0.
vq_tot = 0.
_vmax = 1.4

M_first = 1
M_last = nlon//2      ## 3, nlon//2

for m in np.arange(M_first, M_last):

    rs_bin = np.reshape(rs_sh[:(nt//m)*m,r_idx,:,m][:,lat_val][::-1], (nt//m, m, len(lat[lat_val]))).sum(axis=1)
    freq_bin = np.reshape(freq_sh[:(nt//m)*m]/m, (nt//m, m)).mean(axis=1)[::-1]
    trs = CubicSpline(freq_bin, rs_bin, extrapolate=False, axis=0)
    v = np.zeros((len(freq_sh), len(lat)))
    v[:, lat_val] = trs(freq_sh)

    lower_limit = (m*(DR_index_lat-456)/m + ((m-1)*(DR_index_lat-456) - 424)/m)/2
    upper_limit = (m*(DR_index_lat-456)/m + ((m+1)*(DR_index_lat-456) + 424)/m)/2
    mask = (FREQ_SH>lower_limit[None]) & (FREQ_SH<upper_limit[None])
    v_masked = v.copy()
    v_masked[~mask] = 0.
    v_tot += v_masked

    rsa_bin = np.reshape(rsa_sh[:(nta//m)*m,r_idx,:,m][:,lat_val][::-1], (nta//m, m, len(lat[lat_val]))).sum(axis=1)
    freqa_bin = np.reshape(freqa_sh[:(nta//m)*m]/m, (nta//m, m)).mean(axis=1)[::-1]
    trsa = CubicSpline(freqa_bin, rsa_bin, extrapolate=False, axis=0)
    va = np.zeros((len(freqa_sh), len(lat)))
    va[:, lat_val] = trsa(freqa_sh)

    lower_limit = (m*(DRa_index_lat-456)/m + ((m-1)*(DRa_index_lat-456) - 424)/m)/2
    upper_limit = (m*(DRa_index_lat-456)/m + ((m+1)*(DRa_index_lat-456) + 424)/m)/2
    mask = (FREQA_SH>lower_limit[None]) & (FREQA_SH<upper_limit[None])
    va_masked = va.copy()
    va_masked[~mask] = 0.
    va_tot += va_masked

    rsq_bin = np.reshape(rsq_sh[:(ntq//m)*m,r_idx,:,m][:,lat_val][::-1], (ntq//m, m, len(lat[lat_val]))).sum(axis=1)
    freqq_bin = np.reshape(freqq_sh[:(ntq//m)*m]/m, (ntq//m, m)).mean(axis=1)[::-1]
    trsq = CubicSpline(freqq_bin, rsq_bin, extrapolate=False, axis=0)
    vq = np.zeros((len(freqq_sh), len(lat)))
    vq[:, lat_val] = trsq(freqq_sh)

    lower_limit = (m*(DRq_index_lat-456)/m + ((m-1)*(DRq_index_lat-456) - 424)/m)/2
    upper_limit = (m*(DRq_index_lat-456)/m + ((m+1)*(DRq_index_lat-456) + 424)/m)/2
    mask = (FREQQ_SH>lower_limit[None]) & (FREQQ_SH<upper_limit[None])
    vq_masked = vq.copy()
    vq_masked[~mask] = 0.
    vq_tot += vq_masked


fig = plt.figure(figsize=(6, 9.5))
gs = fig.add_gridspec(ncols=2, nrows=4, width_ratios=[3, 1.5], height_ratios=[0.1, 1, 1, 1], wspace=0.3)
cax = fig.add_subplot(gs[0, 0])
ax = [fig.add_subplot(gs[1, 0])]
ax += [fig.add_subplot(gs[i, 0], sharey=ax[0], sharex=ax[0]) for i in range(2, 4)]
# ax_right = [fig.add_subplot(gs[1, 1], sharey=ax[0])]
# ax_right += [fig.add_subplot(gs[i, 1], sharey=ax[0], sharex=ax_right[0]) for i in range(2, 4)]

plt.subplots_adjust(hspace=0.05, top=0.97, bottom=0.10, left=0.16, right=0.97)

bin_f = 4
v_bin = bin__1d(v_tot, freq_sh, bin_f)[0]
freq_bin = bin__1d(v_tot, freq_sh, bin_f)[1]
mesh = ax[0].pcolormesh(freq_bin, lat[lat_plot], v_bin[:, lat_plot].T, shading='auto', cmap=cmap_2, vmin=-_vmax, vmax=_vmax, rasterized=True)
ax[0].plot(m*(DR_index_lat-456)/m, lat, 'k--', lw=1.5)
ax[0].plot([-88.6]*2, [-90, 90], 'k-', lw=1)#, alpha=0.5)

mesh = ax[1].pcolormesh(freqa_sh, lat[lat_plot], va_tot[:, lat_plot].T, shading='auto', cmap=cmap_2, vmin=-_vmax, vmax=_vmax, rasterized=True)
ax[1].plot(m*(DRa_index_lat-456)/m, lat, 'k--', lw=1.5)
ax[1].plot([-88.6]*2, [-90, 90], 'k-', lw=1)#, alpha=0.5)

mesh = ax[2].pcolormesh(freqq_sh, lat[lat_plot], vq_tot[:, lat_plot].T, shading='auto', cmap=cmap_2, vmin=-_vmax, vmax=_vmax, rasterized=True)
ax[2].plot(m*(DRq_index_lat-456)/m, lat, 'k--', lw=1.5)
ax[2].plot([-88.6]*2, [-90, 90], 'k-', lw=1)#, alpha=0.5)

period_labels = ['Full period\n$2010-2025$', f'Active Sun\n${int(tA[0])}-{int(tA[1])}$', f'Quiet Sun\n${int(tQ[0])}-{int(tQ[1])}$']
panel_letters  = ['(a)', '(b)', '(c)']
for i, a in enumerate(ax):
    a.text(-0.2, 0.96, panel_letters[i], transform=a.transAxes, va='top', ha='left', fontweight='bold')
    a.text(1.05, 0.5, period_labels[i], transform=a.transAxes, va='center', ha='left')
    a.set_ylabel('Latitude')

# ax[1].set_ylabel('Latitude')
ax[0].set_xlim(-300, 150)
ax[0].set_xticks(np.arange(-300, 151, 100))
ax[0].tick_params(labelbottom=False)
ax[1].tick_params(labelbottom=False)
ax[0].set_yticks(np.arange(-90, 80, 30))
ax[0].set_ylim(-90, 90)
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[2].set_xlabel('Frequency, $\\nu$ [nHz]')

cb = plt.colorbar(mesh, cax=cax, location='top', pad=0.02)
# cb.set_label(r'$\sum_{m=%d}^{%d} u_\theta(\lambda,m,\nu)^*u_\phi(\lambda,m,\nu)$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
cb.set_label(r'$Q^\mathrm{Carr}(\theta, \nu)$ [m$^2$s$^{-2}$nHz$^{-1}$]', labelpad=14)
# cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

# dfreq_bin = abs(freq_bin[1] - freq_bin[0])
# dfreqa = abs(freqa_sh[1] - freqa_sh[0])
# dfreqq = abs(freqq_sh[1] - freqq_sh[0])

# ax_right[0].plot(np.nansum(v_bin, axis=0) * dfreq_bin, lat, 'k-', lw=1.5)
# ax_right[1].plot(np.nansum(va_tot, axis=0) * dfreqa, lat, 'k-', lw=1.5)
# ax_right[2].plot(np.nansum(vq_tot, axis=0) * dfreqq, lat, 'k-', lw=1.5)
# ax_right[0].set_xlim(-100, 100)
# ax_right[0].tick_params(labelbottom=False)
# ax_right[1].tick_params(labelbottom=False)

fname = '/scratch/seismo/mandowara/2025_07/figc2.pdf'
plt.savefig(fname, bbox_inches='tight')
plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)
# %% ## Plot total masked and rescaled RS in F-domain, across all m;; Full time only

lat_plot = lat_val # abs(lat) < 84.
FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
v_tot = 0.
_vmax = 1.2

M_first = 1
M_last = nlon//2      ## 3, nlon//2

for m in np.arange(M_first, M_last):

    rs_bin = np.reshape(rs_sh[:(nt//m)*m,r_idx,:,m][:,lat_val][::-1], (nt//m, m, len(lat[lat_val]))).sum(axis=1)
    freq_bin = np.reshape(freq_sh[:(nt//m)*m]/m, (nt//m, m)).mean(axis=1)[::-1]
    trs = CubicSpline(freq_bin, rs_bin, extrapolate=False, axis=0)
    v = np.zeros((len(freq_sh), len(lat)))
    v[:, lat_val] = trs(freq_sh)

    lower_limit = (m*(DR_index_lat-456)/m + ((m-1)*(DR_index_lat-456) - 424)/m)/2
    upper_limit = (m*(DR_index_lat-456)/m + ((m+1)*(DR_index_lat-456) + 424)/m)/2
    mask = (FREQ_SH>lower_limit[None]) & (FREQ_SH<upper_limit[None])
    v_masked = v.copy()
    v_masked[~mask] = 0.
    v_tot += v_masked

fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5, 4))

bin_f = 4
v_bin = bin__1d(v_tot, freq_sh, bin_f)[0]
freq_bin = bin__1d(v_tot, freq_sh, bin_f)[1]
mesh = ax.pcolormesh(freq_bin, lat[lat_plot], v_bin[:, lat_plot].T, shading='auto', cmap=cmap_2, vmin=-_vmax, vmax=_vmax, rasterized=True)
ax.plot(m*(DR_index_lat-456)/m, lat, 'k--', lw=1.5)
ax.plot([-88.6]*2, [-90, 90], 'k-', lw=1)#, alpha=0.5)


ax.set_ylabel('Latitude')
ax.set_xlim(-300, 150)
ax.set_xticks(np.arange(-300, 151, 100))
ax.set_yticks(np.arange(-90, 80, 30))
ax.set_ylim(-90, 90)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax.set_xlabel('Frequency, $\\nu$ [nHz]')

cb = plt.colorbar(mesh, ax=ax, location='right', pad=0.02)
cb.set_label(r'$Q^\mathrm{Carr}(\theta, \nu)$ [m$^2$s$^{-2}$nHz$^{-1}$]', labelpad=14)
cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))

fname = '/scratch/seismo/mandowara/2025_07/fig12.pdf'
plt.savefig(fname, bbox_inches='tight')
plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)
# %% ## Plot Qmasked for one m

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

lat_plot = lat_val # abs(lat) < 84.
FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
FREQA_SH, LATA = np.meshgrid(freqa_sh, lat, indexing='ij')
FREQQ_SH, LATQ = np.meshgrid(freqq_sh, lat, indexing='ij')
v_tot = 0.
va_tot = 0.
vq_tot = 0.
_vmax = 0.4

m = 2
# rs_bin = np.reshape(rs_sh[:(nt//m)*m,r_idx,:,m][:,lat_val][::-1], (nt//m, m, len(lat[lat_val]))).sum(axis=1)
# freq_bin = np.reshape(freq_sh[:(nt//m)*m]/m, (nt//m, m)).mean(axis=1)[::-1]
# trs = CubicSpline(freq_bin, rs_bin, extrapolate=False, axis=0)
# v = np.zeros((len(freq_sh), len(lat)))
# v[:, lat_val] = trs(freq_sh)

rot_m = m*(DR_index_lat-456)
rot_mu = ((m+1)*(DR_index_lat-456) + 424)
rot_md = ((m-1)*(DR_index_lat-456) - 424)


lower_limit = (rot_m + rot_md)/2
upper_limit = (rot_m + rot_mu)/2
mask = (FREQ_SH>lower_limit[None]) & (FREQ_SH<upper_limit[None])

v_tot = rs_sh[:,r_idx,:,m]


fig, ax = plt.subplots(figsize=(8,4))
bin_f = 4
v_bin = bin__1d(v_tot, freq_sh, bin_f)[0]
freq_bin = bin__1d(v_tot, freq_sh, bin_f)[1]
mesh = ax.pcolormesh(freq_bin, lat[lat_plot], v_bin[:, lat_plot].T, shading='auto', cmap=cmap_custom, vmin=-_vmax, vmax=_vmax, rasterized=True)
ax.plot(rot_m, lat, 'k-', lw=1.5)
ax.plot(rot_mu, lat, 'k--', lw=1.5)
ax.plot(rot_md, lat, 'k--', lw=1.5)

ax.plot(lower_limit, lat, 'r-', lw=1.5)
ax.plot(upper_limit, lat, 'r-', lw=1.5)
# ax.annotate('Masked region', xy=(np.mean([lower_limit[0], upper_limit[0]]), 60), xytext=(np.mean([lower_limit[0], upper_limit[0]]), 70), arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5), fontsize=12, ha='center')



ax.set_ylabel('Latitude')
ax.set_xlim(-300*m, 300*m)
ax.set_xticks(np.arange(-300*m, 301*m, 100*m))
ax.set_yticks(np.arange(-90, 91, 30))
ax.set_ylim(-90, 90)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax.set_xlabel('Frequency, $\\nu$ [nHz]')

ax.annotate('', xy=(np.mean([lower_limit[0], upper_limit[0]]), 95), xytext=(np.mean([lower_limit[0], upper_limit[0]]), 105),arrowprops=dict(arrowstyle='-[, widthB=2.6, lengthB=0.5', lw=1.5, color='r'), annotation_clip=False)
ax.text(np.mean([lower_limit[0], upper_limit[0]]), 110, r'$Q^\mathrm{masked}(\theta, m, \nu)$', fontsize=15, ha='center', color='r')

lat30 = np.argmin(np.abs(lat - 30))
ax.annotate('Leakage\nfrom $m=1$', xy=(rot_mu[lat30], 30), xytext=(350, 60),arrowprops=dict(arrowstyle='->', lw=1.5, color='k'), annotation_clip=False)
ax.annotate('Leakage\nfrom $m=3$', xy=(rot_md[lat30], 30), xytext=(350, 99),arrowprops=dict(arrowstyle='->', lw=1.5, color='k'), annotation_clip=False)

ax.annotate(r'$m(\Omega-\Omega_\mathrm{Carr})/2\pi$', xy=(rot_m[lat30], -30), xytext=(200, -75),arrowprops=dict(arrowstyle='->', lw=1.5, color='k'), annotation_clip=False)

# ax.annotate('Leakage of\n$m=1$ HL+ mode', xy=(-500, 75), xytext=(350, 99),arrowprops=dict(arrowstyle='->', lw=1, color='k'), annotation_clip=False)

cb = plt.colorbar(mesh, ax=ax, pad=0.02)
# cb.set_label(r'$\sum_{m=%d}^{%d} u_\theta(\lambda,m,\nu)^*u_\phi(\lambda,m,\nu)$ [m$^2$s$^{-2}$nHz$^{-1}$]'%(M_first, M_last-1), labelpad=14)
cb.set_label(r'$Q(\theta, m, \nu)$ [m$^2$s$^{-2}$nHz$^{-1}$]', labelpad=14)
# cb.ax.xaxis.set_ticks(np.arange(-0.6, 0.7, 0.2))
cb.ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))


fname = f'/scratch/seismo/mandowara/2025_07/figc1.pdf'
plt.savefig(fname, bbox_inches='tight')
plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)
# %%
