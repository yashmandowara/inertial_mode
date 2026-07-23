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

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
# plt.rcParams['figure.dpi'] = 20
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
cmap = 'bwr'

# %%
fig, ax = plt.subplots(ncols=2, nrows=3, figsize=(11.5, 15), sharey=True, sharex='col')
ax = ax.ravel()
plt.subplots_adjust(wspace=0.1, hspace=0.1)

r_idx     = -1
dataset   = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
lon_stony = np.load('/scratch/seismo/mandowara/HMIRDA05/metadata.npz')['loncm']

up = fits.getdata('/scratch/seismo/mandowara/HMIRDA05/BBux_stony_intp.fits')
ut = -fits.getdata('/scratch/seismo/mandowara/HMIRDA05/BBuy_stony_intp.fits')
# lon_mask = abs(lon_stony) <= 30.
# up, ut, lon_stony = up[...,lon_mask], ut[...,lon_mask], lon_stony[lon_mask]

up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]

tA = [2021.3, 2025.3]#[2012, 2015]
tQ = [2016.3, 2020.3]#[2017, 2020]
t_mask = (t>=tA[0]) & (t<=tA[1])
upa, uta, ta = up[t_mask], ut[t_mask], t[t_mask]
t_mask = (t>=tQ[0]) & (t<=tQ[1])
upq, utq, tq = up[t_mask], ut[t_mask], t[t_mask]

up = expand_grid_all_lats(up, lat)[0]
ut = expand_grid_all_lats(ut, lat)[0]
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 *dtt/nt
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
dfreq = abs(freq[1] - freq[0])

upa = expand_grid_all_lats(upa, lat)[0]
uta = expand_grid_all_lats(uta, lat)[0]
nta, nra, nlata, nlona = upa.shape
u_factora = 2e-9 *dtt/nta
freqa = calculate_frequency(nta, dtt)
freqa_sh = np.fft.fftshift(freqa)
dfreqa = abs(freqa[1] - freqa[0])

upq = expand_grid_all_lats(upq, lat)[0]
utq, lat, colat = expand_grid_all_lats(utq, lat)
ntq, nrq, nlataq, nlonaq = upq.shape
u_factorq = 2e-9 *dtt/ntq
freqq = calculate_frequency(ntq, dtt)
freqq_sh = np.fft.fftshift(freqq)
dfreqq = abs(freqq[1] - freqq[0])

with open('/scratch/seismo/mandowara/dwn/files_from_zc/activity-range.json') as f:
    act_range = json.load(f)
list(act_range['upper'])

infile = '/data/seismo/zhichao/codes/proj_drot/dwnld-globalhs/output/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits'
hdus = fits.open(infile)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx]))
time_arr = np.array(hdus['time'].data)
time_arr_list = np.array([int(item[0][:4].decode('utf-8')) for item in time_arr])
om = np.nanmean(hdus['rot_nHz'].data, axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
filt_om_t = (time_arr_list >= tA[0]) & (time_arr_list <= tA[1])
oma = np.nanmean(hdus['rot_nHz'].data[filt_om_t], axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
filt_om_t = (time_arr_list >= tQ[0]) & (time_arr_list <= tQ[1])
omq = np.nanmean(hdus['rot_nHz'].data[filt_om_t], axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
# print(om.shape, theta.shape, r_dr.shape, r_index)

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

fup = fft_omega(up, 'none')
fut = fft_omega(ut, 'none')
rs = (fut * np.conjugate(fup)).real * u_factor
rs_sh = np.fft.fftshift(rs, axes=0)
rs_sh = rs_sh[freq_sh>=0]
rs = rs[freq>=0]
freq = freq[freq>=0]
freq_sh = freq_sh[freq_sh>=0]
fupa = fft_omega(upa, 'none')
futa = fft_omega(uta, 'none')
rsa = (futa * np.conjugate(fupa)).real * u_factora
rsa_sh = np.fft.fftshift(rsa, axes=0)
rsa_sh = rsa_sh[freqa_sh>=0]
rsa = rsa[freqa>=0]
freqa = freqa[freqa>=0]
freqa_sh = freqa_sh[freqa_sh>=0]
fupq = fft_omega(upq, 'none')
futq = fft_omega(utq, 'none')
rsq = (futq * np.conjugate(fupq)).real * u_factorq
rsq_sh = np.fft.fftshift(rsq, axes=0)
rsq_sh = rsq_sh[freqq_sh>=0]
rsq = rsq[freqq>=0]
freqq = freqq[freqq>=0]
freqq_sh = freqq_sh[freqq_sh>=0]

ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
RS, RSA, RSQ = 0, 0, 0
freq_finalfilt = np.zeros_like(freq_sh, dtype=bool)
freqa_finalfilt = np.zeros_like(freqa_sh, dtype=bool)
freqq_finalfilt = np.zeros_like(freqq_sh, dtype=bool)
for f in ffiles:
    data = np.load(f)
    m = data['m']
    nu0 = data['nu0']
    gamma = data['gamma']
    rs_mavg = data['rs_sm_mavg']
    RSA += rs_mavg[11]  # data['rsa']
    RSQ += rs_mavg[6]   # data['rsq']
    RS += data['rs']
    freq_filter = (freq_sh >= nu0-2*gamma + m*424.4) & (freq_sh <= nu0+2*gamma + m*424.4)
    freq_finalfilt |= freq_filter
    freq_filter = (freqa_sh >= nu0-2*gamma + m*424.4) & (freqa_sh <= nu0+2*gamma + m*424.4)
    freqa_finalfilt |= freq_filter
    freq_filter = (freqq_sh >= nu0-2*gamma + m*424.4) & (freqq_sh <= nu0+2*gamma + m*424.4)
    freqq_finalfilt |= freq_filter

v_filt = np.nanmean(rs_sh[:,r_idx,:,:], axis=-1)
v_filt[~freq_finalfilt] = np.nan
v_filt_dir = np.nansum(v_filt, axis=0) * dfreq
va_filt = np.nanmean(rsa_sh[:,r_idx,:,:], axis=-1)
va_filt[~freqa_finalfilt] = np.nan
va_filt_dir = np.nansum(va_filt, axis=0) * dfreqa
vq_filt = np.nanmean(rsq_sh[:,r_idx,:,:], axis=-1)
vq_filt[~freqq_finalfilt] = np.nan
vq_filt_dir = np.nansum(vq_filt, axis=0) * dfreqq
lat_val = abs(lat) <= 85

bina_f, binq_f, bin_f = 3, 3, 15
_vmax = 0.1
v = np.nanmean(rs_sh[:,r_idx,:,:], axis=-1)
v_bin, lat_bin, freq_bin = bin_2d(v, lat, lat_val, freq_sh, bin_f)
mesh = ax[4].pcolormesh(freq_bin, lat_bin, v_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)
va = np.nanmean(rsa_sh[:,r_idx,:,:], axis=-1)
va_bin, lat_bin, freq_bin = bin_2d(va, lat, lat_val, freqa_sh, bina_f)
mesh = ax[0].pcolormesh(freq_bin, lat_bin, va_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)
vq = np.nanmean(rsq_sh[:,r_idx,:,:], axis=-1)
vq_bin, lat_bin, freq_bin = bin_2d(vq, lat, lat_val, freqq_sh, binq_f)
mesh = ax[2].pcolormesh(freq_bin, lat_bin, vq_bin.T, shading='auto', cmap=cmap, vmin=-_vmax, vmax=_vmax, rasterized=True)

ax[0].set_xlim(0,2000)
ax[0].set_yticks(np.arange(-90, 91, 30))
ax[0].set_ylim(-90, 90)
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

for m in range(14):
    ax[0].plot(m*(DR_index_lat-31.7), lat, c='k', ls='--', alpha=0.7)
    ax[2].plot(m*(DRa_index_lat-31.7), lat, c='k', ls='--', alpha=0.7)
    ax[4].plot(m*(DRq_index_lat-31.7), lat, c='k', ls='--', alpha=0.7)

ax[1].axvline(0, color='k', linestyle='-')
ax[1].axhline(0, color='k', linestyle='-')
ax[1].plot(RSA[lat_val], lat[lat_val], 'c-', label='Sum of modes', lw=3, alpha=0.7)
freq_filt = (freqa>=0)
v1d = np.nansum(np.nanmean(rsa[freq_filt, -1][:,lat_val] * dfreqa, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[1].plot(v1d_binned, lat_bin, 'b-', label='All frequencies')
freq_filt = (freqa>20) & (freqa<6000)
v1d = np.nansum(np.nanmean(rsa[freq_filt, -1][:,lat_val] * dfreqa, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[1].plot(v1d_binned, lat_bin, 'g-', label='$20-6000$ nHz')
freq_filt = (freqa>290) & (freqa<380)
v1d = np.nansum(np.nanmean(rsa[freq_filt, -1][:,lat_val] * dfreqa, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[1].plot(v1d_binned, lat_bin, 'r-', label='$290-380$ nHz')
v_filt_dir_binned, lat_bin = bin_1d(va_filt_dir[lat_val], lat, lat_val)
ax[1].plot(v_filt_dir_binned, lat_bin, 'm-', label='Direct filtered')

ax[3].axvline(0, color='k', linestyle='-')
ax[3].axhline(0, color='k', linestyle='-')
ax[3].plot(RSQ[lat_val], lat[lat_val], 'c-', label='Sum of modes', lw=3, alpha=0.7)
freq_filt = (freqq>=0)
v1d = np.nansum(np.nanmean(rsq[freq_filt, -1][:,lat_val] * dfreqq, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[3].plot(v1d_binned, lat_bin, 'b-', label='All frequencies')
freq_filt = (freqq>20) & (freqq<6000)
v1d = np.nansum(np.nanmean(rsq[freq_filt, -1][:,lat_val] * dfreqq, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[3].plot(v1d_binned, lat_bin, 'g-', label='$20-6000$ nHz')
freq_filt = (freqq>290) & (freqq<380)
v1d = np.nansum(np.nanmean(rsq[freq_filt, -1][:,lat_val] * dfreqq, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[3].plot(v1d_binned, lat_bin, 'r-', label='$290-380$ nHz')
v_filt_dir_binned, lat_bin = bin_1d(vq_filt_dir[lat_val], lat, lat_val)
ax[3].plot(v_filt_dir_binned, lat_bin, 'm-', label='Direct filtered')

ax[5].axvline(0, color='k', linestyle='-')
ax[5].axhline(0, color='k', linestyle='-')
ax[5].plot(RS[lat_val], lat[lat_val], 'c-', label='Sum of modes', lw=3, alpha=0.7)
freq_filt = (freq>=20)
v1d = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[5].plot(v1d_binned, lat_bin, 'b-', label='All frequencies')
freq_filt = (freq>20) & (freq<6000)
v1d = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[5].plot(v1d_binned, lat_bin, 'g-', label='$20-6000$ nHz')
freq_filt = (freq>290) & (freq<380)
v1d = np.nansum(np.nanmean(rs[freq_filt, -1][:,lat_val] * dfreq, axis=-1), axis=0)
v1d_binned, lat_bin = bin_1d(v1d, lat, lat_val)
ax[5].plot(v1d_binned, lat_bin, 'r-', label='$290-380$ nHz')
v_filt_dir_binned, lat_bin = bin_1d(v_filt_dir[lat_val], lat, lat_val)
ax[5].plot(v_filt_dir_binned, lat_bin, 'm-', label='Direct filtered')

ax[0].set_ylabel(f'Active Sun, ${int(tA[0])}-{int(tA[1])}$'+'\n'+'Latitude')
ax[0].set_title('Reynolds stress, $Q_{\\oplus}$')
ax[1].set_title('Reynolds stress (m$^2$s$^{-2}$)')
ax[2].set_ylabel(f'Quiet Sun, ${int(tQ[0])}-{int(tQ[1])}$'+'\n'+'Latitude')
ax[4].set_ylabel('$2010-2025$'+'\n'+'Latitude')
ax[4].set_xlabel('Frequency [nHz]')

axc = fig.add_axes([0.13, 0.05, 0.37, 0.02])
plt.colorbar(mesh, cax=axc, label='m$^2$s$^{-2}$nHz$^{-1}$', orientation='horizontal', pad=0.1)
ax[5].legend(fontsize=13, bbox_to_anchor=(1.03, -0.07), ncols=2)

ax[5].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[1].grid()
ax[3].grid()
ax[5].grid()
ax[5].set_xlim(-70, 70)
fname = '/scratch/seismo/mandowara/2025_07/reynold_stress_direct_all.pdf'
plt.savefig(fname, bbox_inches='tight')
plt.savefig(fname[:-3]+'png', bbox_inches='tight', dpi=300)

# %%
# plt.plot(lat,np.sum(v, axis=0)*dfreq)
# plt.plot(lat_bin,np.sum(v_bin, axis=0)*dfreq*bin_f)
# print(np.round(np.nanmax(v_bin[:,abs(lat_bin)>45][freq_bin>100]), 2), np.round(np.nanmax(v[:,abs(lat)>45][freq>100]), 2), np.round(np.nanmax(v_bin[:,abs(lat_bin)<=45][freq_bin>100]), 2), np.round(np.nanmax(v[:,abs(lat)<=45][freq>100]), 2))
# ### AS --> 0.16 0.47 0.06 0.15
# ### QS --> 0.51 1.08 0.02 0.08
# ### TT --> 0.29 3.05 0.02 0.2
