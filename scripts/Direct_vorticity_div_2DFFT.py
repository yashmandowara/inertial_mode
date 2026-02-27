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
t_sq, t_eq = 2018, 2021
t_mask = (t>=t_sq) & (t<=t_eq)
upq, utq, vortq, divq, tq = up[t_mask], ut[t_mask], vort[t_mask], div[t_mask], t[t_mask]
_tq = f'${int(tq.min())}-{int(tq.max())}$'
##### for active period
t_sa, t_ea = 2012, 2015
t_mask = (t>=t_sa) & (t<=t_ea)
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
rs, rsa, rsq = pvort, pvorta, pvortq
fname = '/scratch/seismo/mandowara/2025_07/vort_m1-14_2D.pdf'
# rs, rsa, rsq = pdiv, pdiva, pdivq
# fname = '/scratch/seismo/mandowara/2025_07/div_m1-14_2D.pdf'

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
filt_om_t = (time_arr_list >= 2012) & (time_arr_list <= 2015)
oma = np.nanmean(hdus['rot_nHz'].data[filt_om_t], axis=0)
filt_om_t = (time_arr_list >= 2017) & (time_arr_list <= 2020)
omq = np.nanmean(hdus['rot_nHz'].data[filt_om_t], axis=0)

# %%

freq_focus = freq_filter(freq_sh, [-300, 100])
freq_focusa = freq_filter(freqa_sh, [-300, 100])
freq_focusq = freq_filter(freqq_sh, [-300, 100])
# rs_sym = pvort

RS_M_FF, RSA_M_FF, RSQ_M_FF = 0, 0, 0
# fig,ax = plt.subplots(ncols=2,nrows=7,figsize=(8, 20), sharey=True)
# ax = ax.ravel()
for m in range(1, 15):
    j = m-1
    _vm = 1
    # norm = np.nanmax(abs(rs_sym.real[freq_focus,r_idx,:,m]),axis=0)
    # norm[:] = 1.
    # rs_norm = np.outer(np.ones(nt), norm)
    # rs_normed = rs_sym.real[:,r_idx,:,m]/rs_norm
    x_new = freq_sh*m
    x_newa= freqa_sh*m
    x_newq= freqq_sh*m
    rs_intp = interpolate_to_new_grid(rs.real[:,r_idx,:,m], freq_sh, lat, x_new, lat)
    rs_intpa= interpolate_to_new_grid(rsa.real[:,r_idx,:,m], freqa_sh, lat, x_newa, lat)
    rs_intpq= interpolate_to_new_grid(rsq.real[:,r_idx,:,m], freqq_sh, lat, x_newq, lat)
    rs_n_intp = rs_intp#/norm[None]
    rs_n_intpa= rs_intpa#/norm[None]
    rs_n_intpq= rs_intpq#/norm[None]
    ### bin in latitude
    rs_nintp_blat = rs_n_intp[:,abs(lat)>0].reshape(rs_intp.shape[0], (nlat-1)//2, 2).mean(axis=2)
    rs_nintpa_blat= rs_n_intpa[:,abs(lat)>0].reshape(rs_intpa.shape[0], (nlat-1)//2, 2).mean(axis=2)
    rs_nintpq_blat= rs_n_intpq[:,abs(lat)>0].reshape(rs_intpq.shape[0], (nlat-1)//2, 2).mean(axis=2)
    # ### rotation rate profile
    # ax[j].plot(m*(om[r_index, :]-456.1), latMesh, c='k', ls='--', alpha=0.7)
    # ax[j].plot(m*(om[r_index, :]-456.1),-latMesh, c='k', ls='--', alpha=0.7)
    # ax[j].plot((m-1)*(om[r_index, :]-456.1)-431, latMesh, c='k', ls='--', alpha=0.7)
    # ax[j].plot((m-1)*(om[r_index, :]-456.1)-431,-latMesh, c='k', ls='--', alpha=0.7)

    lat_mesh = np.concatenate((latMesh[:-1], -latMesh[::-1]))

    FREQ_SH, LAT = np.meshgrid(freq_sh, lat, indexing='ij')
    omega_cut = 0.5*(m*(om[r_index, :]-456.1)+(m-1)*(om[r_index, :]-456.1)-431)
    omega_cut = np.concatenate((omega_cut[:-1], omega_cut[::-1]))
    omega_cut_intp = interp1d(lat_mesh, omega_cut, kind='cubic')
    omega_cut_intp = omega_cut_intp(lat)
    mask_1 = FREQ_SH>omega_cut_intp[None]
    omega_cut = 0.5*(m*(om[r_index, :]-456.1)+(m+1)*(om[r_index, :]-456.1)+431)
    omega_cut = np.concatenate((omega_cut[:-1], omega_cut[::-1]))
    lat_mesh = np.concatenate((latMesh[:-1], -latMesh[::-1]))
    omega_cut_intp = interp1d(lat_mesh, omega_cut, kind='cubic')
    omega_cut_intp = omega_cut_intp(lat)
    mask_2 = FREQ_SH<omega_cut_intp[None]

    FREQA_SH, LATA = np.meshgrid(freqa_sh, lat, indexing='ij')
    omega_cuta = 0.5*(m*(oma[r_index, :]-456.1)+(m-1)*(oma[r_index, :]-456.1)-431)
    omega_cuta = np.concatenate((omega_cuta[:-1], omega_cuta[::-1]))
    omega_cuta_intp = interp1d(lat_mesh, omega_cuta, kind='cubic')
    omega_cuta_intp = omega_cuta_intp(lat)
    mask_1a = FREQA_SH>omega_cuta_intp[None]
    omega_cuta = 0.5*(m*(oma[r_index, :]-456.1)+(m+1)*(oma[r_index, :]-456.1)+431)
    omega_cuta = np.concatenate((omega_cuta[:-1], omega_cuta[::-1]))
    omega_cuta_intp = interp1d(lat_mesh, omega_cuta, kind='cubic')
    omega_cuta_intp = omega_cuta_intp(lat)
    mask_2a = FREQA_SH<omega_cuta_intp[None]

    FREQQ_SH, LATQ = np.meshgrid(freqq_sh, lat, indexing='ij')
    omega_cutq = 0.5*(m*(omq[r_index, :]-456.1)+(m-1)*(omq[r_index, :]-456.1)-431)
    omega_cutq = np.concatenate((omega_cutq[:-1], omega_cutq[::-1]))
    omega_cutq_intp = interp1d(lat_mesh, omega_cutq, kind='cubic')
    omega_cutq_intp = omega_cutq_intp(lat)
    mask_1q = FREQQ_SH>omega_cutq_intp[None]
    omega_cutq = 0.5*(m*(omq[r_index, :]-456.1)+(m+1)*(omq[r_index, :]-456.1)+431)
    omega_cutq = np.concatenate((omega_cutq[:-1], omega_cutq[::-1]))
    omega_cutq_intp = interp1d(lat_mesh, omega_cutq, kind='cubic')
    omega_cutq_intp = omega_cutq_intp(lat)
    mask_2q = FREQQ_SH<omega_cutq_intp[None]

    rs_copy = rs.copy()
    rs_copy[:,r_idx,:,m][~mask_1] = 0
    rs_copy[:,r_idx,:,m][~mask_2] = 0
    rs_m_ff = rs_copy.real[:,r_idx,:,m]
    RS_M_FF += rs_m_ff

    rsa_copy = rsa.copy()
    rsa_copy[:,r_idx,:,m][~mask_1a] = 0
    rsa_copy[:,r_idx,:,m][~mask_2a] = 0
    rsa_m_ff = rsa_copy.real[:,r_idx,:,m]
    RSA_M_FF += rsa_m_ff

    rsq_copy = rsq.copy()
    rsq_copy[:,r_idx,:,m][~mask_1q] = 0
    rsq_copy[:,r_idx,:,m][~mask_2q] = 0
    rsq_m_ff = rsq_copy.real[:,r_idx,:,m]
    RSQ_M_FF += rsq_m_ff
    # mesh = ax[j].pcolormesh(freq_sh, lat, rs_m_ff.T, cmap='Greys', shading='auto', vmin=-0.05, vmax=0.05)
    # ### ELLIPSES
    # # ax[j].add_patch(ellipse1)
    # # ax[j].add_patch(ellipse2)
    # ax[j].plot(m*(np.asarray(act_range['upper']['ellipse_nu'])-456.1), act_range['upper']['ellipse_lat'], 'k-', linewidth=1)
    # ax[j].plot(m*(np.asarray(act_range['lower']['ellipse_nu'])-456.1), act_range['lower']['ellipse_lat'], 'k-', linewidth=1)

    # plt.colorbar(mesh, ax=ax[j],location='left')
    # ax[j].set_yticks(np.arange(-90, 91, 15))
    # ax[j].grid(True)
    # ax[j].axvline(0, color='k', linestyle='--', linewidth=0.5)
    # # for nu in nu2:
    # #     plt.axvline(nu, color='k', linestyle='-', linewidth=0.5)
    # ax[j].set_title(f'$\Re(u_\\phi^* u_\\theta)$, $m={m}$, (m/s)$^2$nHz$^{-1}$')
    # ax[j].set_xlabel('Frequency (nHz)')
    # ax[j].set_ylabel('Latitude (degrees)')
    # ax[j].set_ylim(-90, 90)
    # # plt.title('Cross Spectrum of $u_\\phi$ and $u_\\theta$')
    # ax[j].set_xlim(-300*m,100*m)
    # ax[j].set_xticks(m*np.asarray([-300,-200,-100,0,100]))
    # ax[j].yaxis.tick_right()
    # ax[j].yaxis.set_label_position('right')
    # plt.tight_layout()
    # # plt.axvline(-86+31, color='k', linestyle='--', linewidth=0.5)
    # # plt.axvline(-86-31, color='k', linestyle='--', linewidth=0.5)

# %%

fig, ax = plt.subplots(ncols=2, nrows=3, figsize=(11.5, 15), sharey=True, sharex='col')
ax = ax.ravel()
plt.subplots_adjust(wspace=0.1, hspace=0.1)

NT_b = 4
_vm = 5e-16
# rs_all = RS_M_FF[:,abs(lat)>0].reshape(rs_intp.shape[0], (nlat-1)//4, 4).mean(axis=2)
# rs_alla= RSA_M_FF[:,abs(lat)>0].reshape(rs_intpa.shape[0], (nlat-1)//4, 4).mean(axis=2)
# rs_allq= RSQ_M_FF[:,abs(lat)>0].reshape(rs_intpq.shape[0], (nlat-1)//4, 4).mean(axis=2)
# lat_bin = lat[abs(lat)>0].reshape((nlat-1)//4, 4).mean(axis=1)

rs_all = np.nanmean(RS_M_FF[:,abs(lat)<=85.].reshape(rs_intp.shape[0], (nlat-4)//3, 3),axis=2)
rs_alla= np.nanmean(RSA_M_FF[:,abs(lat)<=85.].reshape(rs_intpa.shape[0], (nlat-4)//3, 3),axis=2)
rs_allq= np.nanmean(RSQ_M_FF[:,abs(lat)<=85.].reshape(rs_intpq.shape[0], (nlat-4)//3, 3),axis=2)
lat_bin = lat[abs(lat)<=85.].reshape((nlat-4)//3, 3).mean(axis=1)

dtb = rs_all.shape[0]%NT_b
rs_all = np.nanmean(rs_all[dtb:,:].reshape((rs_all.shape[0]-dtb)//NT_b, NT_b, rs_all.shape[1]),axis=1)
freq_sh_bin = freq_sh[dtb:].reshape((nt-dtb)//NT_b, NT_b).mean(axis=1)
mesh = ax[4].pcolormesh(freq_sh_bin, lat_bin, rs_all.T, cmap='Greys', shading='auto', vmax=_vm, vmin=0, rasterized=True)

ax[0].pcolormesh(freqa_sh, lat_bin, rs_alla.T, cmap='Greys', shading='auto', vmax=_vm, vmin=0, rasterized=True)

ax[2].pcolormesh(freqq_sh, lat_bin, rs_allq.T, cmap='Greys', shading='auto', vmax=_vm, vmin=0, rasterized=True)

for _ax, _om, _til in zip([ax[0], ax[2], ax[4]], [oma, omq, om], [_ta, _tq, _t]):
    _ax.plot(np.asarray(act_range['upper']['ellipse_nu'])-456.1, act_range['upper']['ellipse_lat'], 'k-', linewidth=1)
    _ax.plot(np.asarray(act_range['lower']['ellipse_nu'])-456.1, act_range['lower']['ellipse_lat'], 'k-', linewidth=1)
    _ax.plot(( _om[r_index, :]-456.1), latMesh, c='k', ls='--', alpha=0.7)
    _ax.plot(( _om[r_index, :]-456.1),-latMesh, c='k', ls='--', alpha=0.7)
    _ax.set_yticks(np.arange(-90, 91, 30))
    _ax.set_yticklabels([f'${int(y)}\\degree$' for y in np.arange(-90, 91, 30)])
    _ax.axvline(0, color='k', linestyle='-')
    _ax.axhline(0, color='k', linestyle='-')
    _ax.set_xlim(-600,300)
    _ax.set_ylim(-90,90)
    _ax.set_ylabel(_til+'\n'+'Latitude')

ax[0].set_title('$\\sum_{m=1}^{14}|\\zeta_r|^2$', pad=30)
ax[1].set_title('$\\sum_\\nu\\sum_{m=1}^{14}\\Re(u_\\phi^* u_\\theta)$', pad=30)
ax[4].set_xlabel('Frequency [nHz]')
ax[5].set_xlabel('[m$^2$s$^{-2}$]')
ax[4].set_xticklabels([f'${int(x)}$' for x in ax[4].get_xticks()])
ax[5].set_xticklabels([f'${int(x)}$' for x in ax[5].get_xticks()])

axc = fig.add_axes([0.13, 0.05, 0.37, 0.02])
plt.colorbar(mesh, cax=axc, label='s$^{-2}$nHz$^{-1}$', orientation='horizontal', pad=0.1)

######### sum over frequency plots
ax[1].plot(np.mean(np.nanmean(upa*uta, axis=(0,1,3))[abs(lat)<=85.].reshape((nlat-4)//3, 3), axis=-1), lat_bin, label='All frequencies')
ax[1].plot(np.nansum(rs_alla, axis=0)*dfreqa*3, lat_bin, label='$m=1,\\cdots,14$')

ax[3].plot(np.mean(np.nanmean(upq*utq, axis=(0,1,3))[abs(lat)<=85.].reshape((nlat-4)//3, 3), axis=-1), lat_bin, label='All frequencies')
ax[3].plot(np.nansum(rs_allq, axis=0)*dfreqq*3, lat_bin, label='$m=1,\\cdots,14$')

ax[5].plot(np.mean(np.nanmean(up*ut, axis=(0,1,3))[abs(lat)<=85.].reshape((nlat-4)//3, 3), axis=-1), lat_bin, label='All frequencies')
ax[5].plot(np.nansum(rs_all, axis=0)*dfreq*3, lat_bin, label='$m=1,\\cdots,14$')

for _ax in [ax[1], ax[3], ax[5]]:
    _ax.grid()
    _ax.set_xlim(-70, 70)


ax[5].legend(fontsize=13, bbox_to_anchor=(1.03, -0.15), ncols=2)
ax[5].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))

plt.savefig(fname, dpi=300, bbox_inches='tight')

# np.savez(f'/scratch/seismo/mandowara/2025_07/direct_rs/drs_{int(t.min())}-{int(t.max())}.npz', freq_sh=freq_sh, lat_bin=lat_bin, rs_all=rs_all, diff_rot=om[r_index, :]-456.1, latMesh=latMesh)

# %%
