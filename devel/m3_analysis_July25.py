# %%
import numpy as np
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16, 'figure.figsize': (10, 6)})

# %%
import pandas as pd
f_ss = pd.read_csv('/scratch/seismo/mandowara/dwn/data/SN_m_tot_V2.0.csv', delimiter=';', header=None)
t_ss = np.asarray(f_ss[2])
n_ss = np.asarray(f_ss[3])

# %%
# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
lmmax = 36
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
# reading_ data_
r_idx_       = -1
dataset_     = 'gong_rda_15_old'#'hmi_rda_15_new'
up_, ut_, lat_, lon_, r_, t_, dtt_ = read_flowmaps(dataset_)
up_, ut_, r_ = up_[:,r_idx_], ut_[:,r_idx_], r_[r_idx_]
up_, ut_, r_ = up_[:,None], ut_[:, None], r_[None]
up_ = expand_grid_all_lats(up_, lat_)[0]
ut_, lat_, colat_ = expand_grid_all_lats(ut_, lat_)
lmmax_ = 12
vort_, div_ = calculate_vort_and_div_shtns(up_, ut_, colat_, lon_, lmmax_, lmmax_)
nt_, nr_, nlat_, nlon_ = up_.shape
lat_anchor_ = 0
u_factor_ = 2e-9 * dtt_ / (nt_ * nlon_ * nlon_)

# %%
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
ac_type = 'old'
# # symmetry
# fupm = calculate_fft_custom_window(up, '-', ac_type)
# futm = calculate_fft_custom_window(ut, '-', ac_type)
# fupp = calculate_fft_custom_window(up, '+', ac_type)
# futp = calculate_fft_custom_window(ut, '+', ac_type)
# fup = calculate_fft_custom_window(up, 'none', ac_type)
# fut = calculate_fft_custom_window(ut, 'none', ac_type)

# %%
freq_ = calculate_frequency(nt_, dtt_)
freq_sh_ = np.fft.fftshift(freq_)
ac_type_ = 'old'
# symmetry
fupm_ = calculate_fft_custom_window(up_, '-', ac_type_)
futm_ = calculate_fft_custom_window(ut_, '-', ac_type_)
fupp_ = calculate_fft_custom_window(up_, '+', ac_type_)
futp_ = calculate_fft_custom_window(ut_, '+', ac_type_)
fup_ = calculate_fft_custom_window(up_, 'none', ac_type_)
fut_ = calculate_fft_custom_window(ut_, 'none', ac_type_)

# %%
lat_eq = (abs(lat)<=15) & (abs(lat)>=0)
lat_ml = (abs(lat)<=60) & (abs(lat)>30)
lat_hl = (abs(lat)<=75) & (abs(lat)>60)

freq_m1 = [-87-16, -87+16]
freq_m2 = [-172-60, -172+60]
freq_m3 = [-265-20, -265+20]
freq_m8 = [-112-30, -112+30]
freq_filt_m1 = (freq >= freq_m1[0]) & (freq <= freq_m1[1])
freq_filt_m2 = (freq >= freq_m2[0]) & (freq <= freq_m2[1])
freq_filt_m3 = (freq >= freq_m3[0]) & (freq <= freq_m3[1])
freq_filt_m8 = (freq >= freq_m8[0]) & (freq <= freq_m8[1])

DT = 3840; dt = 960
t_cm = []
m1_hl_up, m1_hl_ut, m1_hl_vort, m1_hl_div = [], [], [], []
m2_hl_up, m2_hl_ut, m2_hl_vort, m2_hl_div = [], [], [], []
m3_hl_up, m3_hl_ut, m3_hl_vort, m3_hl_div = [], [], [], []
m3_eq_up, m3_eq_ut, m3_eq_vort, m3_eq_div = [], [], [], []
m8_eq_up, m8_eq_ut, m8_eq_vort, m8_eq_div = [], [], [], []

j = 0
while (True):
    _c = np.ones_like(t) * np.nan
    _c[j*dt:j*dt+DT] = 1.
    if np.nansum(_c)!=DT:
        break
    t_cm.append(np.nanmean(t[j*dt:j*dt+DT]))
    up_c, ut_c = up * _c[:,None,None,None], ut * _c[:,None,None,None]
    vort_c, div_c = vort * _c[:,None,None,None], div * _c[:,None,None,None]

    fupm_c = calculate_fft_custom_window(up_c, '-', ac_type)
    futp_c = calculate_fft_custom_window(ut_c, '+', ac_type)
    fupp_c = calculate_fft_custom_window(up_c, '+', ac_type)
    futm_c = calculate_fft_custom_window(ut_c, '-', ac_type)
    fvortp_c = calculate_fft_custom_window(vort_c, '+', ac_type)
    fvortm_c = calculate_fft_custom_window(vort_c, '-', ac_type)
    fdivp_c = calculate_fft_custom_window(div_c, '+', ac_type)
    fdivm_c = calculate_fft_custom_window(div_c, '-', ac_type)

    m1_hl_up.append(np.sqrt(np.mean(abs(fupm_c[freq_filt_m1][:,r_idx,lat_hl,1])**2 * u_factor) * 2 * np.sum(freq_filt_m1) * abs(np.diff(freq)[0])))
    m1_hl_ut.append(np.sqrt(np.mean(abs(futp_c[freq_filt_m1][:,r_idx,lat_hl,1])**2 * u_factor) * 2 * np.sum(freq_filt_m1) * abs(np.diff(freq)[0])))
    m1_hl_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m1][:,r_idx,lat_hl,1])**2 * u_factor) * 2 * np.sum(freq_filt_m1) * abs(np.diff(freq)[0])))
    m1_hl_div.append(np.sqrt(np.mean(abs(fdivm_c[freq_filt_m1][:,r_idx,lat_hl,1])**2 * u_factor) * 2 * np.sum(freq_filt_m1) * abs(np.diff(freq)[0])))
    m2_hl_up.append(np.sqrt(np.mean(abs(fupp_c[freq_filt_m2][:,r_idx,lat_hl,2])**2 * u_factor) * 2 * np.sum(freq_filt_m2) * abs(np.diff(freq)[0])))
    m2_hl_ut.append(np.sqrt(np.mean(abs(futm_c[freq_filt_m2][:,r_idx,lat_hl,2])**2 * u_factor) * 2 * np.sum(freq_filt_m2) * abs(np.diff(freq)[0])))
    m2_hl_vort.append(np.sqrt(np.mean(abs(fvortm_c[freq_filt_m2][:,r_idx,lat_hl,2])**2 * u_factor) * 2 * np.sum(freq_filt_m2) * abs(np.diff(freq)[0])))
    m2_hl_div.append(np.sqrt(np.mean(abs(fdivp_c[freq_filt_m2][:,r_idx,lat_hl,2])**2 * u_factor) * 2 * np.sum(freq_filt_m2) * abs(np.diff(freq)[0])))
    m3_hl_up.append(np.sqrt(np.mean(abs(fupm_c[freq_filt_m3][:,r_idx,lat_hl,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_hl_ut.append(np.sqrt(np.mean(abs(futp_c[freq_filt_m3][:,r_idx,lat_hl,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_hl_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m3][:,r_idx,lat_hl,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_hl_div.append(np.sqrt(np.mean(abs(fdivm_c[freq_filt_m3][:,r_idx,lat_hl,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_eq_up.append(np.sqrt(np.mean(abs(fupm_c[freq_filt_m3][:,r_idx,lat_eq,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_eq_ut.append(np.sqrt(np.mean(abs(futp_c[freq_filt_m3][:,r_idx,lat_eq,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_eq_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m3][:,r_idx,lat_eq,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m3_eq_div.append(np.sqrt(np.mean(abs(fdivm_c[freq_filt_m3][:,r_idx,lat_eq,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * abs(np.diff(freq)[0])))
    m8_eq_up.append(np.sqrt(np.mean(abs(fupm_c[freq_filt_m8][:,r_idx,lat_eq,8])**2 * u_factor) * 2 * np.sum(freq_filt_m8) * abs(np.diff(freq)[0])))
    m8_eq_ut.append(np.sqrt(np.mean(abs(futp_c[freq_filt_m8][:,r_idx,lat_eq,8])**2 * u_factor) * 2 * np.sum(freq_filt_m8) * abs(np.diff(freq)[0])))
    m8_eq_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m8][:,r_idx,lat_eq,8])**2 * u_factor) * 2 * np.sum(freq_filt_m8) * abs(np.diff(freq)[0])))
    m8_eq_div.append(np.sqrt(np.mean(abs(fdivm_c[freq_filt_m8][:,r_idx,lat_eq,8])**2 * u_factor) * 2 * np.sum(freq_filt_m8) * abs(np.diff(freq)[0])))
    j += 1

# %%
ssn_cm = []
j = 0
while True:
    if j*dt+DT > nt:
        break
    _c = t[j*dt:j*dt+DT]
    min_c, max_c = np.min(_c), np.max(_c)
    t_ss_mask = (t_ss >= min_c) & (t_ss <= max_c)
    ssn_cm.append(np.mean(n_ss[t_ss_mask]))
    j += 1

# %%
print(f'Correlation with SSN HMI5 2010-24')
print(f"m1 hl up: {np.corrcoef(m1_hl_up, ssn_cm)[0,1]:.2f}")
print(f"m2 hl up: {np.corrcoef(m2_hl_up, ssn_cm)[0,1]:.2f}")
print(f"m3 hl up: {np.corrcoef(m3_hl_up, ssn_cm)[0,1]:.2f}")
print(f"m3 eq ut: {np.corrcoef(m3_eq_ut, ssn_cm)[0,1]:.2f}")
print(f"m8 eq ut: {np.corrcoef(m8_eq_ut, ssn_cm)[0,1]:.2f}")

print(f'Correlation with m1 hl up')
print(f"m2 hl up: {np.corrcoef(m2_hl_up, m1_hl_up)[0,1]:.2f}")
print(f"m3 hl up: {np.corrcoef(m3_hl_up, m1_hl_up)[0,1]:.2f}")
print(f"m3 eq ut: {np.corrcoef(m3_eq_ut, m1_hl_up)[0,1]:.2f}")
print(f"m8 eq ut: {np.corrcoef(m8_eq_ut, m1_hl_up)[0,1]:.2f}")

# %%
plt.plot(t_cm, m1_hl_up, '.-', label='m1 hl up')
plt.plot(t_cm, m2_hl_up, '.-', label='m2 hl up')
plt.plot(t_cm, m3_hl_up, '.-', label='m3 hl up')
plt.plot(t_cm, m3_eq_ut, '.-', label='m3 eq ut')
plt.plot(t_cm, m8_eq_ut, '.-', label='m8 eq ut')
plt.plot(t_cm, ssn_cm/np.max(ssn_cm) * np.max(m1_hl_up), ':', label='SSN')
plt.ylim(bottom=0)
plt.legend()

# %%
print(np.corrcoef(m1_hl_up, m2_hl_up)[0,1], np.corrcoef(m1_hl_up, m3_hl_up)[0,1], np.corrcoef(m1_hl_up, m3_eq_ut)[0,1], np.corrcoef(m1_hl_up, m8_eq_ut)[0,1])
##, np.corrcoef(m2_hl_up, m3_hl_up), np.corrcoef(m2_hl_up, m3_eq_ut), np.corrcoef(m3_hl_up, m3_eq_ut)
print(np.corrcoef(ssn_cm, m1_hl_up)[0,1], np.corrcoef(ssn_cm, m2_hl_up)[0,1], np.corrcoef(ssn_cm, m3_hl_up)[0,1], np.corrcoef(ssn_cm, m3_eq_ut)[0,1], np.corrcoef(ssn_cm, m8_eq_ut)[0,1])

# %%
lat_eq_ = (abs(lat_)<=30) & (abs(lat_)>=0)
lat_ml_ = (abs(lat_)<=60) & (abs(lat_)>30)
lat_hl_ = (abs(lat_)<=75) & (abs(lat_)>60)

freq_m1_ = [-87-16, -87+16]
freq_m2_ = [-172-20, -172+20]
freq_m3_ = [-265-20, -265+20]
freq_m8_ = [-112-30, -112+30]

freq_filt_m1_ = (freq_ >= freq_m1_[0]) & (freq_ <= freq_m1_[1])
freq_filt_m2_ = (freq_ >= freq_m2_[0]) & (freq_ <= freq_m2_[1])
freq_filt_m3_ = (freq_ >= freq_m3_[0]) & (freq_ <= freq_m3_[1])
freq_filt_m8_ = (freq_ >= freq_m8_[0]) & (freq_ <= freq_m8_[1])

DT_ = DT//3; dt_ = dt//3
t_cm_ = []
m1_hl_up_, m1_hl_ut_, m1_hl_vort_, m1_hl_div_ = [], [], [], []
m2_hl_up_, m2_hl_ut_, m2_hl_vort_, m2_hl_div_ = [], [], [], []
m3_hl_up_, m3_hl_ut_, m3_hl_vort_, m3_hl_div_ = [], [], [], []
m3_eq_up_, m3_eq_ut_, m3_eq_vort_, m3_eq_div_ = [], [], [], []
m8_eq_up_, m8_eq_ut_, m8_eq_vort_, m8_eq_div_ = [], [], [], []

j = 0
while (True):
    _c = np.ones_like(t_) * np.nan
    _c[j*dt_:j*dt_+DT_] = 1.
    if np.nansum(_c)!=DT_:
        break
    t_cm_.append(np.nanmean(t_[j*dt_:j*dt_+DT_]))
    up_c_, ut_c_ = up_ * _c[:,None,None,None], ut_ * _c[:,None,None,None]
    vort_c_, div_c_ = vort_ * _c[:,None,None,None], div_ * _c[:,None,None,None]

    fupm_c_ = calculate_fft_custom_window(up_c_, '-', ac_type_)
    futp_c_ = calculate_fft_custom_window(ut_c_, '+', ac_type_)
    fupp_c_ = calculate_fft_custom_window(up_c_, '+', ac_type_)
    futm_c_ = calculate_fft_custom_window(ut_c_, '-', ac_type_)
    fvortp_c_ = calculate_fft_custom_window(vort_c_, '+', ac_type_)
    fvortm_c_ = calculate_fft_custom_window(vort_c_, '-', ac_type_)
    fdivp_c_ = calculate_fft_custom_window(div_c_, '+', ac_type_)
    fdivm_c_ = calculate_fft_custom_window(div_c_, '-', ac_type_)

    m1_hl_up_.append(np.sqrt(np.mean(abs(fupm_c_[freq_filt_m1_][:,r_idx_,lat_hl_,1])**2 * u_factor_) * 2 * np.sum(freq_filt_m1_) * abs(np.diff(freq_)[0])))
    m1_hl_ut_.append(np.sqrt(np.mean(abs(futp_c_[freq_filt_m1_][:,r_idx_,lat_hl_,1])**2 * u_factor_) * 2 * np.sum(freq_filt_m1_) * abs(np.diff(freq_)[0])))
    m1_hl_vort_.append(np.sqrt(np.mean(abs(fvortp_c_[freq_filt_m1_][:,r_idx_,lat_hl_,1])**2 * u_factor_) * 2 * np.sum(freq_filt_m1_) * abs(np.diff(freq_)[0])))
    m1_hl_div_.append(np.sqrt(np.mean(abs(fdivm_c_[freq_filt_m1_][:,r_idx_,lat_hl_,1])**2 * u_factor_) * 2 * np.sum(freq_filt_m1_) * abs(np.diff(freq_)[0])))
    m2_hl_up_.append(np.sqrt(np.mean(abs(fupp_c_[freq_filt_m2_][:,r_idx_,lat_hl_,2])**2 * u_factor_) * 2 * np.sum(freq_filt_m2_) * abs(np.diff(freq_)[0])))
    m2_hl_ut_.append(np.sqrt(np.mean(abs(futm_c_[freq_filt_m2_][:,r_idx_,lat_hl_,2])**2 * u_factor_) * 2 * np.sum(freq_filt_m2_) * abs(np.diff(freq_)[0])))
    m2_hl_vort_.append(np.sqrt(np.mean(abs(fvortm_c_[freq_filt_m2_][:,r_idx_,lat_hl_,2])**2 * u_factor_) * 2 * np.sum(freq_filt_m2_) * abs(np.diff(freq_)[0])))
    m2_hl_div_.append(np.sqrt(np.mean(abs(fdivp_c_[freq_filt_m2_][:,r_idx_,lat_hl_,2])**2 * u_factor_) * 2 * np.sum(freq_filt_m2_) * abs(np.diff(freq_)[0])))
    m3_hl_up_.append(np.sqrt(np.mean(abs(fupm_c_[freq_filt_m3_][:,r_idx_,lat_hl_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_hl_ut_.append(np.sqrt(np.mean(abs(futp_c_[freq_filt_m3_][:,r_idx_,lat_hl_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_hl_vort_.append(np.sqrt(np.mean(abs(fvortp_c_[freq_filt_m3_][:,r_idx_,lat_hl_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_hl_div_.append(np.sqrt(np.mean(abs(fdivm_c_[freq_filt_m3_][:,r_idx_,lat_hl_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_eq_up_.append(np.sqrt(np.mean(abs(fupm_c_[freq_filt_m3_][:,r_idx_,lat_eq_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_eq_ut_.append(np.sqrt(np.mean(abs(futp_c_[freq_filt_m3_][:,r_idx_,lat_eq_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_eq_vort_.append(np.sqrt(np.mean(abs(fvortp_c_[freq_filt_m3_][:,r_idx_,lat_eq_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m3_eq_div_.append(np.sqrt(np.mean(abs(fdivm_c_[freq_filt_m3_][:,r_idx_,lat_eq_,3])**2 * u_factor_) * 2 * np.sum(freq_filt_m3_) * abs(np.diff(freq_)[0])))
    m8_eq_up_.append(np.sqrt(np.mean(abs(fupm_c_[freq_filt_m8_][:,r_idx_,lat_eq_,8])**2 * u_factor_) * 2 * np.sum(freq_filt_m8_) * abs(np.diff(freq_)[0])))
    m8_eq_ut_.append(np.sqrt(np.mean(abs(futp_c_[freq_filt_m8_][:,r_idx_,lat_eq_,8])**2 * u_factor_) * 2 * np.sum(freq_filt_m8_) * abs(np.diff(freq_)[0])))
    m8_eq_vort_.append(np.sqrt(np.mean(abs(fvortp_c_[freq_filt_m8_][:,r_idx_,lat_eq_,8])**2 * u_factor_) * 2 * np.sum(freq_filt_m8_) * abs(np.diff(freq_)[0])))
    m8_eq_div_.append(np.sqrt(np.mean(abs(fdivm_c_[freq_filt_m8_][:,r_idx_,lat_eq_,8])**2 * u_factor_) * 2 * np.sum(freq_filt_m8_) * abs(np.diff(freq_)[0])))
    j += 1

# %%
fig,ax = plt.subplots(2, 2, sharex=True, figsize=(14, 10), sharey=True)
ax = ax.ravel()
mesh = ax[0].pcolormesh(freq_sh_, lat_, np.fft.fftshift(abs(fupm_[:,r_idx,:,1])**2, axes=0).T *u_factor_, shading='auto', cmap='Greys', vmin=0, vmax=2.0)
plt.colorbar(mesh, ax=ax[0])
mesh = ax[1].pcolormesh(freq_sh_, lat_, np.fft.fftshift(abs(fupp_[:,r_idx,:,2])**2, axes=0).T *u_factor_, shading='auto', cmap='Greys', vmin=0, vmax=0.5)
plt.colorbar(mesh, ax=ax[1])
mesh = ax[2].pcolormesh(freq_sh_, lat_, np.fft.fftshift(abs(fupm_[:,r_idx,:,3])**2, axes=0).T *u_factor_, shading='auto', cmap='Greys', vmin=0, vmax=0.1)
plt.colorbar(mesh, ax=ax[2])
mesh = ax[3].pcolormesh(freq_sh_, lat_, np.fft.fftshift(abs(futp_[:,r_idx,:,3])**2, axes=0).T *u_factor_, shading='auto', cmap='Greys', vmin=0, vmax=0.1)
plt.colorbar(mesh, ax=ax[3])
ax[0].set_title('m=1, up-')
ax[1].set_title('m=2, up+')
ax[2].set_title('m=3, up-')
ax[3].set_title('m=3, ut+')
ax[0].set_xlim(-300,0)
ax[0].axvline(freq_m1_[0], color='red', linestyle='--')
ax[0].axvline(freq_m1_[1], color='red', linestyle='--')
ax[1].axvline(freq_m2_[0], color='red', linestyle='--')
ax[1].axvline(freq_m2_[1], color='red', linestyle='--')
ax[2].axvline(freq_m3_[0], color='red', linestyle='--')
ax[2].axvline(freq_m3_[1], color='red', linestyle='--')
ax[3].axvline(freq_m3_[0], color='red', linestyle='--')
ax[3].axvline(freq_m3_[1], color='red', linestyle='--')
ax[0].axhline(60, color='black', linestyle='--')
ax[0].axhline(75, color='black', linestyle='--')
ax[1].axhline(60, color='black', linestyle='--')
ax[1].axhline(75, color='black', linestyle='--')
ax[2].axhline(60, color='black', linestyle='--')
ax[2].axhline(75, color='black', linestyle='--')
ax[3].axhline(15, color='black', linestyle='--')
ax[3].axhline(-15, color='black', linestyle='--')
plt.tight_layout()

# %%
t_cm_ = np.array(t_cm_)
m1_hl_up_ = np.array(m1_hl_up_)
m1_hl_ut_ = np.array(m1_hl_ut_)
m1_hl_vort_ = np.array(m1_hl_vort_)
m1_hl_div_ = np.array(m1_hl_div_)
m2_hl_up_ = np.array(m2_hl_up_)
m2_hl_ut_ = np.array(m2_hl_ut_)
m2_hl_vort_ = np.array(m2_hl_vort_)
m2_hl_div_ = np.array(m2_hl_div_)
m3_hl_up_ = np.array(m3_hl_up_)
m3_hl_ut_ = np.array(m3_hl_ut_)
m3_hl_vort_ = np.array(m3_hl_vort_)
m3_hl_div_ = np.array(m3_hl_div_)
m3_eq_up_ = np.array(m3_eq_up_)
m3_eq_ut_ = np.array(m3_eq_ut_)
m3_eq_vort_ = np.array(m3_eq_vort_)
m3_eq_div_ = np.array(m3_eq_div_)
m8_eq_up_ = np.array(m8_eq_up_)
m8_eq_ut_ = np.array(m8_eq_ut_)
m8_eq_vort_ = np.array(m8_eq_vort_)
m8_eq_div_ = np.array(m8_eq_div_)

# %%
ssn_cm_ = []
j = 0
while True:
    if j*dt_+DT_ > nt_:
        break
    _c = t[j*dt_:j*dt_+DT_]
    min_c, max_c = np.min(_c), np.max(_c)
    t_ss_mask = (t_ss >= min_c) & (t_ss <= max_c)
    ssn_cm_.append(np.mean(n_ss[t_ss_mask]))
    j += 1

# %%
print(f'Correlation with SSN GONG15 2010-20')
print(f"m1 hl up: {np.corrcoef(m1_hl_up_, ssn_cm_)[0,1]:.2f}")
print(f"m2 hl up: {np.corrcoef(m2_hl_up_, ssn_cm_)[0,1]:.2f}")
print(f"m3 hl up: {np.corrcoef(m3_hl_up_, ssn_cm_)[0,1]:.2f}")
print(f"m3 eq ut: {np.corrcoef(m3_eq_ut_, ssn_cm_)[0,1]:.2f}")
print(f"m8 eq ut: {np.corrcoef(m8_eq_ut_, ssn_cm_)[0,1]:.2f}")
print(f'Correlation with m1 hl up')
print(f"m2 hl up: {np.corrcoef(m2_hl_up_, m1_hl_up_)[0,1]:.2f}")
print(f"m3 hl up: {np.corrcoef(m3_hl_up_, m1_hl_up_)[0,1]:.2f}")
print(f"m3 eq ut: {np.corrcoef(m3_eq_ut_, m1_hl_up_)[0,1]:.2f}")
print(f"m8 eq ut: {np.corrcoef(m8_eq_ut_, m1_hl_up_)[0,1]:.2f}")

# %%
plt.figure(figsize=(12, 8))
plt.plot(t_cm_, m1_hl_up_, 'b.-', label='m1 hl up gong')
plt.plot(t_cm_, m2_hl_up_, 'k.-', label='m2 hl up gong')
plt.plot(t_cm_, m3_hl_up_, 'r.-', label='m3 hl up gong')
plt.plot(t_cm_, m3_eq_ut_, 'g.-', label='m3 eq ut gong')
plt.plot(t_cm_, m8_eq_ut_, 'm.-', label='m8 eq ut gong')
plt.plot(t_cm, m1_hl_up, 'b.--', label='m1 hl up hmi5')
plt.plot(t_cm, m2_hl_up, 'k.--', label='m2 hl up hmi5')
plt.plot(t_cm, m3_hl_up, 'r.--', label='m3 hl up hmi5')
plt.plot(t_cm, m3_eq_ut, 'g.--', label='m3 eq ut hmi5')
plt.plot(t_cm, m8_eq_ut, 'm.--', label='m8 eq ut hmi5')
plt.plot(t_cm_, ssn_cm_/np.max(ssn_cm_) * np.max(m1_hl_up_), 'p:', label='SSN')
# plt.plot(t_cm, ssn_cm/np.max(ssn_cm_) * np.max(m1_hl_up_), 'p:')
plt.ylim(bottom=0)
plt.legend(ncols=2)
plt.title('Comparison of m1, m2, m3, m8 modes')
plt.ylabel('velocity [m/s]')
plt.xlabel('Time [yrs.]')

# %%
print(np.corrcoef(m1_hl_up_, m2_hl_up_)[0,1], np.corrcoef(m1_hl_up_, m3_hl_up_)[0,1], np.corrcoef(m1_hl_up_, m3_eq_ut_)[0,1], np.corrcoef(m1_hl_up_, m8_eq_ut_)[0,1])

# %%
print(np.corrcoef(m1_hl_up_[t_cm_>2010], m2_hl_up_[t_cm_>2010])[0,1],
      np.corrcoef(m1_hl_up_[t_cm_>2010], m3_hl_up_[t_cm_>2010])[0,1],
      np.corrcoef(m1_hl_up_[t_cm_>2010], m3_eq_ut_[t_cm_>2010])[0,1],
      np.corrcoef(m1_hl_up_[t_cm_>2010], m8_eq_ut_[t_cm_>2010])[0,1])
