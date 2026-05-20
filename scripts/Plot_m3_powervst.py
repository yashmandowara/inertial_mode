# %%

import numpy as np
from inertial_mode import *
from astropy.io import fits
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%

f_ss = pd.read_csv('/data/seismo/mandowara/ext_data/SN_m_tot_V2.0.csv', delimiter=';', header=None)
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

ac_type= 'old'
DT = 3840; dt = 960

lat_eq = (abs(lat)<=15) & (abs(lat)>=0)
lat_ml = (abs(lat)<=60) & (abs(lat)>30)
lat_hl = (abs(lat)<=75) & (abs(lat)>60)

# freq_m1 = [-89-18, -89+18]
# freq_m2 = [-180-76, -180+76]
# freq_m3 = [-263-20, -263+20]
# freq_m8 = [-113-34, -113+34]
freq_m1 = [-87-16, -87+16]
freq_m2 = [-172-60, -172+60]
freq_m3 = [-265-20, -265+20]
freq_m8 = [-112-30, -112+30]
freq = calculate_frequency(DT, dtt)
dfreq = abs(np.diff(freq)[0])

freq_filt_m1 = (freq >= freq_m1[0]) & (freq <= freq_m1[1])
freq_filt_m2 = (freq >= freq_m2[0]) & (freq <= freq_m2[1])
freq_filt_m3 = (freq >= freq_m3[0]) & (freq <= freq_m3[1])
freq_filt_m8 = (freq >= freq_m8[0]) & (freq <= freq_m8[1])

t_cm = []
m1_hl_vort = []
m2_hl_vort = []
m3_hl_vort = []
m3_eq_vort = []
m8_eq_vort = []

j = 0
while (True):
    _c = np.ones_like(t) * np.nan
    _c[j*dt:j*dt+DT] = 1.
    if np.nansum(_c)!=DT:
        break
    t_cm.append(np.nanmean(t[j*dt:j*dt+DT]))
    vort_c = vort[j*dt:j*dt+DT]
    fvortp_c = calculate_fft_custom_window(vort_c, '+', ac_type)
    fvortm_c = calculate_fft_custom_window(vort_c, '-', ac_type)

    m1_hl_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m1][:,r_idx,lat_hl,1])**2 * u_factor) * 2 * np.sum(freq_filt_m1) * dfreq))
    m2_hl_vort.append(np.sqrt(np.mean(abs(fvortm_c[freq_filt_m2][:,r_idx,lat_hl,2])**2 * u_factor) * 2 * np.sum(freq_filt_m2) * dfreq))
    m3_hl_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m3][:,r_idx,lat_hl,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * dfreq))
    m3_eq_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m3][:,r_idx,lat_eq,3])**2 * u_factor) * 2 * np.sum(freq_filt_m3) * dfreq))
    m8_eq_vort.append(np.sqrt(np.mean(abs(fvortp_c[freq_filt_m8][:,r_idx,lat_eq,8])**2 * u_factor) * 2 * np.sum(freq_filt_m8) * dfreq))
    j += 1

m1_hl_vort = np.array(m1_hl_vort)
m2_hl_vort = np.array(m2_hl_vort)
m3_hl_vort = np.array(m3_hl_vort)
m3_eq_vort = np.array(m3_eq_vort)
m8_eq_vort = np.array(m8_eq_vort)
t_cm = np.array(t_cm)

# %%
j = 0
n_cm = []
while (True):
    _c = np.ones_like(t) * np.nan
    _c[j*dt:j*dt+DT] = 1.
    if np.nansum(_c)!=DT:
        break
    t_ss_s, t_ss_e = t[j*dt], t[j*dt+DT]
    n_ss_c = n_ss[(t_ss>=t_ss_s) & (t_ss<t_ss_e)]
    n_cm.append(np.mean(n_ss_c))
    j += 1

n_cm = np.array(n_cm)

# %%

plt.figure(figsize=(6, 5))
plt.plot(t_cm, m1_hl_vort, label='m=1 HL', marker='o')
plt.plot(t_cm, m2_hl_vort, label='m=2 HL', marker='o')
plt.plot(t_cm, m3_hl_vort, label='m=3 HL', marker='o')
plt.plot(t_cm, m3_eq_vort, label='m=3 EQ', marker='o')
plt.plot(t_cm, m8_eq_vort, label='m=8 EQ', marker='o')
plt.plot(t_cm, n_cm*3e-2, 'k-', label='SSN', alpha=0.5)
plt.xlim(t.min(), t.max())
plt.ylim(0, 1.3*np.nanmax(m1_hl_vort))
plt.xlabel('Year')
plt.xticks(np.arange(2010, 2025+1, 3))
plt.ylabel('Vorticity power (s$^{-2}$)')
plt.legend(ncol=3)
# plt.title('RMS Vorticity of Inertial Modes Over Time')

plt.savefig('/scratch/seismo/mandowara/2025_07/m3_powervst.pdf', bbox_inches='tight')

# %%
