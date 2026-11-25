# %%
import numpy as np
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats,
                                       find_time_dependence, freq_filter,
                                       gen_lat_mask, project_time_dependence,
                                       read_flowmaps)
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# %%
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
t_sec = t*365.25*24*3600
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
fupm_new = np.fft.fftshift(calculate_fft_custom_window(up, '-', 'new'), axes=0)
fupm_old = np.fft.fftshift(calculate_fft_custom_window(up, '-', 'old'), axes=0)
fupm_old2 = np.fft.fftshift(calculate_fft_custom_window(up, '-', 'old2'), axes=0)
fupp_new = np.fft.fftshift(calculate_fft_custom_window(up, '+', 'new'), axes=0)
fupp_old = np.fft.fftshift(calculate_fft_custom_window(up, '+', 'old'), axes=0)
fupp_old2 = np.fft.fftshift(calculate_fft_custom_window(up, '+', 'old2'), axes=0)
# fupm_none = np.fft.fftshift(calculate_fft_custom_window(up, '-', 'none'), axes=0)
freq_sh = np.fft.fftshift(calculate_frequency(nt, dtt), axes=0)

# %%
#### %matplotlib tk
m =1  # azimuthal wavenumber
lat_rg = (abs(lat)>=75) & (abs(lat)<=85)
plt.figure(figsize=(6, 6))
plt.plot(freq_sh, np.mean(np.abs(fupm_new[:, -1, lat_rg, m])**2, axis=-1), label='new', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupm_old[:, -1, lat_rg, m])**2, axis=-1), label='old', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupm_old2[:, -1, lat_rg, m])**2, axis=-1), label='old2', lw=2)
# plt.plot(freq_sh, np.mean(np.abs(fup_none[:, -1, lat_rg, m])**2, axis=-1), label='none', lw=2)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power')
plt.title(f'Power $u_\\phi-$, $\\lambda\\in$ [{min(abs(lat[lat_rg]))}-{max(abs(lat[lat_rg]))}]$^\\circ$, m={m}')
plt.legend()
plt.ylim(bottom=0)
plt.xlim(-200,0)
plt.grid(True)
plt.tight_layout()
plt.figure(figsize=(6, 6))
plt.plot(freq_sh, np.mean(np.abs(fupp_new[:, -1, lat_rg, m])**2, axis=-1), label='new', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupp_old[:, -1, lat_rg, m])**2, axis=-1), label='old', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupp_old2[:, -1, lat_rg, m])**2, axis=-1), label='old2', lw=2)
# plt.plot(freq_sh, np.mean(np.abs(fup_none[:, -1, lat_rg, m])**2, axis=-1), label='none', lw=2)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power')
plt.title(f'Power $u_\\phi+$, $\\lambda\\in$ [{min(abs(lat[lat_rg]))}-{max(abs(lat[lat_rg]))}]$^\\circ$, m={m}')
plt.legend()
plt.ylim(bottom=0)
plt.xlim(-200,0)
plt.grid(True)
plt.tight_layout()

# %%
#### %matplotlib tk
m =1  # azimuthal wavenumber
lat_rg = (abs(lat)>=60) & (abs(lat)<=72.5)
plt.figure(figsize=(6, 6))
plt.plot(freq_sh, np.mean(np.abs(fupm_new[:, -1, lat_rg, m])**2, axis=-1), label='new', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupm_old[:, -1, lat_rg, m])**2, axis=-1), label='old', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupm_old2[:, -1, lat_rg, m])**2, axis=-1), label='old2', lw=2)
# plt.plot(freq_sh, np.mean(np.abs(fup_none[:, -1, lat_rg, m])**2, axis=-1), label='none', lw=2)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power')
plt.title(f'Power $u_\\phi-$, $\\lambda\\in$ [{min(abs(lat[lat_rg]))}-{max(abs(lat[lat_rg]))}]$^\\circ$, m={m}')
plt.legend()
plt.ylim(bottom=0)
plt.xlim(-200,0)
plt.grid(True)
plt.tight_layout()
plt.figure(figsize=(6, 6))
plt.plot(freq_sh, np.mean(np.abs(fupp_new[:, -1, lat_rg, m])**2, axis=-1), label='new', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupp_old[:, -1, lat_rg, m])**2, axis=-1), label='old', lw=2)
plt.plot(freq_sh, np.mean(np.abs(fupp_old2[:, -1, lat_rg, m])**2, axis=-1), label='old2', lw=2)
# plt.plot(freq_sh, np.mean(np.abs(fup_none[:, -1, lat_rg, m])**2, axis=-1), label='none', lw=2)
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power')
plt.title(f'Power $u_\\phi+$, $\\lambda\\in$ [{min(abs(lat[lat_rg]))}-{max(abs(lat[lat_rg]))}]$^\\circ$, m={m}')
plt.legend()
plt.ylim(bottom=0)
plt.xlim(-200,0)
plt.grid(True)
plt.tight_layout()

# %%
nu, m = -88-1j*1e-4, 1  # frequency and azimuthal wavenumber
mode = (np.exp(1j*(m*np.deg2rad(lon)[None,None,:]-2*np.pi*nu*1e-9*t_sec[:,None,None])).real * np.nan_to_num(abs(lat)/lat)[None,:,None])[:,None,:,:]*2
mode += np.random.normal(0,20,size=mode.shape)  # Adding noise for demonstration
window = up/up
# window = (window+window[:,:,::-1])/2.
# mode = (mode + mode[:,:,::-1])/2. ## SYMMETRY
mode_window = mode * window
mode_window_nonan = np.nan_to_num(mode_window)

# %%
plt.pcolormesh(lon, lat, window[0,0])
np.nanmean(window[0,0])

# %%
plt.pcolormesh(lon, lat, (mode[0,r_idx]))
plt.colorbar()

# %%
fp_og = calculate_fft_custom_window(mode, '-', 'none')
fp_new = calculate_fft_custom_window(mode_window, '-', 'new')
fp_old2 = calculate_fft_custom_window(mode_window, '-', 'old2')
fp_none = calculate_fft_custom_window(mode_window, '-', 'none')
fp_old = calculate_fft_custom_window(mode_window, '-', 'old')

f_og = calculate_fft_custom_window(mode, '+', 'none')
f_new = calculate_fft_custom_window(mode_window, '+', 'new')
f_old2 = calculate_fft_custom_window(mode_window, '+', 'old2')
f_none = calculate_fft_custom_window(mode_window, '+', 'none')
f_old = calculate_fft_custom_window(mode_window, '+', 'old')

freq = calculate_frequency(up.shape[0], dtt)

# %%
filtr = 20
freq_bkg = freq_filter(freq, [nu.real-200,nu.real-filtr]) | freq_filter(freq, [nu.real+filtr,nu.real+200])
B_sim = np.sqrt(np.median(abs(fp_old2[freq_bkg,r_idx,:,m])**2, axis=0))

plt.plot(lat, B_sim)

# %%
for lmin, lmax in [(0, 30), (60, 75), (75, 85)]:
    lat_foc = (abs(lat)>=lmin) & (abs(lat)<=lmax)
    plt.figure()
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(fp_og[:,r_idx,lat_foc,m]), axis=1), axes=0), 'b-', label='Original+')
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(fp_new[:,r_idx,lat_foc,m]), axis=1), axes=0), 'g-', label='new+')
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(fp_old2[:,r_idx,lat_foc,m]), axis=1), axes=0), 'm-', label='old2+')
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(fp_old[:,r_idx,lat_foc,m]), axis=1), axes=0), 'c-', label='old+')
    plt.xlim(-80+nu.real,80+nu.real)
    plt.title(f'Power, $\\lambda\\in$ [{min(abs(lat[lat_foc]))}-{max(abs(lat[lat_foc]))}]$^\\circ$, m={m}')
    plt.legend()
    plt.ylim(bottom=0)

# %%
for lmin, lmax in [(0, 30), (60, 75), (75, 85)]:
    lat_foc = (abs(lat)>=lmin) & (abs(lat)<=lmax)
    plt.figure()
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(f_og[:,r_idx,lat_foc,m]), axis=1), axes=0), 'b--', label='Original')
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(f_new[:,r_idx,lat_foc,m]), axis=1), axes=0), 'g--', label='new')
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(f_old2[:,r_idx,lat_foc,m]), axis=1), axes=0), 'm--', label='old2')
    plt.plot(np.fft.fftshift(freq), np.fft.fftshift(np.mean(abs(f_old[:,r_idx,lat_foc,m]), axis=1), axes=0), 'c--', label='old')
    plt.xlim(-80+nu.real,80+nu.real)
    plt.title(f'Power, $\\lambda\\in$ [{min(abs(lat[lat_foc]))}-{max(abs(lat[lat_foc]))}]$^\\circ$, m={m}')
    plt.legend()
    plt.ylim(bottom=0)

# %%
# freq_filt_idx = freq_filter(freq, [-2000,2000])
freq_filt_idx = np.ones_like(freq, dtype=bool)
lat_lims = [-60,60]  # Define latitude limits for thls=e mask
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=1)
for sttr,ff in zip(['true+','none+','new+','old2+','old+'],[fp_og, fp_none, fp_new, fp_old2, fp_old]):
    time_dep, singular_values = find_time_dependence(ff, freq_filt_idx, lat_impt, m, r_idx)
    up_ef, efx_arr = project_time_dependence(ff, freq_filt_idx, time_dep, m)
    plt.plot(lat, abs(up_ef)[-1], label=sttr)
plt.legend()
plt.axvline(max(lat_lims), color='k', linestyle='--')
plt.axvline(min(lat_lims), color='k', linestyle='--')
plt.axvline(85, color='k', linestyle=':', alpha=0.5)
plt.axvline(-85, color='k', linestyle=':', alpha=0.5)
plt.ylim(0,4)

# %%
# freq_filt_idx = freq_filter(freq, [-2000,2000])
freq_filt_idx = np.ones_like(freq, dtype=bool)
lat_lims = [-60,60]  # Define latitude limits for the mask
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=1)
for sttr,ff in zip(['true','none','new','old2','old'],[f_og, f_none, f_new, f_old2, f_old]):
    time_dep, singular_values = find_time_dependence(ff, freq_filt_idx, lat_impt, m, r_idx)
    up_ef, efx_arr = project_time_dependence(ff, freq_filt_idx, time_dep, m)
    plt.plot(lat, abs(up_ef)[-1], label=sttr)
plt.legend()
plt.axvline(max(lat_lims), color='k', linestyle='--')
plt.axvline(min(lat_lims), color='k', linestyle='--')
plt.axvline(85, color='k', linestyle=':', alpha=0.5)
plt.axvline(-85, color='k', linestyle=':', alpha=0.5)
plt.ylim(0,4)

# %% [markdown]
# # Part two

# %%
import numpy as np
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats,
                                       find_time_dependence, gen_lat_mask,
                                       project_time_dependence, read_flowmaps)
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
t_sec = t*365.25*24*3600
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
nu, m = -88, 1  # frequency and azimuthal wavenumber
mode = (np.exp(1j*(m*np.deg2rad(lon)[None,None,:]-2*np.pi*nu*1e-9*t_sec[:,None,None])).real * np.ones_like(lat)[None,:,None])[:,None,:,:]*2
window = up/up
mode_window = mode * window
mode_halftime = mode.copy()
mode_halftime[int(nt/2):,:,:,:] = np.nan
mode_window_halftime = mode_halftime * window

# %%
fm = calculate_fft_custom_window(mode, 'none', 'new')
fmw = calculate_fft_custom_window(mode_window, 'none', 'new')
fmh = calculate_fft_custom_window(mode_halftime, 'none', 'new')
fmwh = calculate_fft_custom_window(mode_window_halftime, 'none', 'new')
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

# %%
lat_eq = (abs(lat)<=30)

plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fm[:, r_idx, lat_eq, m])**2, axis=1), axes=0), 'b-', label='Original')
plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fmw[:, r_idx, lat_eq, m])**2, axis=1), axes=0), 'g-', label='Windowed')
plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fmh[:, r_idx, lat_eq, m])**2, axis=1), axes=0), 'r-', label='Halftime NaN')
plt.plot(freq_sh, np.fft.fftshift(np.nanmean(abs(fmwh[:, r_idx, lat_eq, m])**2, axis=1), axes=0), 'k-', label='Windowed + Halftime NaN')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Power')
plt.title(f'Power $u_\\phi$, m={m}')
plt.legend()
plt.ylim(bottom=0)
plt.xlim(-200,0)

# %%
# freq_filt_idx = freq_filter(freq, [-2000,2000])
freq_filt_idx = np.ones_like(freq, dtype=bool)
lat_lims = [-60,60]  # Define latitude limits for the mask
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=1)
for sttr,ff in zip(['Original','Windowed','Halftime NaN','Windowed + Halftime NaN'],[fm, fmw, fmh, fmwh]):
    time_dep, singular_values = find_time_dependence(ff, freq_filt_idx, lat_impt, m, r_idx)
    up_ef, efx_arr = project_time_dependence(ff, freq_filt_idx, time_dep, m)
    plt.plot(lat, abs(up_ef)[-1], label=sttr)
plt.legend()
plt.axvline(max(lat_lims), color='k', linestyle='--')
plt.axvline(min(lat_lims), color='k', linestyle='--')
plt.axvline(85, color='k', linestyle=':', alpha=0.5)
plt.axvline(-85, color='k', linestyle=':', alpha=0.5)
plt.ylim(0,4)
