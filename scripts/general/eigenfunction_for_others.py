"""Extract a single inertial-mode eigenfunction from ring-diagram flow maps.

Worked example / entry point for new users. Edit the parameter block marked
``==> parameters <==`` below, then run::

    python scripts/general/eigenfunction_for_others.py

Requires the package to be installed (``pip install -e .``) and the flow-map
data to be reachable; see docs/data.md.
"""

# %%
import numpy as np
from inertial_mode.config import GLOBAL_HS_FITS_2024, OTHERS_DIR
from inertial_mode.pipeline_v2 import (apply_rotation_factor,
                                       calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       concatenate_fourier_transforms,
                                       expand_grid_all_lats,
                                       find_rotation_factor,
                                       find_time_dependence, freq_filter,
                                       gen_lat_mask, get_eigenfunction_2d,
                                       project_time_dependence, read_flowmaps,
                                       trim_empty_lats)
from astropy.io import fits
import matplotlib.pyplot as plt

# %%
dataset  = 'hmi_rda_05_new_300' # dataset name

# %%
# reading data
r_idx       = -1 # index of the radius to use
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
up, ut, t = up[t<2020.8], ut[t<2020.8], t[t<2020.8]

nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
## high res diffrot profile for critical latitude
infile = f'{GLOBAL_HS_FITS_2024}'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx]))

# %%
# frequency calculation
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

# symmetry
# calculate FFT
ac_type = 'old'
fupm = calculate_fft_custom_window(up, '-', ac_type)
futm = calculate_fft_custom_window(ut, '-', ac_type)
fupp = calculate_fft_custom_window(up, '+', ac_type)
futp = calculate_fft_custom_window(ut, '+', ac_type)

lat_val = trim_empty_lats(up)

# %%
# ==> parameters <==
lat_lims = [-85, 85] # latitude limits for the SVD analysis, Preferred ranges: HL modes: [-85,85]; other modes: [-72.5,72.5]
m    = 1    # longitudinal wavenumber
comp = 'p-' # 'p' or 't' for u_phi or u_theta, respectively | '-' or '+' for anti-symmetric or symmetric modes | 'p+' and 't-' are equivalent, as are 'p-' and 't+'
filtr= 2*8.5   # frequency filter range, in nHz
nu0  = -88.63  # central frequency
freq_filt = [nu0-filtr, nu0+filtr]
freq_filt_idx = freq_filter(freq, freq_filt)
fname = f'{OTHERS_DIR}/{dataset}_{m}_{comp}_{np.round(nu0)}_{lat_lims[1]}.npz' # output file name

# selecting the spectra to focus on
if   (comp=='t+') | (comp=='p-'):
    fup, fut = fupm, futp
    sym = '+'
elif (comp=='t-') | (comp=='p+'):
    fup, fut = fupp, futm
    sym = '-'

# %%
plt.figure()
pp = np.fft.fftshift(np.abs(fup[:,-1,:,m])**2, axes=0) * u_factor
plt.pcolormesh(freq_sh, lat, pp.T, shading='auto', cmap='Greys', rasterized=True, vmin=0, vmax=np.nanmax(pp[freq_filt_idx]))
plt.colorbar(label='Power')
plt.title(f'{dataset} {m} {comp} uphi nHz')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude (deg)')
plt.xlim(nu0-150, nu0+150)
plt.ylim(-90, 90)
plt.axvline(nu0-filtr, color='r', ls='--', lw=1.5)
plt.axvline(nu0+filtr, color='r', ls='--', lw=1.5)
plt.axhline(lat_lims[0], color='r', ls='--', lw=1.5, alpha=0.5)
plt.axhline(lat_lims[1], color='r', ls='--', lw=1.5, alpha=0.5)

plt.figure()
pt = np.fft.fftshift(np.abs(fut[:,-1,:,m])**2, axes=0) * u_factor
plt.pcolormesh(freq_sh, lat, np.fft.fftshift(np.abs(fut[:,-1,:,m])**2, axes=0).T * u_factor, shading='auto', cmap='Greys', rasterized=True, vmin=0, vmax=np.nanmax(pt[freq_filt_idx]))
plt.colorbar(label='Power')
plt.title(f'{dataset} {m} {comp} utheta nHz')
plt.xlabel('Frequency (nHz)')
plt.ylabel('Latitude (deg)')
plt.xlim(nu0-150, nu0+150)
plt.ylim(-90, 90)
plt.axvline(nu0-filtr, color='r', ls='--', lw=1.5)
plt.axvline(nu0+filtr, color='r', ls='--', lw=1.5)
plt.axhline(lat_lims[0], color='r', ls='--', lw=1.5, alpha=0.5)
plt.axhline(lat_lims[1], color='r', ls='--', lw=1.5, alpha=0.5)

# %%
# frequency filter
crit_lat = latMesh[np.argmin(np.abs(m*(om[r_index]-456.1)-nu0))]
print(m, comp, nu0, freq_filt)

# eigenfunction calculation
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=2)
time_dep, singular_values = find_time_dependence(concatenate_fourier_transforms([fup, fut]), freq_filt_idx, lat_impt, m, r_idx)
up_ef, efp_arr = project_time_dependence(fup, freq_filt_idx, time_dep, m)
ut_ef, eft_arr = project_time_dependence(fut, freq_filt_idx, time_dep, m)

#
rotation_factor = find_rotation_factor(ut_ef, lat, lat_anchor)
up_ef = apply_rotation_factor(up_ef, rotation_factor)
ut_ef = apply_rotation_factor(ut_ef, rotation_factor)
ut_ef2d = get_eigenfunction_2d(ut_ef[r_idx], m ,lon)
up_ef2d = get_eigenfunction_2d(up_ef[r_idx], m ,lon)
qxy = np.mean(ut_ef2d * up_ef2d, axis=-1)

vort, div = calculate_vort_and_div_shtns(up_ef2d[None,None], ut_ef2d[None,None], 90.-lat, lon, 30, 30)

# save results
np.savez(fname, up_ef=up_ef, ut_ef=ut_ef, lat=lat, lon=lon, qxy=qxy, time_dep=time_dep, s=singular_values, freq_bins=freq[freq_filt_idx], t=t, nu0=nu0, filtr=filtr, crit_lat=crit_lat, ut_ef2d=ut_ef2d, up_ef2d=up_ef2d, vort=vort, div=div)
print(fname, 'saved!')

# %%
plt.plot(lat, up_ef[-1].real)
plt.plot(lat, up_ef[-1].imag)

plt.plot(lat, 0.5* (up_ef[-1].real*ut_ef[-1].real + up_ef[-1].imag*ut_ef[-1].imag), label='rs')

# %%
