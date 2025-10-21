# %%
# plots for paper, import packages
# plot_new_test.ipynb

import numpy as np
from inertial_mode import *
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
from numpy.polynomial.legendre import Legendre
from scipy.ndimage import gaussian_filter
from astropy.io import fits
import glob
plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%
# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'#'gong_rda_15_new'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
# lmmax = 30
# sh = shtns.sht(lmmax, lmmax)
# up_spht, ut_spht = calculate_spht_shtns(up, ut, colat, lon, lmmax)
# ftempx = np.fft.fft(up_spht[:,r_idx], axis=0)
# ftempy = np.fft.fft(ut_spht[:,r_idx], axis=0)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
colat_rad = np.deg2rad(90-lat)
lat_val = abs(lat)<= 85.

# %%
n_split = 50
# upp = (np.nan_to_num(up) + np.nan_to_num(up)[:,:,::-1]) / 2.0  # average with the opposite hemisphere
upp = (up + up[:,:,::-1]) / 2.0  # average with the opposite hemisphere
osc = np.nanmean(upp, axis=(1,3))-np.nanmean(upp, axis=(0,1,3))[None]
osc = gaussian_filter(osc, sigma=1.5, axes=0)
dosc = np.gradient(osc, t*365.25*86400, axis=0)
osc_c = np.array_split(osc, n_split, axis=0)
osc_c = np.asarray([np.nanmedian(o, axis=0) for o in osc_c])
dosc_c = np.array_split(dosc, n_split, axis=0)
dosc_c = np.asarray([np.nanmedian(o, axis=0) for o in dosc_c])
t_c = np.array_split(t, n_split)
t_c = np.asarray([np.nanmedian(t, axis=0) for t in t_c])

# %%
# ffiles = glob.glob('/scratch/seismo/mandowara/2025_06/mc_old_72.5_SFF_gamma_novd/hmi_rda_05_new_300*.npz')
ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
RS = 0
Rsun = 6.96e8  # radius of the sun in meters

for f in ffiles:
    data = np.load(f)
    # rs_all = data['rs_all']
    rs_all = data['rs_sm_mavg']
    RS += rs_all

# t_cm = data['t_cm']
t_cm = data['t_cm_mavg']
n_split = len(t_cm)

### duphi/dt = (-1/r)(2 cot_theta RS + dRS/dtheta)

RS_grad = np.zeros((n_split, nlat))
for j in range(n_split):
    RS_coeff = legendre_coefficients(np.cos(colat_rad), RS[j], 37)
    dRS_coeff = np.polynomial.legendre.Legendre(RS_coeff).deriv()
    RS_grad[j,lat_val] = (-1/(Rsun*r[r_idx]))*(2*RS[j]/np.tan(colat_rad)+dRS_coeff(np.cos(colat_rad)))[lat_val]
    print(RS_coeff)

# %%
fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)

axs[0,0].set_ylim(-90,90)

_vm = np.nanmax(np.abs(osc_c))
axs[0,0].pcolormesh(t_c, lat, osc_c.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[0,0].set_title('Torsional Oscillation')
axs[0,0].set_ylabel('Latitude (deg)')
plt.colorbar(axs[0,0].collections[0], ax=axs[0,0], orientation='vertical', label='Torsional Oscillation (m/s)')

_vm = np.nanmax(np.abs(dosc_c))
axs[0,1].pcolormesh(t_c, lat, dosc_c.T, cmap='bwr', shading='auto', rasterized=True, vmin=-1e-6, vmax=1e-6)
axs[0,1].set_title('Torsional Oscillation Gradient')
# axs[0,1].set_xlabel('Time (years)')
plt.colorbar(axs[0,1].collections[0], ax=axs[0,1], orientation='vertical', label='Gradient (m/s$^2$)')

_vm = np.nanmax(np.abs(RS))
axs[1,0].pcolormesh(t_cm, lat, RS.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[1,0].set_title('Reynolds Stress')
axs[1,0].set_ylabel('Latitude (deg)')
axs[1,0].set_xlabel('Time (years)')
# axs[1,0].set_xticks()
plt.colorbar(axs[1,0].collections[0], ax=axs[1,0], orientation='vertical', label='Reynolds Stress (m$^2$/s$^2$)')

_vm = np.nanmax(np.abs(RS_grad))
axs[1,1].pcolormesh(t_cm, lat, RS_grad.T, cmap='bwr', shading='auto', rasterized=True, vmin=-1e-6, vmax=1e-6)
axs[1,1].set_title('Reynolds Stress Gradient')
axs[1,1].set_xlabel('Time (years)')
plt.colorbar(axs[1,1].collections[0], ax=axs[1,1], orientation='vertical', label='Gradient (m/s$^2$)')

plt.tight_layout()
plt.show()


# %%
r_idx = -1
inp= '/scratch/seismo/mandowara/HMIRDA05'
lon_stony= np.load(inp+'/metadata.npz')['loncm']
lat = np.load(inp+'/metadata.npz')['lat']
t = np.load(inp+'/metadata.npz')['t_mid_dec']

up_stony = fits.getdata(inp+'/BBux_stony_intp.fits')
up_stony, lat, colat = expand_grid_all_lats(up_stony, lat)
colat_rad = np.deg2rad(colat)
nt = up_stony.shape[0]

up_stony = (up_stony+up_stony[:,:,::-1])/2.
osc = np.nanmean(up_stony, axis=(1,3))-np.nanmean(up_stony, axis=(0,1,3))[None]
osc = gaussian_filter(osc, sigma=1.5, axes=0)

DT = 3840; dt = 960
j = 0
osc_bin = []
t_cm = []
while(True):
    if (j*dt+ DT)>len(up_stony):
        break
    osc_bin.append(np.nanmean(osc[j*dt:j*dt+ DT], axis=0))
    t_cm.append(np.nanmean(t[j*dt:j*dt+ DT]))
    j += 1
osc_bin = np.asarray(osc_bin)
t_cm = np.asarray(t_cm)

osc_bin_sm = gaussian_filter(osc_bin, sigma=1.5, axes=0)
dosc_bin_sm = np.gradient(osc_bin_sm, t_cm*365.25*86400, axis=0)

# %%
plt.figure(figsize=(8,6))
plt.pcolormesh(t_cm, lat, osc_bin.T, cmap='bwr', vmin=-4, vmax=4)
plt.title('Longitudally averaged zonal flows')
plt.colorbar(label='[m/s]')
plt.ylim(-90,90)
plt.ylabel('Latitude (deg)')
plt.xlabel('Time (years)')
plt.tight_layout()
# osc_bin_sim_grad = np.gradient(osc_bin,t_cm*365.25*86400,axis=0)


plt.figure(figsize=(8,6))
plt.pcolormesh(t_cm, lat, (dosc_bin_sm).T, cmap='bwr', vmin=-8e-8, vmax=8e-8)
plt.title('Time derivative of zonal flows')
plt.colorbar(label='[m/s$^2$]')
plt.ylabel('Latitude (deg)')
plt.xlabel('Time (years)')
plt.ylim(-90,90)
plt.tight_layout()



# %%

import glob
import numpy as np
import matplotlib.pyplot as plt
from inertial_mode import *

rs_sum = 0
FILES = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
for f in FILES:
    data = np.load(f)
    lon = data['lon']
    lat = data['lat']
    rs_sum += data['rs_sm_mavg']
    t_cm = data['t_cm_mavg']

plt.figure(figsize=(8,6))
plt.pcolormesh(t_cm, lat, rs_sum.T, cmap='bwr')
plt.colorbar(label='Total Reynolds stress, $Q_{\\theta\\phi}$, (m/s)$^2$')
plt.ylim(-90,90)
plt.ylabel('Latitude (deg)')
plt.xlabel('Time (years)')
plt.tight_layout()
Rsun = 695700000  # Radius of the Sun in meters

lat_val = abs(lat) <= 80
colat_rad = np.deg2rad(90-lat)
rs_grad = np.zeros_like(rs_sum)
for j,rs in enumerate(rs_sum):
    rs_coeff = legendre_coefficients(np.cos(colat_rad)[lat_val], rs[lat_val]*(np.sin(colat_rad)[lat_val])**2, 13)
    drs_coeff = np.polynomial.legendre.Legendre(rs_coeff).deriv()
    rs_grad[j,lat_val] = drs_coeff(np.cos(colat_rad)[lat_val])/ (np.sin(colat_rad)[lat_val]**2 * Rsun)
# rs_grad = np.gradient(rs_sum*np.sin(colat_rad), colat_rad, axis=1) * (1/(Rsun*np.sin(colat_rad)))
### rs_grad = rs_grad - np.nanmean(rs_grad, axis=0)[None]
lat_val = abs(lat)<=80
plt.figure(figsize=(8,6))
plt.ylabel('Latitude (deg)')
plt.xlabel('Time (years)')
plt.pcolormesh(t_cm, lat[lat_val], (rs_grad[:,lat_val]).T, cmap='bwr', vmin=-8e-7, vmax=8e-7)#, vmin=-2.5e-7, vmax=2.5e-7)
plt.colorbar(label='Latitudinal derivative of Reynolds stress(m/s$^2$)')
plt.ylim(-90,90)
plt.tight_layout()

# %%
rs = 0.
kh = 0.
for f in FILES:
    data = np.load(f)
    lon = data['lon']
    lat = data['lat']
    rs += data['rs']
    # kh += data['kh']

plt.figure(figsize=(7,5))
plt.plot(lat, rs, 'k.-', markersize=1)
plt.xlabel('Latitude (deg)')
plt.xlim(-80,80)
plt.axhline(0, color='k', lw=1, ls='--', alpha=0.5)
plt.ylabel('Total Reynolds stress (m/s)$^2$')
plt.tight_layout()

rs_coeffall = legendre_coefficients(np.cos(colat_rad), rs*np.sin(colat_rad), 15)
drs_coeffall = np.polynomial.legendre.Legendre(rs_coeffall).deriv()
rs_gradall = drs_coeffall(np.cos(colat_rad))/ (np.sin(colat_rad) * Rsun)

plt.figure(figsize=(7,5))
plt.plot(lat[lat_val], rs_gradall[lat_val]*(365.25*24*3600), 'k.-', markersize=1)
plt.xlabel('Latitude (deg)')
plt.xlim(-80,80)
plt.axhline(0, color='k', lw=1, ls='--', alpha=0.5)
plt.ylabel('Reynolds stress acceleration \n (m/s per year)')
plt.tight_layout()

plt.figure(figsize=(7,5))
plt.plot(lat[lat_val], rs_gradall[lat_val]*(365.25*24*3600), 'k.-', markersize=1)
plt.xlabel('Latitude (deg)')
plt.xlim(-80,80)
plt.axhline(0, color='k', lw=1, ls='--', alpha=0.5)
plt.ylabel('Reynolds stress acceleration \n (m/s per year)')
plt.tight_layout()
plt.ylim(-15,11)
plt.minorticks_on()
plt.grid(True, which='major', linestyle='--', linewidth=0.5)

# plt.figure(figsize=(7,5))
# plt.plot(lat, kh, 'k.-', markersize=1)
# plt.xlabel('Latitude (deg)')
# plt.xlim(-80,80)
# plt.axhline(0, color='k', lw=1, ls='--', alpha=0.5)
# plt.ylabel('Total Kinetic helicity (1/s)$^2$')
# plt.tight_layout()

# %%
rs_eq = 0.
for f in FILES:
    data = np.load(f)
    lon = data['lon']
    lat = data['lat']
    if np.max(data['rs'])<=1.5:
        rs_eq += data['rs']
    # kh += data['kh']

plt.figure(figsize=(7,5))
plt.plot(lat, rs_eq, 'k.-', markersize=1)
plt.xlabel('Latitude (deg)')
plt.xlim(-65,65)
# plt.axhline(0, color='k', lw=1, ls='--', alpha=0.5)
plt.ylabel('Total Reynolds stress (m/s)$^2$')
plt.tight_layout()
plt.grid(True, which='major', linestyle='--', linewidth=0.5)

# %%
xtest = np.linspace(-1, 1, 73)
ytest = xtest**2

cc = legendre_coefficients(xtest, ytest, 15)
dd = np.polynomial.legendre.Legendre(cc).deriv()

plt.plot(xtest, dd(xtest), 'k.-', markersize=1)
plt.axvline(np.cos(np.deg2rad(10)))
plt.ylim(-5,5)
