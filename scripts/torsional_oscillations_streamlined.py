# %%

import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from scipy.ndimage import gaussian_filter
from astropy.io import fits
from inertial_mode import *

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True


# %%

r_idx = -1
inp= '/scratch/seismo/mandowara/HMIRDA05'
lon_stony= np.load(inp+'/metadata.npz')['loncm']
lat = np.load(inp+'/metadata.npz')['lat']
t = np.load(inp+'/metadata.npz')['t_mid_dec']
r = np.load(inp+'/metadata.npz')['r']

up_stony = fits.getdata(inp+'/BBux_stony_intp.fits')
up_stony, lat, colat = expand_grid_all_lats(up_stony, lat)
up_stony[...,abs(lon_stony)>30] = np.nan
colat_rad = np.deg2rad(colat)
nt, nr, nlat, nlon = up_stony.shape
up_stony = up_stony[:,r_idx][:,None]
lat_val = abs(lat)<=85.


# %%

ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
RS = 0
Rsun = 6.96e8  # radius of the sun in meters

for f in ffiles:
    data = np.load(f)
    # rs_all = data['rs_all']
    rs_all = data['rs_sm_mavg']
    RS += rs_all
RS[:, ~lat_val] = np.nan

t_cm = data['t_cm_mavg']
n_split = len(t_cm)

### duphi/dt = (-1/r)(2 cot_theta RS + dRS/dtheta)

RS_grad = np.zeros((n_split, nlat))
for j in range(n_split):
    # RS_coeff = legendre_coefficients(np.cos(colat_rad), RS[j], 37)
    # dRS_coeff = np.polynomial.legendre.Legendre(RS_coeff).deriv()
    # RS_grad[j,lat_val] = (-1/(Rsun*r[r_idx]))*(2*RS[j]/np.tan(colat_rad)+dRS_coeff(np.cos(colat_rad)))[lat_val]
    RS_grad[j] = np.gradient(RS[j]*(np.sin(colat_rad))**2, colat_rad, edge_order=1)/((np.sin(colat_rad))**2 *Rsun*r[r_idx])


# %%

# up_stony = (up_stony + up_stony[:,:,::-1])/2.
osc = np.nanmean(up_stony, axis=(1,3))-np.nanmean(up_stony, axis=(0,1,3))[None]

def gaussian_filter_nan(data, sigma, axes):
    data_nan = np.isnan(data)
    data[data_nan] = 0
    filtered_data = gaussian_filter(data, sigma=sigma, axes=axes)
    norm = gaussian_filter((~data_nan).astype(float), sigma=sigma, axes=axes)
    filtered_data[norm>0] /= norm[norm>0]
    filtered_data[norm==0] = np.nan
    return filtered_data

osc_sm1 = np.zeros_like(osc)
for i, f1 in enumerate(osc):
    f1_sm = project_onto_legendre_yash_1c(f1, lat, symmetry='+', percentile=0.95)[0]
    osc_sm1[i] = f1_sm.real
osc_sm1[:, ~lat_val] = np.nan
osc_sm = gaussian_filter_nan(osc_sm1, sigma=20, axes=0)
# osc_sm = gaussian_filter(osc, sigma=(10,1), axes=(0,1))
dosc_sm = np.gradient(osc_sm, t*365.25*86400, axis=0, edge_order=2)

DT = 3840; dt = 960
j = 0
osc_bin = []
dosc_bin = []
# t_cm = []
while(True):
    if (j*dt+ DT)>len(up_stony):
        break
    osc_bin.append(np.nanmean(osc_sm[j*dt:j*dt+ DT], axis=0))
    dosc_bin.append(np.nanmean(dosc_sm[j*dt:j*dt+ DT], axis=0))
    # t_cm.append(np.nanmean(t[j*dt:j*dt+ DT]))
    j += 1
osc_bin = np.asarray(osc_bin)
dosc_bin = np.asarray(dosc_bin)
# t_cm = np.asarray(t_cm)

# %%

osc_bin_sm = gaussian_filter(osc_bin, sigma=1.5, axes=0)
dosc_bin_sm = np.gradient(osc_bin_sm, t_cm*365.25*86400, axis=0)

# %%

fig, axs = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
axs = axs.ravel()

axs[0].set_ylim(-90,90)

# _vm = np.nanmax(np.abs(osc_bin))
_vm = 4.50
axs[0].pcolormesh(t_cm, lat, 1e9*(osc_bin/(np.sin(colat_rad)*Rsun*2*np.pi)).T, cmap='bwr', shading='auto', rasterized=True)#, vmin=-_vm, vmax=_vm)
axs[0].set_yticks(np.arange(-90,91,30))
axs[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[0].set_title('Zonal Velocity'+'\n'+r'$u_\phi$', pad=20)
axs[0].set_ylabel('Latitude (deg)')
plt.colorbar(axs[0].collections[0], ax=axs[0], orientation='vertical', label='(m/s)')

_vm_der = 8e-8
axs[2].pcolormesh(t_cm, lat, (np.sin(colat_rad)**2 * dosc_bin).T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[2].set_title('Zonal Acceleration'+'\n'+r'$\sin^2\theta\; \frac{\partial u_\phi}{\partial t}$', pad=20)
axs[2].set_xlabel('Time (years)')
axs[2].set_ylabel('Latitude (deg)')
axs[2].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
axs[2].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
plt.colorbar(axs[2].collections[0], ax=axs[2], orientation='vertical', label='(m/s$^2$)')

_vm = np.nanmax(np.abs(RS))
axs[1].pcolormesh(t_cm, lat, RS.T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm, vmax=_vm)
axs[1].set_title('Reynolds Stress'+'\n'+r'$\sum_k Q_{\theta\phi,k}$', pad=20)
plt.colorbar(axs[1].collections[0], ax=axs[1], orientation='vertical', label='(m$^2$/s$^2$)')

axs[3].pcolormesh(t_cm, lat, -(np.sin(colat_rad)**2 * RS_grad).T, cmap='bwr', shading='auto', rasterized=True, vmin=-_vm_der, vmax=_vm_der)
axs[3].set_title('Reynolds Stress Acceleration'+'\n'+r'$- \frac{1}{r} \frac{\partial}{\partial\theta} \left[ \sin^2\theta \sum_k Q_{\theta\phi,k} \right]$', pad=20)
axs[3].set_xlabel('Time (years)')
axs[3].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
plt.colorbar(axs[3].collections[0], ax=axs[3], orientation='vertical', label='(m/s$^2$)')

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/zonalFlows_vs_RS.pdf', bbox_inches='tight')
plt.show()
# %%

## TO DO:
