# %%

import numpy as np
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from inertial_mode import *
import glob

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%

ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
this_eq_m = []
this_eq_nu = []
this_eq_gamma = []
this_eq_gammaerrup = []
this_eq_gammaerrlo = []
this_eq_u = []
gl, gu = [], []
for f in ffiles:
    data = np.load(f)
    m = data['m']
    nu0 = data['nu0']
    gamma = data['gamma']
    (l, u) = data['gamma_err']
    if data['modetype'] == 'ER$+$':
        this_eq_m.append(m)
        this_eq_nu.append(nu0)
        this_eq_gamma.append(gamma)
        this_eq_u.append(np.nanmax(abs(data['ut_sm'])))
        this_eq_gammaerrlo.append(l)
        this_eq_gammaerrup.append(u)

this_eq_sort = np.argsort(this_eq_m)
this_eq_m = np.array(this_eq_m)[this_eq_sort]
this_eq_nu = np.array(this_eq_nu)[this_eq_sort]
this_eq_gamma = np.array(this_eq_gamma)[this_eq_sort]
this_eq_u = np.array(this_eq_u)[this_eq_sort]
this_eq_gammaerrlo = np.array(this_eq_gammaerrlo)[this_eq_sort]
this_eq_gammaerrup = np.array(this_eq_gammaerrup)[this_eq_sort]

# %%
### Lekshmi2026
lekshmi_m = np.arange(3, 14)
lekshmi_gamma     = [9.2, 18.1, 22.9, 31.7, 24.7, 35.8, 60.6, 76.2, 77.8, 48.4, 120.9]
lekshmi_upper_err = [2.4, 4.3, 9.5, 8.5, 5.3, 6.6, 10.7, 15.0, 15.3, 11.9, 32.2]
lekshmi_lower_err = [2.8, 3.9, 8.8, 7.9, 4.8, 6.2, 10.1, 13.2, 14.2, 8.7, 28.2]

# %%

plt.figure(figsize=(5, 4))
Omega = 456
thoery_gamma = lambda E: 2 * E * Omega * (this_eq_m * (this_eq_m + 1) - 2)
plt.plot(this_eq_m, this_eq_gamma, 'o-', color='r', label='This work')
plt.errorbar(this_eq_m, this_eq_gamma, yerr=[this_eq_gammaerrlo, this_eq_gammaerrup], fmt='none', ecolor='r', alpha=0.5, capsize=2, zorder=1)

plt.plot(lekshmi_m, lekshmi_gamma, 'o-', color='b', label='Lekshmi+2026')
plt.errorbar(lekshmi_m, lekshmi_gamma, yerr=[lekshmi_lower_err, lekshmi_upper_err], fmt='none', ecolor='b', alpha=0.5, capsize=2, zorder=1)

plt.plot(this_eq_m, thoery_gamma(4e-4), '-', color='k', label='$2E\Omega(m(m+1)-2)\Omega_\mathrm{ref}$')##E=4e-4
plt.legend(framealpha=1)
plt.xlabel('Azimuthal order, $m$')
plt.ylabel('Mode linewidth, $\\Gamma$ (nHz)')
plt.xticks(this_eq_m)
plt.gca().tick_params(which='minor', bottom=False, top=False)
# plt.gca().tick_params(which='major', axis='both',)

plt.savefig('/scratch/seismo/mandowara/2025_07/gamma_m.pdf', dpi=100, bbox_inches='tight')
plt.show()
# %%
