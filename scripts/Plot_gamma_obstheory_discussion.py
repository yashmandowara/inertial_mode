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

plt.figure(figsize=(5, 4))
Omega = 456
thoery_gamma = lambda E: 2 * E * Omega * (this_eq_m * (this_eq_m + 1) - 2)
plt.plot(this_eq_m, this_eq_gamma, 'o-', color='b', label='Observations')
plt.errorbar(this_eq_m, this_eq_gamma, yerr=[this_eq_gammaerrlo, this_eq_gammaerrup], fmt='none', ecolor='b', alpha=0.5, capsize=2, zorder=1)

plt.plot(this_eq_m, thoery_gamma(4e-4), '-', color='orange', label='2D linear theory')##E=4e-4
plt.legend(framealpha=1)
plt.xlabel('Azimuthal order, $m$')
plt.ylabel('Mode linewidth, $\\Gamma$')
plt.gca().tick_params(which='major', axis='both',)

plt.savefig('/scratch/seismo/mandowara/2025_07/gamma_m.pdf', dpi=100, bbox_inches='tight')
plt.show()
# %%
