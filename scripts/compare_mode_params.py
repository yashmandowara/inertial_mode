# %%
import numpy as np
from inertial_mode import *
import matplotlib.pyplot as plt
import glob
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 100
plt.rcParams['xtick.minor.visible'] = False
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%
g2021_eq_m = np.arange(3,11)
g2021_eq_nu = [-269, -208, -171, -147, -130.7, -110.9, -122, -110]
g2021_eq_gamma = [24, 37, 12, 24, 9.9, 10.6, 12, 24]
g2021_eq_u = [1.5, 1.6, 1.0, 1.3, 1.5, 2.0, 1.1, 1.4]

g2021_hlp_m = [1,2,4,4]
g2021_hlp_nu = [-86.3, -151.1, -294, -245]
g2021_hlp_gamma = [7.8, 30.6, 12, 24]
g2021_hlp_u = [9.8, 3.4, 0.8, 1.1]

g2021_hlm_m = [1,2,3,5,5]
g2021_hlm_nu = [-86, -171, -224.7, -343, -282]
g2021_hlm_gamma = [12, 12, 9.7, 12, 24]
g2021_hlm_u = [2.5, 2.3, 1.8, np.nan, 0.8]

loeptein18_eq_m = np.arange(3,16)
loeptein18_eq_nu = [-259, -194, -157, -129, -112, -90, -86, -75, -75, -59, -40, -56, -47]
loeptein18_eq_gamma = [np.nan, 18, 11, 47, 17, 12, 37, 28, 43, 42, 71, 36, 40]
loeptein18_eq_u = [np.nan]*len(loeptein18_eq_m)

# %%
# plt.plot(g2021_eq_m, g2021_eq_nu, 'o', color='orange', label='ER', markersize=6)
# plt.scatter(g2021_hlp_m, g2021_hlp_nu, c='blue', marker='o', label='HL+', s=36)
# plt.scatter(g2021_hlm_m, g2021_hlm_nu, c='green', marker='o', label='HL-', s=36)
# plt.xlim(0,11)
# plt.ylim(-400, 0)
# plt.xlabel('Azimuthal Order, $m$')
# plt.ylabel('Frequency, $\\nu$ [nHz]')
# plt.minorticks_on()

# %%
ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/*.npz')
this_eq_m = []
this_eq_nu = []
this_eq_gamma = []
this_eq_u = []
this_eq_nuerrup = []
this_eq_nuerrlo = []
this_eq_gammaerrup = []
this_eq_gammaerrlo = []
this_eq_vmaxerr = []

this_hlp_m = []
this_hlp_nu = []
this_hlp_gamma = []
this_hlp_u = []
this_hlp_nuerrup = []
this_hlp_nuerrlo = []
this_hlp_gammaerrup = []
this_hlp_gammaerrlo = []
this_hlp_vmaxerr = []

this_hlm_m = []
this_hlm_nu = []
this_hlm_gamma = []
this_hlm_u = []
this_hlm_nuerrup = []
this_hlm_nuerrlo = []
this_hlm_gammaerrup = []
this_hlm_gammaerrlo = []
this_hlm_vmaxerr = []

for f in ffiles:
    data = np.load(f)
    m = data['m']
    nu0 = data['nu0']
    gamma = data['gamma']
    gamma_err = data['gamma_err']
    nu_err = data['nu_err']
    if data['modetype'] == 'ER$+$':
        this_eq_m.append(m)
        this_eq_nu.append(nu0)
        this_eq_gamma.append(gamma)
        this_eq_u.append(np.nanmax(abs(data['ut_sm'])))
        this_eq_nuerrup.append(nu_err[1])
        this_eq_nuerrlo.append(nu_err[0])
        this_eq_gammaerrup.append(gamma_err[1])
        this_eq_gammaerrlo.append(gamma_err[0])
        this_eq_vmaxerr.append(data['vmax_err'])
    elif data['modetype'] == 'HL$+$':
        this_hlp_m.append(m)
        this_hlp_nu.append(nu0)
        this_hlp_gamma.append(gamma)
        this_hlp_u.append(np.nanmax(abs(data['up_sm'])))
        this_hlp_nuerrup.append(nu_err[1])
        this_hlp_nuerrlo.append(nu_err[0])
        this_hlp_gammaerrup.append(gamma_err[1])
        this_hlp_gammaerrlo.append(gamma_err[0])
        this_hlp_vmaxerr.append(data['vmax_err'])
    elif data['modetype'] == 'HL$-$':
        this_hlm_m.append(m)
        this_hlm_nu.append(nu0)
        this_hlm_gamma.append(gamma)
        this_hlm_u.append(np.nanmax(abs(data['up_sm'])))
        this_hlm_nuerrup.append(nu_err[1])
        this_hlm_nuerrlo.append(nu_err[0])
        this_hlm_gammaerrup.append(gamma_err[1])
        this_hlm_gammaerrlo.append(gamma_err[0])
        this_hlm_vmaxerr.append(data['vmax_err'])

this_eq_sort = np.argsort(this_eq_m)
this_eq_m = np.array(this_eq_m)[this_eq_sort]
this_eq_nu = np.array(this_eq_nu)[this_eq_sort]
this_eq_gamma = np.array(this_eq_gamma)[this_eq_sort]
this_eq_u = np.array(this_eq_u)[this_eq_sort]
this_eq_vmaxerr = np.array(this_eq_vmaxerr)[this_eq_sort]
this_eq_nuerrup = np.array(this_eq_nuerrup)[this_eq_sort]
this_eq_nuerrlo = np.array(this_eq_nuerrlo)[this_eq_sort]
this_eq_gammaerrup = np.array(this_eq_gammaerrup)[this_eq_sort]
this_eq_gammaerrlo = np.array(this_eq_gammaerrlo)[this_eq_sort]

this_hlp_sort = np.argsort(this_hlp_m)
this_hlp_m = np.array(this_hlp_m)[this_hlp_sort]
this_hlp_nu = np.array(this_hlp_nu)[this_hlp_sort]
this_hlp_gamma = np.array(this_hlp_gamma)[this_hlp_sort]
this_hlp_u = np.array(this_hlp_u)[this_hlp_sort]
this_hlp_vmaxerr = np.array(this_hlp_vmaxerr)[this_hlp_sort]
this_hlp_nuerrup = np.array(this_hlp_nuerrup)[this_hlp_sort]
this_hlp_nuerrlo = np.array(this_hlp_nuerrlo)[this_hlp_sort]
this_hlp_gammaerrup = np.array(this_hlp_gammaerrup)[this_hlp_sort]
this_hlp_gammaerrlo = np.array(this_hlp_gammaerrlo)[this_hlp_sort]

this_hlm_sort = np.argsort(this_hlm_m)
this_hlm_m = np.array(this_hlm_m)[this_hlm_sort]
this_hlm_nu = np.array(this_hlm_nu)[this_hlm_sort]
this_hlm_gamma = np.array(this_hlm_gamma)[this_hlm_sort]
this_hlm_u = np.array(this_hlm_u)[this_hlm_sort]
this_hlm_vmaxerr = np.array(this_hlm_vmaxerr)[this_hlm_sort]
this_hlm_nuerrup = np.array(this_hlm_nuerrup)[this_hlm_sort]
this_hlm_nuerrlo = np.array(this_hlm_nuerrlo)[this_hlm_sort]
this_hlm_gammaerrup = np.array(this_hlm_gammaerrup)[this_hlm_sort]
this_hlm_gammaerrlo = np.array(this_hlm_gammaerrlo)[this_hlm_sort]

# %%
fig, ax = plt.subplots(nrows=3, ncols=1, figsize=(5.5,10))



ax[0].plot(this_eq_m, this_eq_nu, 'r-')
# ax[0].errorbar(this_eq_m, this_eq_nu, yerr=[this_eq_nuerrlo, this_eq_nuerrup], fmt='none', ecolor='r', elinewidth=1, capsize=3)
ax[0].scatter(this_eq_m, this_eq_nu, facecolors='r', edgecolors='r', marker='.',s=200)
# ax[0].errorbar(this_hlp_m, this_hlp_nu, yerr=[this_hlp_nuerrlo, this_hlp_nuerrup], fmt='none', ecolor='b', elinewidth=1, capsize=3)
ax[0].scatter(this_hlp_m, this_hlp_nu, facecolors='b', edgecolors='white', marker='.',s=200)
# ax[0].errorbar(this_hlm_m, this_hlm_nu, yerr=[this_hlm_nuerrlo, this_hlm_nuerrup], fmt='none', ecolor='k', elinewidth=1, capsize=3)
ax[0].scatter(this_hlm_m, this_hlm_nu, facecolors='none', edgecolors='k', marker='.',s=200)
ax[0].text(0.02, 0.98, '(a)', transform=ax[0].transAxes, fontsize=14, va='top', ha='left', bbox=dict(facecolor='white', edgecolor='none', alpha=0))
ax[0].set_ylabel(r'$\nu_0$ (nHz)')
ax[0].set_ylim(-400,0)
ax[0].set_xticks(np.arange(1, 14, 1))

ax[1].plot(this_eq_m, this_eq_gamma, 'r-')
ax[1].errorbar(this_eq_m, this_eq_gamma, yerr=[this_eq_gammaerrlo, this_eq_gammaerrup], fmt='none', ecolor='r', elinewidth=1, capsize=3)
ax[1].scatter(this_eq_m, this_eq_gamma, facecolors='r', edgecolors='r', marker='.',s=200)
ax[1].errorbar(this_hlp_m, this_hlp_gamma, yerr=[this_hlp_gammaerrlo, this_hlp_gammaerrup], fmt='none', ecolor='b', elinewidth=1, capsize=3)
ax[1].scatter(this_hlp_m, this_hlp_gamma, facecolors='b', edgecolors='white', marker='.',s=200)
ax[1].errorbar(this_hlm_m, this_hlm_gamma, yerr=[this_hlm_gammaerrlo, this_hlm_gammaerrup], fmt='none', ecolor='k', elinewidth=1, capsize=3)
ax[1].scatter(this_hlm_m, this_hlm_gamma, facecolors='none', edgecolors='k', marker='.',s=200)
ax[1].text(0.02, 0.98, '(b)', transform=ax[1].transAxes, fontsize=14, va='top', ha='left', bbox=dict(facecolor='white', edgecolor='none', alpha=0))
ax[1].set_ylabel(r'$\Gamma$ (nHz)')
ax[1].set_xticks(np.arange(1,14,1))
ax[1].set_ylim(bottom=0)

ax[2].plot(this_eq_m, this_eq_u, 'r-')
# ax[2].errorbar(this_eq_m, this_eq_u, yerr=this_eq_vmaxerr, fmt='none', ecolor='r', elinewidth=1, capsize=3)
ax[2].scatter(this_eq_m, this_eq_u, facecolors='r', edgecolors='r', marker='.', s=200)
# ax[2].errorbar(this_hlp_m, this_hlp_u, yerr=this_hlp_vmaxerr, fmt='none', ecolor='b', elinewidth=1, capsize=3)
ax[2].scatter(this_hlp_m, this_hlp_u, facecolors='b', edgecolors='white', marker='.', s=200)
# ax[2].errorbar(this_hlm_m, this_hlm_u, yerr=this_hlm_vmaxerr, fmt='none', ecolor='k', elinewidth=1, capsize=3)
ax[2].scatter(this_hlm_m, this_hlm_u, facecolors='none', edgecolors='k', marker='.', s=200)
ax[2].text(0.02, 0.98, '(c)', transform=ax[2].transAxes, fontsize=14, va='top', ha='left', bbox=dict(facecolor='white', edgecolor='none', alpha=0))
ax[2].set_xlabel('$m$')
ax[2].set_ylabel(r'$\max||\mathbf{v}||$ (m/s)')
ax[2].set_xticks(np.arange(1,14,1))
ax[2].set_ylim(0,12)

legends = ['ER symmetric $\\zeta_r$', 'HL symmetric $\\zeta_r$', 'HL anti-symmetric $\\zeta_r$']
handles = [
    Line2D([0], [0], color='r', marker='.', markerfacecolor='r', linestyle='None', markersize=20),
    Line2D([0], [0], color='white', marker='.', markerfacecolor='b', linestyle='none', markersize=20),
    Line2D([0], [0], color='k', marker='.', markerfacecolor='none', linestyle='none', markersize=20),
]

ax[0].legend(handles=handles, labels=legends, loc='lower right', fontsize=12)

plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/fig2.pdf', bbox_inches='tight')
plt.savefig('/scratch/seismo/mandowara/2025_07/fig2.png', bbox_inches='tight', dpi=300)
plt.show()

# %%
fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5.5,4))
ax.plot(this_eq_m, this_eq_nu, 'ro-',  label='Equatorial Rossby modes')
ax.scatter(this_hlp_m, this_hlp_nu, facecolors='none', edgecolors='k', marker='.',s=200, label='High-latitude modes')
ax.scatter(this_hlm_m, this_hlm_nu, facecolors='none', edgecolors='k', marker='.',s=200)
ax.plot(np.arange(5), np.arange(5)*(this_hlp_nu[0]), 'k-', label='$\\nu=m\\nu^+_1;\\nu^+_1={:.1f}$ nHz'.format(this_hlp_nu[0]))

ax.set_ylim(-350,0)
ax.set_xticks(np.arange(1, 14, 1))
plt.xlim(0,12)
plt.xlabel('Azimuthal Order, $m$')
plt.ylabel('Frequency, $\\nu$ [nHz]')
ax.legend(loc='lower right', fontsize=12, framealpha=0, borderpad=0, edgecolor='none')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/mode_crossing_m3.pdf', bbox_inches='tight')
plt.savefig('/scratch/seismo/mandowara/2025_07/mode_crossing_m3.png', bbox_inches='tight', dpi=300)
