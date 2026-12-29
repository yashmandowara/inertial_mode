# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
from inertial_mode.config import EF_DIR, FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)
from inertial_mode.plotting_helpers import (math_ticklabel1,
                                            mathdegree_ticklabel0)

plt.rcParams['font.size'] = 13
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

m = 9
data = np.load(f'/scratch/seismo/mukhopadhyay/Eigenmodes/magnetic/RZ_final_nu_top_7e12/Bmax-0G/Rossby_n0-0_{m}.npz')
ffiles = np.load(f'{EF_DIR}/k_{m+3}.npz')

# %%
upsurf = data['upsurf']
utsurf = data['utsurf']
theta = data['theta']
phi = data['phi']
r = data['r']
omega = data['omega']*456

rs_obs = ffiles['rs']
lat = ffiles['lat']
rs_err = ffiles['rs_err']
crit_lat = ffiles['crit_lat_surf']
nu0 = ffiles['nu0']

boost = ffiles['ut_sm2d'].max()/utsurf.max()
rs = np.nanmean(upsurf * utsurf, axis=0) * boost**2

# %%

plt.figure(figsize=(7,4))
plt.plot(lat, rs_obs, label='HMI $5\degree$ ring-diagrams', color='r', lw=2) ##f'\nat $\\nu_0={nu0:.1f}$ nHz'
plt.fill_between(lat, rs_obs-rs_err, rs_obs+rs_err, color='r', alpha=0.2)
plt.plot(90-np.rad2deg(theta[-1,:,-1]), rs, label=f'Mukhopadhyay+2026', color='k', lw=1.5) ##\nat $\\nu_0={omega.real:.1f}$ nHz'
plt.axhline(0, color='k', lw=1, ls='-')
plt.axvline(0, color='k', lw=1, ls='-')
plt.axvline(crit_lat, color='magenta', lw=1, ls='--')
plt.axvline(-crit_lat, color='magenta', lw=1, ls='--')
plt.xlabel('Latitude, $\\lambda$')
plt.ylabel('$Q$ [m$^2$s$^{-2}$]')
plt.title(f'$m={m}$, Equatorial Rossby mode,\n Horizontal Reynolds stress $Q=\\langle u_\\theta u_\\phi \\rangle$', pad=15, fontsize=12)
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel0))
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
plt.legend(framealpha=1, loc='upper left', borderpad=0, edgecolor='white', fontsize=12)
plt.xlim(-90, 90)
plt.xticks(np.arange(-90, 91, 30))
plt.tick_params(axis='both', which='major', length=7)
plt.tick_params(axis='both', which='minor', length=4)

plt.savefig(f'{FIG_DIR}/ef_m{m}.pdf', dpi=300, bbox_inches='tight')
plt.show()

# %%
