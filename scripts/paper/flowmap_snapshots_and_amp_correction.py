# %%
from astropy.time import Time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from inertial_mode.config import FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)
from inertial_mode.pipeline_v2 import (calculate_vort_and_div_shtns,
                                       expand_grid_all_lats,
                                       find_amplitude_correction_old,
                                       read_flowmaps)
from inertial_mode.plotting_helpers import (math_ticklabel0, math_ticklabel1,
                                            mathdegree_ticklabel)

plt.rcParams['font.size'] = 16
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.rm'] = 'serif'
plt.rcParams['mathtext.it'] = 'serif:italic'
plt.rcParams['mathtext.bf'] = 'serif:bold'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

save_fig = True

# %%
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)

# %%
nz = np.count_nonzero(np.isfinite(up).sum(axis=(1,2,3)))
print(up.shape[0], nz, up.shape[0]-nz, (up.shape[0]-nz)/up.shape[0]*100, '%')

# %%
# post processed flowmap plot
f0, a0 = plt.subplots(ncols=2, nrows=2, sharex=True, sharey=True, figsize=(9.3, 3.8))
plt.subplots_adjust(right=0.89, left=0.18, hspace=0.04, bottom=0.11, top=0.94, wspace=0.01)
a0  = a0.ravel()
cax = f0.add_axes([0.885, 0.14, 0.015, 0.94-0.16])
# cax.set_title('m/s', pad=10)

t_o = Time(t, format='decimalyear', scale='tai').datetime

t_S = 9000-6+(72*9)
t_D = 20
m0 = a0[0].pcolormesh(lon, lat, up[t_S,-1], cmap='RdBu_r', vmax=100, vmin=-100)
a0[1].pcolormesh(lon, lat, -ut[t_S,-1], cmap='RdBu_r', vmax=100, vmin=-100)
a0[2].pcolormesh(lon, lat, up[t_S+t_D,-1], cmap='RdBu_r', vmax=100, vmin=-100)
a0[3].pcolormesh(lon, lat, -ut[t_S+t_D,-1], cmap='RdBu_r', vmax=100, vmin=-100)
# a0[4].pcolormesh(lon, lat, up[t_S+2*t_D,-1], cmap='RdBu_r', vmax=100, vmin=-100)
# m0 = a0[5].pcolormesh(lon, lat, -ut[t_S+2*t_D,-1], cmap='RdBu_r', vmax=100, vmin=-100)
cb = plt.colorbar(m0, cax=cax)
cb.set_label('m s$^{-1}$', labelpad=-15)
cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
for j in range(len(a0)):
	a0[j].set_aspect('equal')

t0, t2, t4 = t_o[t_S], t_o[t_S+t_D], t_o[t_S+2*t_D]

a0[0].set_title("$u_\\phi'$")
a0[1].set_title("$u_\\theta'$")

a0[0].set_xticks(np.arange(0,350,90))
a0[0].set_yticks(np.arange(-45,91,45))
a0[2].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
a0[2].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
a0[3].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
a0[3].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
a0[2].set_xlabel('Carrington longitude, $\\phi$')
a0[3].set_xlabel('Carrington longitude, $\\phi$')

a0[0].set_ylabel(t0.strftime('%d %b %Y')+'\n'+t0.strftime('%I:%M:%S TAI')+'\n Latitude, $\\lambda$')
a0[2].set_ylabel(t2.strftime('%d %b %Y')+'\n'+t2.strftime('%I:%M:%S TAI')+'\n Latitude, $\\lambda$')
# a0[4].set_ylabel(t4.strftime('%d %b %Y')+'\n'+t4.strftime('%I:%M:%S TAI')+'\n Latitude, $\\lambda$')

for a in a0:
	a.minorticks_on()
	a.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True, direction='in')
if save_fig:
    plt.savefig(f'{FIG_DIR}/fig1.pdf', dpi=300, bbox_inches='tight');plt.savefig(f'{FIG_DIR}/fig1.png', dpi=300, bbox_inches='tight');plt.close('all')
else:
	plt.show()

# %%
ac = find_amplitude_correction_old(np.nanmean([up, up[:,:,::-1]], axis=0))

plt.figure(figsize=(5,2.2))
plt.plot(lat, ac.flatten(), c='k')
plt.xlim(-90, 90)
plt.xlabel('Latitude, $\\lambda$')
plt.ylabel('Amplitude\ncorrection ($1/\\eta$)')
plt.xticks(np.arange(-90,91,30))
plt.axvspan(-90, -85, color='gray', alpha=0.4)
plt.axvspan(85, 90, color='gray', alpha=0.4)
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
plt.yticks(np.arange(0,16,5))
# plt.grid(which='major', linestyle='--', linewidth=0.5)
plt.ylim(0, 15)
plt.minorticks_on()
plt.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True, direction='out')
plt.tick_params(axis='both', which='major', length=6)
if save_fig:
    plt.savefig(f'{FIG_DIR}/figb1.pdf', dpi=300, bbox_inches='tight')
    plt.close('all')
else:
	plt.show()

# %%
lmax = 36
vort, div = calculate_vort_and_div_shtns(up, ut, 90.-lat, lon, lmax, lmax)

# %%
# post processed flowmap plot
f0, a0 = plt.subplots(ncols=1, nrows=3, sharex=True, sharey=True, figsize=(6,7))
plt.subplots_adjust(right=0.89, left=0.18, hspace=0.04, bottom=0.11, top=0.94, wspace=0.1)
a0  = a0.ravel()
cax = f0.add_axes([0.91, 0.14, 0.015, 0.94-0.16])
# cax.set_title('[$10^6$ s$^{-1}$]', pad=10)

t_o = Time(t, format='decimalyear', scale='tai').datetime
_vm = 1.5
t_S = 9000-6+(72*9)
t_D = 20
a0[0].pcolormesh(lon, lat, 1e6 * vort[t_S,-1], cmap='RdBu_r', vmax=_vm, vmin=-_vm)
a0[1].pcolormesh(lon, lat, 1e6 * vort[t_S+t_D,-1], cmap='RdBu_r', vmax=_vm, vmin=-_vm)
m0 = a0[2].pcolormesh(lon, lat, 1e6 * vort[t_S+2*t_D,-1], cmap='RdBu_r', vmax=_vm, vmin=-_vm)
cb = plt.colorbar(m0, cax=cax)
cb.set_label('$\\zeta_r$ [$10^{-6}$ s$^{-1}$]')
cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel1))
for j in range(len(a0)):
	a0[j].set_aspect('equal')
t0, t2, t4 = t_o[t_S], t_o[t_S+t_D], t_o[t_S+2*t_D]


a0[0].set_xticks(np.arange(0,361,90))
a0[0].set_yticks(np.arange(-90,89,30))
a0[2].xaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
a0[2].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
a0[2].set_xlabel('Carrington longitude, $\\phi$')

a0[0].set_ylabel(t0.strftime('%d %b %Y')+'\n'+t0.strftime('%I:%M:%S TAI')+'\n Latitude, $\\lambda$')
a0[1].set_ylabel(t2.strftime('%d %b %Y')+'\n'+t2.strftime('%I:%M:%S TAI')+'\n Latitude, $\\lambda$')
a0[2].set_ylabel(t4.strftime('%d %b %Y')+'\n'+t4.strftime('%I:%M:%S TAI')+'\n Latitude, $\\lambda$')

for a in a0:
	a.minorticks_on()
	a.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True, direction='in')
if save_fig:
	# plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/data_vorticity.pdf', bbox_inches='tight');plt.savefig(f'{FIG_DIR}/data_vorticity.png', dpi=300, bbox_inches='tight')
    plt.close('all')
else:
	plt.show()
