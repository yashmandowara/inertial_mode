# %%
"""
Eigenfunctions of one mode from single_mode_extraction.py or
multi_mode_extraction.py, against latitude:
u_phi, u_theta, radial vorticity and horizontal divergence.

    python scripts/general/mode_eigenfunctions.py <file>.npz

Points: raw SVD projection. Line and band: Legendre-smoothed, +-1 sigma.
Blue: real part, orange: imaginary part; phase chosen so that the target
component is real at its maximum. Dotted: critical latitude.
Output: FIG_DIR/eigenfunctions_1d/<file stem>.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from inertial_mode.config import ensure_dir, FIG_DIR

# %% settings
NPZ_FILE = '/scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_rossby_m8_t2010.33-2025.54.npz'
if len(sys.argv) > 1 and sys.argv[1].endswith('.npz'):
    NPZ_FILE = sys.argv[1]

# %% plot
d = np.load(NPZ_FILE)
lat = d['lat']
ok = np.abs(lat) <= 85
# with a hand-set filter (multi-mode), the mode frequency is the peak in the filter, nu_max
nu_txt = (f"nu_max = {float(d['nu_max']):.1f}" if 'nu_max' in d.files and d['filter_from_toml']
          else f"nu0 = {float(d['nu0']):.1f}")
target = {'phi': 'up', 'theta': 'ut', 'vorticity': 'uv', 'divergence': 'ud'}[d['component'].item()]
sm_t = d[f'{target}_sm'][0]
phase = np.exp(-1j * np.angle(sm_t[np.argmax(np.abs(sm_t))]))

fields = [('up', r'$u_\phi$ [m/s]'), ('ut', r'$u_\theta$ [m/s]'),
          ('uv', r'vorticity $\zeta$ [1/s]'), ('ud', r'divergence $\delta$ [1/s]')]
fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, (key, name) in zip(axs.flat, fields):
    raw = np.ravel(d[f'{key}_ef']) * phase
    sm = d[f'{key}_sm'][0] * phase
    err = np.maximum(d[f'{key}_err_r'], d[f'{key}_err_i'])
    for part, c in ((np.real, 'C0'), (np.imag, 'C1')):
        ax.plot(lat[ok], part(raw)[ok], '.', c=c, ms=3, alpha=0.5)
        ax.plot(lat[ok], part(sm)[ok], c=c)
        ax.fill_between(lat[ok], (part(sm) - err)[ok], (part(sm) + err)[ok], color=c, alpha=0.2)
    for x in (d['crit_lat'], -d['crit_lat']):
        ax.axvline(x, c='k', ls=':', lw=1)
    ax.axhline(0, c='0.7', lw=0.5)
    ax.set_ylabel(name + (' (target)' if key == target else ''))
for ax in axs[1]:
    ax.set_xlabel('latitude [deg]')
    ax.set_xlim(-90, 90)
fig.suptitle(f"{d['mode_name'].item()} ({d['mode_symmetry'].item()}), m = {int(d['m'])}, "
             f"{nu_txt} nHz, {d['t_range'][0]:.2f}-{d['t_range'][1]:.2f}\n"
             'blue = Re, orange = Im; points = raw, line = smoothed (1 sigma band); dotted = critical latitude',
             fontsize=9)
fig.tight_layout()
out = f'{ensure_dir(f"{FIG_DIR}/eigenfunctions_1d")}/{os.path.basename(NPZ_FILE)[:-4]}.png'
fig.savefig(out, dpi=150)
print(out)
