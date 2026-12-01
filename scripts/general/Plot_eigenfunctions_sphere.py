# %%
"""
2D spherical (cartopy) maps of ONE eigenfunction written by
`eigenfunction_extraction_general.py`.

Reads one OUTPUT_ROOT/eigenfunctions_general/.../<dataset>_<m>_<comp>_<nu0>.npz
and draws the mode on the sphere as a snapshot in longitude,

    f(lat, lon) = Re[ f(lat) exp(i (m lon - PHASE)) ],

for the two extraction fields (A, B) and their product A*B:
  EF_FIELDS 'vel'     -> u_phi, u_theta, u_phi*u_theta   (+ optional flow panel)
  EF_FIELDS 'vortdiv' -> divergence, vorticity, div*vort
One row per view (VIEWS), one column per field. With SHOW_FLOW (only for 'vel'
files) an extra column shows the radial vorticity of the mode with the
horizontal flow drawn as streamlines.

Usage
-----
1. Set EF_FILE to the .npz to plot, or leave it None to take the most recent
   file under OUTPUT_ROOT/eigenfunctions_general.
2. Choose SMOOTHED (Legendre-smoothed or raw SVD eigenfunction), PERIOD
   (full series, active or quiet Sun), VIEWS and PHASE.
3. Run. Figures go to FIG_DIR/eigenfunctions_sphere/<file stem>[_<period>].{png,pdf}.

The files in EF_DIR (k_<n>.npz, written by paper/Eigenfunction_smoothing_smoothtest.py)
use the same 'vel' key names, so EF_FILE may also point at one of those
(SMOOTHED = True only; they hold no raw eigenfunction).
"""
import glob
import os

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from cartopy.util import add_cyclic_point

from inertial_mode.config import ensure_dir, FIG_DIR, OUTPUT_ROOT
from inertial_mode.pipeline_v2 import (calculate_vort_and_div_shtns,
                                       get_eigenfunction_2d)

plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# %%
# ----------------------------------------------------------------- settings
EF_FILE  = None          # path to an eigenfunction_extraction_general .npz; None -> most recent
SMOOTHED = True          # True: Legendre-smoothed (<A>_sm); False: raw SVD eigenfunction (<A>_ef)
PERIOD   = ''            # '' full series, 'a' active Sun, 'q' quiet Sun
PHASE    = 0.            # deg, phase of the snapshot; shifts the pattern by PHASE/m in longitude

CENTRAL_LON = 180.
VIEWS = [                # one row each: (title, projection)
    ('north', ccrs.Orthographic(CENTRAL_LON, 60)),
    ('equator', ccrs.Orthographic(CENTRAL_LON, 0)),
    ('south', ccrs.Orthographic(CENTRAL_LON, -60)),
]

SHOW_FLOW   = True       # 'vel' files only: extra column, vorticity + streamlines of (u_phi, u_theta)
LMAX        = 30         # SH truncation for that vorticity
LAT_MAX     = 85.        # |lat| beyond which the eigenfunctions are not plotted
CMAP        = 'RdBu_r'
SAVE        = True

# %%
# ----------------------------------------------------------------- load
if EF_FILE is None:
    files = glob.glob(f'{OUTPUT_ROOT}/eigenfunctions_general/**/*.npz', recursive=True)
    if not files:
        raise FileNotFoundError(f'no .npz under {OUTPUT_ROOT}/eigenfunctions_general; '
                                'run eigenfunction_extraction_general.py first or set EF_FILE')
    EF_FILE = max(files, key=os.path.getmtime)
print(EF_FILE)
data = np.load(EF_FILE)

assert PERIOD in ('', 'a', 'q'), f"PERIOD must be '', 'a' or 'q', got {PERIOD!r}"
ef_fields = str(data['ef_fields']) if 'ef_fields' in data else 'vel'
A_KEY, B_KEY = {'vel': ('up', 'ut'), 'vortdiv': ('ud', 'uv')}[ef_fields]

m        = int(data['m'])
nu0      = float(data['nu0'])
modetype = str(data['modetype'])
lat, lon = data['lat'], data['lon']
dataset  = str(data['dataset']) if 'dataset' in data else ''
r_sel    = float(data['r']) if 'r' in data else np.nan

def eigenfunction(key):
    """1D complex eigenfunction (nlat,) of field `key` for the chosen SMOOTHED / PERIOD."""
    if SMOOTHED:
        name = f'{key}{PERIOD}_sm'
    else:
        name = {'': f'{key}_ef', 'a': f'{key}_efa', 'q': f'{key}_efq'}[PERIOD]
    if name not in data:
        raise KeyError(f'{name!r} not in {os.path.basename(EF_FILE)}'
                       + ('' if SMOOTHED else ' (EF_DIR files hold no raw eigenfunction; use SMOOTHED = True)'))
    ef = np.asarray(data[name])
    return ef.reshape(-1, ef.shape[-1])[-1]     # (nr, nlat) or (1, nlat) -> (nlat,)

phase = np.exp(-1j * np.deg2rad(PHASE))
efA, efB = eigenfunction(A_KEY) * phase, eigenfunction(B_KEY) * phase
A2d = get_eigenfunction_2d(efA, m, lon)          # (nlat, nlon)
B2d = get_eigenfunction_2d(efB, m, lon)

# %%
# ----------------------------------------------------------------- fields to plot
LABELS = {'up': r'$u_\phi$', 'ut': r'$u_\theta$', 'ud': r'$\delta$', 'uv': r'$\zeta_r$'}
UNITS  = {'up': 'm s$^{-1}$', 'ut': 'm s$^{-1}$', 'ud': 's$^{-1}$', 'uv': 's$^{-1}$'}
panels = [  # (label, unit, field)
    (LABELS[A_KEY], UNITS[A_KEY], A2d),
    (LABELS[B_KEY], UNITS[B_KEY], B2d),
    (LABELS[A_KEY] + LABELS[B_KEY],
     'm$^2$ s$^{-2}$' if ef_fields == 'vel' else 's$^{-2}$', A2d * B2d),
]

show_flow = SHOW_FLOW and ef_fields == 'vel'
if show_flow:
    vort = calculate_vort_and_div_shtns(A2d[None, None], B2d[None, None], 90. - lat, lon, LMAX, LMAX)[0][0, 0]
    panels.append((r'$\zeta_r$ + flow', 's$^{-1}$', vort))

# sort latitude ascending (streamplot needs it), drop the poles, close the longitude seam
order = np.argsort(lat)
lat_s = lat[order]
keep = np.abs(lat_s) <= LAT_MAX
lat_p = lat_s[keep]

def prep(f):
    f = f[order][keep]
    f_cyc, lon_cyc = add_cyclic_point(f, coord=lon)
    return f_cyc, lon_cyc

def sci_scale(vmax):
    """Power of ten to divide a field by so that its colour bar reads ~1-10."""
    return 0 if vmax == 0 or not np.isfinite(vmax) else int(np.floor(np.log10(vmax)))

# %%
# ----------------------------------------------------------------- plot
nrow, ncol = len(VIEWS), len(panels)
fig = plt.figure(figsize=(3.0 * ncol, 3.0 * nrow + 0.9))
gs = gridspec.GridSpec(nrow + 1, ncol, height_ratios=[1] * nrow + [0.05],
                       figure=fig, hspace=0.08, wspace=0.05, top=0.93)

for j, (label, unit, field) in enumerate(panels):
    f_cyc, lon_cyc = prep(field)
    vmax = np.nanmax(np.abs(f_cyc))
    e = sci_scale(vmax)
    for i, (view, proj) in enumerate(VIEWS):
        ax = fig.add_subplot(gs[i, j], projection=proj)
        ax.set_global()
        im = ax.pcolormesh(lon_cyc, lat_p, f_cyc / 10.**e, transform=ccrs.PlateCarree(),
                           cmap=CMAP, vmin=-vmax / 10.**e, vmax=vmax / 10.**e,
                           shading='auto', rasterized=True)
        if show_flow and j == ncol - 1:
            u, v = A2d[order][keep], -B2d[order][keep]          # u_theta points south
            speed = np.hypot(u, v)
            ax.streamplot(lon, lat_p, u, v, transform=ccrs.PlateCarree(), color='k',
                          linewidth=2 * speed / np.nanmax(speed), density=1.0,
                          arrowstyle='->', arrowsize=0.9)
        gl = ax.gridlines(crs=ccrs.PlateCarree(), linewidth=0.3, color='k', alpha=0.6)
        gl.xlocator = mticker.MultipleLocator(60)
        gl.ylocator = mticker.FixedLocator([-60, -30, 0, 30, 60])
        if 'crit_lat_surf' in data:   # critical latitudes of the mode, both hemispheres
            cl = float(data['crit_lat_surf'])
            for s in (1, -1):
                ax.plot(np.linspace(0, 360, 361), np.full(361, s * cl), transform=ccrs.PlateCarree(),
                        c='k', ls='--', lw=0.8)
        if i == 0:
            ax.set_title(label, fontsize=13)
        if j == 0:
            ax.text(-0.06, 0.5, view, transform=ax.transAxes, rotation=90, ha='right', va='center')
    cax = fig.add_subplot(gs[nrow, j])
    fig.colorbar(im, cax=cax, orientation='horizontal',
                 label=unit if e == 0 else rf'[$10^{{{e}}}$ {unit}]')

what = ('smoothed' if SMOOTHED else 'raw') + {'': '', 'a': ', active Sun', 'q': ', quiet Sun'}[PERIOD]
fig.suptitle(fr'$m={m}$ {modetype}, $\nu_0={nu0:.1f}$ nHz ({what})'
             + (f'\n{dataset}, r = {r_sel:.4f}' if dataset else ''), y=0.995)

if SAVE:
    out_dir = ensure_dir(f'{FIG_DIR}/eigenfunctions_sphere')
    stem = os.path.splitext(os.path.basename(EF_FILE))[0]
    stem += ('' if SMOOTHED else '_raw') + (f'_{PERIOD}' if PERIOD else '') + (f'_ph{PHASE:g}' if PHASE else '')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out_dir}/{stem}.{ext}', bbox_inches='tight', dpi=200)
    print(f'{out_dir}/{stem}.png')
plt.show()
