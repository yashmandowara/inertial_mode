# %%
"""
2D spherical (cartopy) maps of ONE eigenfunction written by
`single_mode_extraction.py` or `multi_mode_extraction.py`.

Reads one .npz, e.g. OUTPUT_ROOT/eigenfunctions_general/.../<dataset>_<m>_<comp>_<nu0>_t<t0>-<t1>.npz,
and draws the mode on the sphere as a snapshot in longitude,

    f(lat, lon) = Re[ f(lat) exp(i (m lon - PHASE)) ],

for the four eigenfunctions saved by the extraction: u_phi, u_theta, the
radial vorticity and the horizontal divergence. One row per view (VIEWS), one
column per field. With SHOW_FLOW the horizontal flow (u_phi, u_theta) is drawn
as streamlines over the vorticity.

Usage
-----
1. Set EF_FILE to the .npz to plot (or give it as the first argument), or leave
   it None to take the most recent
   file under OUTPUT_ROOT/eigenfunctions_general (single_mode_extraction.py only).
2. Choose SMOOTHED (Legendre-smoothed or raw SVD eigenfunction), VIEWS and PHASE.
3. Optionally set SATURATE, the colour limit of each column (u_phi, u_theta,
   vorticity, divergence; m/s and 1/s); None keeps the default, max |f|:
       python scripts/general/single_mode_sphere_maps.py <file>.npz --saturate 5 2 None None
4. Run. Figures go to FIG_DIR/eigenfunctions_sphere/<file stem>.png.
"""
import glob
import os
import sys

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from cartopy.util import add_cyclic_point

from inertial_mode.config import ensure_dir, FIG_DIR, OUTPUT_ROOT
from inertial_mode.pipeline_v2 import get_eigenfunction_2d

plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# %%
#   settings
EF_FILE  = None          # path to a single- or multi-mode .npz; None -> most recent single-mode file
if len(sys.argv) > 1 and sys.argv[1].endswith('.npz'):
    EF_FILE = sys.argv[1]  # python scripts/general/single_mode_sphere_maps.py <file>.npz
SMOOTHED = True          # True: Legendre-smoothed (<X>_sm); False: raw SVD eigenfunction (<X>_ef)
PHASE    = 0.            # deg, phase of the snapshot; shifts the pattern by PHASE/m in longitude
SATURATE = [None, None, None, None]   # colour limits of u_phi, u_theta, vorticity, divergence (m/s, 1/s);
                                      # None -> max |f| of that field
if '--saturate' in sys.argv:          # --saturate 5 2 None None
    i = sys.argv.index('--saturate')
    vals = sys.argv[i + 1:i + 5]
    if len(vals) != 4:
        raise ValueError('--saturate takes 4 values (u_phi, u_theta, vorticity, divergence); None for the default')
    SATURATE = [None if v.lower() == 'none' else float(v) for v in vals]

CENTRAL_LON = 180.
VIEWS = [                # one row each: (title, projection)
    ('north', ccrs.Orthographic(CENTRAL_LON, 60)),
    ('equator', ccrs.Orthographic(CENTRAL_LON, 0)),
    ('south', ccrs.Orthographic(CENTRAL_LON, -60)),
]

SHOW_FLOW   = True       # streamlines of (u_phi, u_theta) over the vorticity
LAT_MAX     = 85.        # |lat| beyond which the eigenfunctions are not plotted
CMAP        = 'RdBu_r'
SAVE        = True

# %%
#   load
if EF_FILE is None:
    files = glob.glob(f'{OUTPUT_ROOT}/eigenfunctions_general/**/*.npz', recursive=True)
    if not files:
        raise FileNotFoundError(f'no .npz under {OUTPUT_ROOT}/eigenfunctions_general; '
                                'run single_mode_extraction.py first or set EF_FILE')
    EF_FILE = max(files, key=os.path.getmtime)
print(EF_FILE)
data = np.load(EF_FILE)

m        = int(data['m'])
nu0      = float(data['nu0'])
# with a hand-set filter (multi-mode), the mode frequency is the peak in the filter, nu_max
nu_txt   = (fr"$\nu_\mathrm{{max}}={float(data['nu_max']):.1f}$"
            if 'nu_max' in data.files and data['filter_from_toml'] else fr'$\nu_0={nu0:.1f}$')
mode_name = f"{data['mode_name']} ({data['mode_symmetry']})"
lat, lon = data['lat'], data['lon']
dataset  = str(data['dataset']) if 'dataset' in data else ''
r_sel    = float(data['r']) if 'r' in data else np.nan

def eigenfunction(key):
    """1D complex eigenfunction (nlat,) of field `key`, smoothed or raw."""
    name = f'{key}_sm' if SMOOTHED else f'{key}_ef'
    if name not in data:
        raise KeyError(f'{name!r} not in {os.path.basename(EF_FILE)}; '
                       're-run single_mode_extraction.py, which saves up, ut, ud and uv')
    ef = np.asarray(data[name])
    return ef.reshape(-1, ef.shape[-1])[-1]     # (nr, nlat) or (1, nlat) -> (nlat,)

phase = np.exp(-1j * np.deg2rad(PHASE))
KEYS = ('up', 'ut', 'uv', 'ud')      # column order; SATURATE follows it
ef2d = {k: get_eigenfunction_2d(eigenfunction(k) * phase, m, lon) for k in KEYS}   # (nlat, nlon) each

# %%
#   fields to plot
LABELS = {'up': r'$u_\phi$', 'ut': r'$u_\theta$', 'ud': r'$\delta$', 'uv': r'$\zeta_r$'}
UNITS  = {'up': 'm s$^{-1}$', 'ut': 'm s$^{-1}$', 'ud': 's$^{-1}$', 'uv': 's$^{-1}$'}
panels = [(k, LABELS[k] + (' + flow' if k == 'uv' and SHOW_FLOW else ''), UNITS[k], ef2d[k], sat)
          for k, sat in zip(KEYS, SATURATE)]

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
#   plot
nrow, ncol = len(VIEWS), len(panels)
fig = plt.figure(figsize=(3.0 * ncol, 3.0 * nrow + 0.9))
gs = gridspec.GridSpec(nrow + 1, ncol, height_ratios=[1] * nrow + [0.05],
                       figure=fig, hspace=0.08, wspace=0.05, top=0.93)

for j, (key, label, unit, field, sat) in enumerate(panels):
    f_cyc, lon_cyc = prep(field)
    vmax = np.nanmax(np.abs(f_cyc)) if sat is None else sat
    e = sci_scale(vmax)
    for i, (view, proj) in enumerate(VIEWS):
        ax = fig.add_subplot(gs[i, j], projection=proj)
        ax.set_global()
        im = ax.pcolormesh(lon_cyc, lat_p, f_cyc / 10.**e, transform=ccrs.PlateCarree(),
                           cmap=CMAP, vmin=-vmax / 10.**e, vmax=vmax / 10.**e,
                           shading='auto', rasterized=True)
        if SHOW_FLOW and key == 'uv':
            u, v = ef2d['up'][order][keep], -ef2d['ut'][order][keep]   # u_theta points south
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
    fig.colorbar(im, cax=cax, orientation='horizontal', extend='neither' if sat is None else 'both',
                 label=unit if e == 0 else rf'[$10^{{{e}}}$ {unit}]')

what = 'smoothed' if SMOOTHED else 'raw'
fig.suptitle(fr'$m={m}$ {mode_name}, ' + nu_txt + fr' nHz ({what})'
             + (f'\n{dataset}, r = {r_sel:.4f}' if dataset else '')
             + (', {:.2f}-{:.2f}'.format(*data['t_range']) if 't_range' in data else ''), y=0.995)

if SAVE:
    out_dir = ensure_dir(f'{FIG_DIR}/eigenfunctions_sphere')
    stem = os.path.splitext(os.path.basename(EF_FILE))[0]
    stem += ('' if SMOOTHED else '_raw') + (f'_ph{PHASE:g}' if PHASE else '')
    fig.savefig(f'{out_dir}/{stem}.png', bbox_inches='tight', dpi=200)
    print(f'{out_dir}/{stem}.png')
plt.show()

# %%
