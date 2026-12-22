# %%
"""
Thesis cover: the m = 1 high-latitude inertial mode on an orthographic globe seen
from high northern latitude. The horizontal Reynolds stress u_phi u_theta glows
(blue / orange) on a near-black background, on a symmetric log colour scale so the
weak mid- and low-latitude stress still shows as dim colour, and thin white
streamlines with solid arrowheads show the horizontal flow. The globe runs off the
lower-right edge of an A4 page; the upper left is left free for the title and the author.

Inputs
    EF_DIR/k_<K>.npz   smoothed paper eigenfunctions (paper/modes_smoothing_and_errors.py).
                       Keys used: m, lat, lon, up_sm, ut_sm. The colour is u_phi * u_theta
                       on the fine plotting grid, the same quantity as the stored rs_2d
                       (u_theta southward). The maps end at |lat| = 85 deg, so the polar
                       caps are left empty (background colour).
Output
    FIG_DIR/thesis_cover_m<m>.pdf   A4 portrait, overwritten on each run. Saved at a fixed
                                    page size (no bbox_inches='tight', which would undo the
                                    crop); the colour field is rasterized at DPI.

Settings
    K           which k_<K>.npz to plot (k_1: m = 1, nu0 = -89 nHz)
    VIEW        (central_longitude, central_latitude) of the orthographic projection;
                the mode's phase is arbitrary, so central_longitude rotates the pattern
    LAT_STREAM  (lat_min, lat_max) of the streamline band [deg]
    VLIM_PCT    colour limit = this percentile of |u_phi u_theta| on the visible hemisphere
    DECADES     decades below the colour limit that still get colour (SymLogNorm linthresh)
    TITLE, AUTHOR   text in the upper left (placeholders)
    GLOBE       axes rectangle [left, bottom, width] in figure fractions (height keeps it round)
"""
import cartopy.crs as ccrs
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from scipy.interpolate import CubicSpline
from inertial_mode.pipeline_v2 import get_eigenfunction_2d
from inertial_mode.config import EF_DIR, FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)

# %% settings
K = 1
VIEW = (90, 55)
LAT_STREAM = (20, 85)
VLIM_PCT = 100
DECADES = 3
LAT_MAX = 85                    # data coverage; poleward of this the page stays dark
TITLE = 'Thesis title\nsecond line'
AUTHOR = 'Author name'
PAGE = (8.27, 11.69)            # A4 portrait [in]
GLOBE = (0.10, -0.20, 1.15)     # left, bottom, width (figure fractions)
BG = '#050508'
N_LON, N_LAT = 1440, 1361       # fine plotting grid
DPI = 600
OUT = f'{FIG_DIR}/thesis_cover_m{{m}}.pdf'

# deep blue -> near-black at zero -> warm orange; the bright ends make the arms glow
CMAP = LinearSegmentedColormap.from_list('cover', [
    (0.00, '#cfe8ff'), (0.15, '#3d7dff'), (0.35, '#0b2a6e'), (0.50, BG),
    (0.65, '#6e2a05'), (0.85, '#ff7a1a'), (1.00, '#ffe2b0')], N=1024)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'

# %% eigenfunctions on a fine grid
data = np.load(f'{EF_DIR}/k_{K}.npz')
m = int(data['m'])
lat = data['lat']

ok = abs(lat) <= LAT_MAX
order = np.argsort(lat[ok])
lat_fine = np.linspace(-LAT_MAX, LAT_MAX, N_LAT)
lon_fine = np.linspace(0, 360, N_LON)
fine = {name: get_eigenfunction_2d(CubicSpline(lat[ok][order], f[ok][order])(lat_fine), m, lon_fine)
        for name, f in (('up', data['up_sm'][-1]), ('ut', data['ut_sm'][-1]))}
rs = fine['up'] * fine['ut']    # horizontal Reynolds stress, as rs_2d

# colour limit from the hemisphere that faces the viewer
lam, phi = np.deg2rad(lon_fine)[None], np.deg2rad(lat_fine)[:, None]
lam0, phi0 = np.deg2rad(VIEW[0]), np.deg2rad(VIEW[1])
visible = (np.sin(phi) * np.sin(phi0) + np.cos(phi) * np.cos(phi0) * np.cos(lam - lam0)) > 0
vmax = np.percentile(abs(rs[visible]), VLIM_PCT)
norm = SymLogNorm(linthresh=vmax * 10.**-DECADES, linscale=0.3, vmin=-vmax, vmax=vmax)

# %% figure
proj = ccrs.Orthographic(central_longitude=VIEW[0], central_latitude=VIEW[1])
pc = ccrs.PlateCarree()

fig = plt.figure(figsize=PAGE, facecolor=BG)
left, bottom, width = GLOBE
ax = fig.add_axes([left, bottom, width, width * PAGE[0] / PAGE[1]], projection=proj)
ax.set_global()
ax.set_facecolor(BG)
ax.spines['geo'].set_edgecolor('#2a2a33')
ax.spines['geo'].set_linewidth(0.8)

ax.pcolormesh(lon_fine, lat_fine, rs, transform=pc, cmap=CMAP, norm=norm,
              shading='auto', rasterized=True, zorder=1)

# faint grid: parallels every 30 deg, meridians drawn by hand so they meet at the pole
grid = dict(transform=ccrs.Geodetic(), color='w', lw=0.4, alpha=0.12, zorder=2)
for lat0 in (-60, -30, 0, 30, 60):
    ax.plot(lon_fine, np.full(N_LON, lat0), **grid)
for lon0 in np.arange(0, 360, 30):
    ax.plot(np.full(181, lon0), np.linspace(-90, 90, 181), **grid)

band = (lat_fine >= LAT_STREAM[0]) & (lat_fine <= LAT_STREAM[1])
ax.streamplot(lon_fine, lat_fine[band], fine['up'][band], -fine['ut'][band],   # -ut: northward
              transform=pc, density=1.6, color=(1, 1, 1, 0.8), linewidth=0.6,
              arrowstyle='-|>', arrowsize=0.8, zorder=3)

fig.text(0.08, 0.94, TITLE, color='w', fontsize=30, ha='left', va='top', linespacing=1.2)
fig.text(0.08, 0.80, AUTHOR, color='#c8c8d0', fontsize=18, ha='left', va='top')

out = OUT.format(m=m)
fig.savefig(out, dpi=DPI, facecolor=BG)
plt.close(fig)
print(out)
