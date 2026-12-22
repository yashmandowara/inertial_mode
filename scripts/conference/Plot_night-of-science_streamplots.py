# %%
"""
Outreach figure (Night of Science): one inertial mode on an orthographic sphere,
radial vorticity as the colour background and the horizontal flow as streamlines.

Inputs
    EF_DIR/k_<k>.npz   smoothed paper eigenfunctions (paper/modes_smoothing_and_errors.py).
                       Keys used: m, lat, lon, up_sm, ut_sm, up_sm2d, ut_sm2d, and
                       uv_ef (vorticity) if present. The paper files have no vorticity,
                       so it is then computed from up_sm2d, ut_sm2d with
                       calculate_vort_and_div_shtns (lmax = LMAX) and projected back
                       onto the mode's m. Nothing is written back to the .npz.
Output
    FIG_DIR/night_of_science_k<k>_m<m>.pdf   (overwritten on each run)

Settings
    KS          which k_<k>.npz files to plot
    LAT_STREAM  per k: (lat_min, lat_max) in degrees of the streamline band; set by hand
    LMAX        maximum degree of the SHT used for the vorticity
    VIEW        (central_longitude, central_latitude) of the orthographic projection
"""
import cartopy.crs as ccrs
import matplotlib.ticker as mticker
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from inertial_mode.pipeline_v2 import calculate_vort_and_div_shtns, get_eigenfunction_2d
from inertial_mode.config import EF_DIR, FIG_DIR, ensure_dir
ensure_dir(FIG_DIR)

# %% settings
KS = [11]                       # k_11.npz: m = 8, nu0 = -113 nHz
LAT_STREAM = {11: (-45, 45)}    # streamline latitude band for each k [deg]
LMAX = 30
VIEW = (180, 10)
N_LON, N_LAT = 400, 200         # fine plotting grid

# %%
proj = ccrs.Orthographic(central_longitude=VIEW[0], central_latitude=VIEW[1])

for k in KS:
    data = np.load(f'{EF_DIR}/k_{k}.npz')
    m = int(data['m'])
    lat, lon = data['lat'], data['lon']
    up_1d, ut_1d = data['up_sm'][-1], data['ut_sm'][-1]   # complex, ut southward

    if 'uv_ef' in data.files:
        uv_1d = np.atleast_2d(data['uv_ef'])[-1]
    else:
        # vorticity of the smoothed velocities, projected back onto the single m
        uv_2d = calculate_vort_and_div_shtns(data['up_sm2d'][None], data['ut_sm2d'][None],
                                             90. - lat, lon, LMAX, LMAX)[0][0][-1]
        uv_1d = 2 * np.mean(uv_2d * np.exp(-1j * m * np.deg2rad(lon)), axis=-1)

    # fine grid: cubic spline in latitude (poles dropped, vorticity is singular there),
    # exact e^{i m lon} expansion in longitude
    ok = abs(lat) < 90
    order = np.argsort(lat[ok])
    lat_fine = np.linspace(lat[ok].min(), lat[ok].max(), N_LAT)
    lon_fine = np.linspace(0, 360, N_LON)
    fine = {name: get_eigenfunction_2d(CubicSpline(lat[ok][order], f[ok][order])(lat_fine), m, lon_fine)
            for name, f in (('up', up_1d), ('ut', ut_1d), ('uv', uv_1d))}

    lat_lo, lat_hi = LAT_STREAM[k]
    band = (lat_fine >= lat_lo) & (lat_fine <= lat_hi)
    vmax = np.nanmax(abs(fine['uv']))

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection=proj)
    ax.pcolormesh(lon_fine, lat_fine, fine['uv'], transform=ccrs.PlateCarree(), cmap='bwr',
                  vmin=-vmax, vmax=vmax, rasterized=True)
    ax.streamplot(lon_fine, lat_fine[band], fine['up'][band], -fine['ut'][band],   # -ut: northward
                  transform=ccrs.PlateCarree(), density=1.5, color='k', zorder=2,
                  arrowstyle='->', arrowsize=1.5)

    # parallels from the gridliner; meridians drawn by hand, because cartopy stops them
    # at the outermost parallel in view instead of running them to the poles
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.4, color='k', linestyle='-')
    gl.xlines = False
    gl.ylocator = mticker.FixedLocator(np.linspace(-90, 90, 7))
    for lon0 in np.linspace(-180, 180, 7)[:-1]:
        ax.plot(np.full(181, lon0), np.linspace(-90, 90, 181), transform=ccrs.Geodetic(),
                lw=0.4, color='k')

    plt.tight_layout()
    out = f'{FIG_DIR}/night_of_science_k{k}_m{m}.pdf'
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(out)
