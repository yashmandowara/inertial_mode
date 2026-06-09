# %%


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import AutoMinorLocator
import cartopy.crs as ccrs
from scipy import interpolate
from scipy.interpolate import RectBivariateSpline
from astropy.table import Table
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# ============================================================
# Parameters
# ============================================================
Turbulent_viscosity = 7e12
del_r = -1e-7 * 5

dpi0 = 600
rad = 180.0 / np.pi
norm = 1.0
qty = 0   # 0 -> u_theta, 1 -> u_phi

# ============================================================
# Paths
# ============================================================
dir1 = '/scratch/seismo/mukhopadhyay/Eigenmodes/magnetic/RZ_test12/nu_%de12_delta_%de-7/Bmax-0G/' % (
    Turbulent_viscosity / 1e12, del_r * 1e7
)
dir1 = '/scratch/seismo/mukhopadhyay/Eigenmodes/magnetic/RZ_final_nu_top_%de12/Bmax-0G/' %(Turbulent_viscosity/1e12)
grid_lw = 0.6
edge_lw = 0.6
contour_lw = 0.6

have_diffrot = False

# ============================================================
# Surface helpers
# ============================================================
def get_surface_plot_data(data, m, qty_i=0, norm_i=1.0):
    upsurf = data['upsurf'].T.copy()
    utsurf = data['utsurf'].T.copy()

    v_fac = norm_i / np.max(np.abs(utsurf))

    theta = data['theta'].reshape(-1).copy()
    phi = data['phi'].reshape(-1).copy()

    theta = np.pi / 2 - theta
    phi = phi - np.pi

    if theta[0] > theta[-1]:
        theta = theta[::-1]
        upsurf = upsurf[::-1, :]
        utsurf = utsurf[::-1, :]

    if qty_i == 0:
        Q = utsurf * v_fac
        title = r'$u_{\theta}$'
    else:
        Q = upsurf * v_fac
        title = r'$u_{\phi}$'

    Q_max = np.max(np.abs(Q))

    theta_plot = np.linspace(theta.min(), theta.max(), 4 * len(theta))
    phi_plot = np.linspace(phi.min(), phi.max(), 4 * len(phi))
    x, y = np.meshgrid(phi_plot, theta_plot)

    interp_func = interpolate.RectBivariateSpline(theta, phi, Q)
    Q_fine = interp_func(theta_plot, phi_plot)

    target_latitude = 0.0
    latitude_degrees = theta_plot * rad
    lat_idx = np.argmin(np.abs(latitude_degrees - target_latitude))

    q_eq = Q_fine[lat_idx, :]
    phi_max_idx = np.argmax(q_eq)
    lon0 = phi_plot[phi_max_idx] * rad

    if abs(lon0) > 90:
        lon0 = lon0 - 360 / m * (m // 2)
        if lon0 < -180:
            lon0 += 360

    return Q_fine, Q_max, title, x, y, lon0


def draw_surface(fig, axspec, data, m, qty_i=0, norm_i=1.0):
    Q, Q_max, title, x, y, lon0 = get_surface_plot_data(data, m, qty_i, norm_i)

    proj = ccrs.Orthographic(central_longitude=lon0, central_latitude=30.0)
    ax = fig.add_subplot(axspec, projection=proj)
    ax.set_global()

    im = ax.pcolormesh(
        x * rad, y * rad, Q,
        cmap='seismic',
        transform=ccrs.PlateCarree(),
        shading='gouraud',
        vmin=-norm_i,
        vmax=norm_i
    )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linewidth=grid_lw,
        color='k',
        linestyle='--'
    )
    gl.xlocator = mticker.FixedLocator(np.linspace(lon0, lon0 + 360, 7) % 360 - 180)
    gl.ylocator = mticker.FixedLocator(np.linspace(-90, 90, 7))

    return ax, im, title, lon0


deg = np.pi / 180.0
rad = 180.0 / np.pi
grid_lw = 0.6
def get_surface_plot_obs(data, m, qty_i=0, norm_i=None):
    """
    Reconstruct only u_theta(lat, phi) = ef_uthe(lat) * exp(i m phi)
    and return the real part on a longitude-latitude grid.

    Returns
    -------
    Q      : 2D field to plot
    Q_max  : symmetric color normalization
    title  : plot title
    x      : longitudes in radians, 2D
    y      : latitudes in radians, 2D
    lon0   : central longitude for orthographic projection
    """
    ef_uthe = np.asarray(data["ef_uthe"])
    lats = np.asarray(data["lats"])   # degrees

    # Make sure latitude increases from south to north
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        ef_uthe = ef_uthe[::-1]

    # Longitude grid
    phi = np.linspace(-np.pi, np.pi, 361)   # radians
    PHI, LAT = np.meshgrid(phi, lats * deg)

    # Full complex reconstruction
    Utheta = ef_uthe[:, None] * np.exp(1j * m * PHI)

    # Only the real part
    Q = Utheta.real

    # Symmetric normalization
    if norm_i is None:
        Q_max = np.nanmax(np.abs(Q))
    else:
        Q_max = float(norm_i)

    title = rf"$\Re(u_\theta)$, $m={m}$"
    x = PHI
    y = LAT
    lon0 = 0.0

    return Q, Q_max, title, x, y, lon0


def draw_obs(fig, axspec, data, m, qty_i=0, norm_i=None):
    Q, Q_max, title, x, y, lon0 = get_surface_plot_obs(data, m, qty_i, norm_i)

    proj = ccrs.Orthographic(central_longitude=lon0, central_latitude=30.0)
    ax = fig.add_subplot(axspec, projection=proj)
    ax.set_global()

    im = ax.pcolormesh(
        x * rad, y * rad, Q,
        cmap="seismic",
        transform=ccrs.PlateCarree(),
        shading="gouraud",   # safer than gouraud with Cartopy pcolormesh
        vmin=-Q_max,
        vmax=Q_max
    )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linewidth=grid_lw,
        color="k",
        linestyle="--"
    )
    gl.xlocator = mticker.FixedLocator((np.linspace(lon0, lon0 + 360, 7) % 360) - 180)
    gl.ylocator = mticker.FixedLocator(np.linspace(-90, 90, 7))

    # ax.set_title(title)
    return ax, im, title, lon0
# ============================================================
# Meridional helpers
# ============================================================
def get_meridional_plot_data(data, norm_i=1.0, ph=None):
    utsurf = data['utsurf'].T
    v_fac = norm_i / np.max(np.abs(utsurf))

    r = data['r'].reshape(-1)
    theta = data['theta'].reshape(-1)

    if ph is None:
        utmid_complex = data['utmid']
        eq_idx = len(theta) // 2
        ph = np.angle(utmid_complex[eq_idx, -1])

    upmid = (data['upmid'] * np.exp(-1j * ph)).imag * v_fac
    utmid = (data['utmid'] * np.exp(-1j * ph)).real * v_fac

    outerx = np.max(r) * np.sin(theta)
    outery = np.max(r) * np.cos(theta)
    innerx = np.min(r) * np.sin(theta)
    innery = np.min(r) * np.cos(theta)
    RZx = 0.71 * np.sin(theta)
    RZy = 0.71 * np.cos(theta)

    x0 = np.outer(r, np.sin(theta))
    polex = np.min(x0) * np.ones_like(r)

    r1d = r.copy()
    theta1d = theta[::-1].copy()

    rfine = np.linspace(r1d.min(), r1d.max(), 4 * len(r1d))
    thetafine = np.linspace(theta1d.min(), theta1d.max(), 4 * len(theta1d))

    interp_ut = interpolate.RectBivariateSpline(theta1d, r1d, utmid[::-1, :])
    interp_up = interpolate.RectBivariateSpline(theta1d, r1d, upmid[::-1, :])

    utmid_fine = interp_ut(thetafine, rfine)
    upmid_fine = interp_up(thetafine, rfine)

    x_fine = np.outer(rfine, np.sin(thetafine))
    y_fine = np.outer(rfine, np.cos(thetafine))

    pdata = {
        'x': x_fine,
        'y': y_fine,
        'utmid': utmid_fine,
        'upmid': upmid_fine,
        'outerx': outerx,
        'outery': outery,
        'innerx': innerx,
        'innery': innery,
        'RZx': RZx,
        'RZy': RZy,
        'polex': polex,
        'rs': r,
    }

    if have_diffrot:
        Om0 = 456.0
        tempd = f_diff(rfine, thetafine).T
        pdata['diff_rott'] = (tempd - Om0) / Om0

    return pdata


def draw_meridional(fig, axspec, pdata, qty_i=0, norm_i=1.0, level=None):
    ax = fig.add_subplot(axspec)
    ax.axis('off')

    z = pdata['utmid'] if qty_i == 0 else pdata['upmid']

    c = ax.pcolormesh(
        pdata['x'], pdata['y'], z.T,
        cmap='seismic',
        vmin=-norm_i,
        vmax=norm_i,
        shading='gouraud'
    )

    ax.plot(pdata['outerx'], pdata['outery'], 'k', lw=edge_lw)
    ax.plot(pdata['innerx'], pdata['innery'], 'k', lw=edge_lw)
    ax.plot(pdata['RZx'], pdata['RZy'], 'k', lw=edge_lw, linestyle=':')
    ax.plot(pdata['polex'], pdata['rs'], 'k', lw=edge_lw)
    ax.plot(pdata['polex'], -pdata['rs'], 'k', lw=edge_lw)


    if have_diffrot and level is not None:
        try:
            ax.contour(
                pdata['x'], pdata['y'], pdata['diff_rott'].T,
                levels=[level],
                colors='k',
                linestyles='solid',
                linewidths=contour_lw
            )
        except Exception:
            pass

    ax.set_aspect('equal')
    ax.set_xlim(0, 1.05)
    return ax, c




times_idx = np.arange(118, 431) # 9 - 33 yrs

from scipy.signal import butter, filtfilt

freq_times_Rossby_linear =[[] for _ in range(17)]
grtr_times_Rossby_linear =[[] for _ in range(17)]
freq_times_Rossby =[[] for _ in range(17)]
grtr_times_Rossby =[[] for _ in range(17)]
freq_times_high_linear =[[] for _ in range(17)]
grtr_times_high_linear =[[] for _ in range(17)]
times = [[] for _ in range(17)]
r00=0.75
sigmar0=0.05



times_actual = np.arange(2004, 2023.1, 0.5)

freq_times_Rossby_torsional_only =[[] for _ in range(17)]
grtr_times_Rossby_torsional_only =[[] for _ in range(17)]
Delta_Omega_tilde =[[] for _ in range(17)]
Turbulent_viscosity = 7e12

DR_prefix = 'MDI36-4yr'
for time in times_actual:
    print(time)
    dir2 = '/scratch/seismo/mukhopadhyay/Eigenmodes/rotation/Torsional_oscillations_RZ/%s_nu_top_%de12/year_%.1f/' % (
            DR_prefix, Turbulent_viscosity / 1e12, time
        )
    dir1=dir2
    # dir1 = '/scratch/seismo/mukhopadhyay/Eigenmodes/magnetic/nu_%de12_delta_%de-7/%s_r0_%.2f_sigmar_%.2f_Pm%.2f/year_%.1f/'%(Turbulent_viscosity/1e12, del_r*1e7,field_prefix, r00, sigmar0,Pm, time)
    time_idx = round((time -2003)/10.7*12*(430-118)/(33-9)) +118
    save = False
    mode_idx = 0
    N_modes = 10
    m = 4
    norm = 1
    branch = 'Rossby_n0'

    import numpy as np
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import matplotlib.ticker as mticker
    from scipy.interpolate import RectBivariateSpline, interp1d
    import matplotlib.gridspec as gridspec
    from scipy import interpolate, ndimage



    dpi0 = 300


        # mode_freq = data['omega'] * 456


    surface_spec = ('Rossby_n0', 3)   # choose the one you want
    branch, m = surface_spec
    fig,ax=plt.subplots(1,1)
    panel_titles = []
    top_mappable = None
    bottom_surface_axes = []
    ms=np.arange(0,N_modes)
    for m0 in ms:
        print(m0)
        data=np.load(dir2+branch+'-%d_%d.npz'%(m0, m))
        freq=(data['omega'].real*456)
        freq2=(data['omega'].imag*456)
        u_test_theta= (data['utmid']*np.exp(-1j*0)).real
        upper_values = u_test_theta/np.max(np.abs(u_test_theta))
        lower_values = upper_values[::-1,:]  # Reverse the order for comparison.
        is_symmetric_theta = np.allclose(upper_values, lower_values, atol=1e-3)
        if is_symmetric_theta:
            mode_idx=m0
            break
    data = np.load(dir2 + branch + '-%d_%d.npz' % (mode_idx, m))


    ax_surf, im_s, title, lon0 = draw_surface(
    fig, 111, data, m, qty_i=qty, norm_i=norm
    )

    ax_surf.set_title(r'$u_\theta$ in %d'%time)

    # pdata = get_meridional_plot_data(data, norm_i=norm)

    # level = None
    # if have_diffrot:
    #     try:
    #         level = data['omega'].real / m
    #     except Exception:
    #         level = None

    # ax_merid, c = draw_meridional(
    #     fig, ax, pdata, qty_i=qty, norm_i=norm, level=level
# )





# %%
