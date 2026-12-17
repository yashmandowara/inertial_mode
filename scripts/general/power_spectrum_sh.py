# %%
"""
Frequency-m power spectra of spherical-harmonic coefficients (one l - m).

Companion to `power_spectrum_freqm.py`. Instead of averaging power over a
latitude band, each field is projected onto spherical harmonics, the
coefficients are Fourier transformed in time, and one component (by default
l = m, the sectoral harmonics) is plotted against m and frequency. One figure,
four panels: prograde velocity u_phi, southward velocity u_theta, radial
vorticity zeta_r, horizontal divergence delta_h.

Procedure (for each of the four fields q, at one depth)
-------------------------------------------------------
1. Gap correction, as `ac_type = 'old2'` in `calculate_fft_custom_window`:
   unobserved points are set to 0, and each row of each map is multiplied by
   nlon / (observed longitudes in that map and row) and by nt / (maps in which
   that row is observed) (`find_amplitude_correction`).
2. Each map is projected onto spherical harmonics,
       a_lm(t) = int q Y_l^m* dOmega
               = (2 pi / nlon) sum_theta w(theta) P_l^m(theta) FFT_phi[q](theta, m),
   with Y_l^m orthonormal on the sphere and w = sin(theta) dtheta on the rows
   observed at least MIN_COVERAGE of the time (0 on all other rows).
3. a_lm(t) is Fourier transformed in time (frequency sign as in
   `calculate_frequency`: retrograde < 0, Carrington frame).
4. Power = |a_lm(nu)|^2 / 4 pi, as power per nHz (one-sided): the
   sphere-averaged power of that harmonic, in m^2 s^-2 nHz^-1 for the
   velocities and s^-2 nHz^-1 for zeta_r and delta_h. It is smoothed with a
   running mean of SMOOTH_NHZ in frequency and optionally normalised per m,
   separately for nu > 0 and nu < 0.
Steps 2 and 3 are linear and the gap correction is per row, so this equals
transforming in time first and projecting afterwards.

What l = m shows
----------------
The parity of Y_l^m about the equator is (-1)^(l-m): even l - m picks the
symmetric part of a field, odd l - m the antisymmetric part. For a sectoral
toroidal (Rossby) mode, zeta_r is exactly Y_m^m and u_theta is mostly l = m
(plus some l = m+2, m+4, ...), but u_phi is antisymmetric and has no l = m
part: it appears at l = m+1, m+3, ... Use L_MINUS_M = 1 to see it in u_phi.

Leakage
-------
The maps do not cover the polar caps, so the Y_l^m are not orthogonal on the
observed rows and power leaks between degrees of the same m. For the 5 deg HMI
maps it is negligible for m >= 16 at r = 0.99 (rows to +-70 deg) and for
m >= 8 at r = 0.99725 (+-77.5 deg). At lower m a pure harmonic keeps 60-80% of
its power at its own l (less for high l), the rest spread thinly over other
degrees (at most 2-5% in any one). Degrees above the grid limit
((nlat-1)//2 = 36) are not resolved and may also leak in.

Settings (top cell)
-------------------
DATASET, DEPTH_IDX   flow maps and depth, as in power_spectrum_freqm.py
L_MINUS_M            the component shown: l = m + L_MINUS_M
SMOOTH_NHZ           running-mean width in frequency, nHz (32 = the paper)
NORM_PER_M           divide each m column by its maximum, per frequency sign
SHOW_MHD_ROSSBY      overlay the hydrodynamic Rossby relation for l = m + L_MINUS_M
                     and, for L_MINUS_M = 0, the MHD branches and Table 1 of
                     Mandal & Kosovichev (2026), shifted from their 453.1 nHz
                     frame to the Carrington frame (-m 2.9 nHz)

Inputs : flow maps only (`read_flowmaps`).
Output : FIG_DIR/power_spectra/powspec_sh_<dataset>_r<r>_lm<L_MINUS_M>[_run<N>][_norm][_mhd].png
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.ndimage import uniform_filter1d
from scipy.special import sph_harm_y

from inertial_mode.config import ensure_dir, FIG_DIR
from inertial_mode.pipeline_v2 import (calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats,
                                       find_amplitude_correction, read_flowmaps)
from inertial_mode.plotting_helpers import math_ticklabel0

plt.rcParams['font.size'] = 13
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%
# ----------------------------------------------------------------- settings
DATASET   = 'hmi_rda_05_new_300'   # any map_ID accepted by read_flowmaps
DEPTH_IDX = -1                     # index into the dataset's radius grid
L_MINUS_M = 0                      # component shown: l = m + L_MINUS_M

lmmax     = 40              # SH truncation for vorticity / divergence (capped by the grid)
M_LIM     = (1, 36)         # azimuthal orders shown
FREQ_LIM  = (-300, 300)     # nHz, y axis
SMOOTH_NHZ = 32.            # running mean in frequency, nHz (None = no smoothing)
MIN_COVERAGE = 0.15         # rows observed less often than this get weight 0
CLIP_PCT  = 99.0            # colour scale saturates here (if not normalised)
CMAP      = 'Greys'
NORM_PER_M = True           # divide each m column by its max, per frequency sign
SHOW_MHD_ROSSBY = False     # overlay Rossby relations (see docstring)
save_fig  = True

OUT_DIR = ensure_dir(f'{FIG_DIR}/power_spectra')

# %%
# ------------------------------------------------- spherical-harmonic projection
def legendre_matrix(l_arr, m, colat_rad):
    """P_l^m(theta) for l in l_arr, shape (len(l_arr), nlat), with Y_l^m = P_l^m e^{im phi}
    orthonormal on the sphere (2 pi int P^2 sin dtheta = 1)."""
    return np.array([sph_harm_y(int(l), m, colat_rad, 0.0).real for l in l_arr])


def sh_coefficients(q_m, l_arr, m, colat_rad, w, nlon):
    """a_lm from the longitude FFT of a field at order m.

    q_m : (..., nlat) complex, np.fft.fft(q, axis=-1)[..., m] of the gap-corrected maps
    w   : (nlat,) sin(theta) dtheta on the rows used, 0 elsewhere
    Returns (..., len(l_arr)) coefficients a_lm = int q Y_l^m* dOmega.
    """
    P = legendre_matrix(l_arr, m, colat_rad)
    return 2 * np.pi / nlon * np.einsum('...k,lk->...l', q_m * w, P)


def rossby_hydro(m, l, om_frame=453.1, om_carr=456.0):
    """Hydrodynamic Rossby-Haurwitz frequency in nHz, Carrington frame."""
    return -2 * om_frame * m / (l * (l + 1.)) - m * (om_carr - om_frame)


# %%
# ----------------------------------------------------------------- load data
up, ut, lat, lon, r_grid, t, dtt = read_flowmaps(DATASET)
r_sel = float(r_grid[DEPTH_IDX])
up, ut = up[:, DEPTH_IDX][:, None], ut[:, DEPTH_IDX][:, None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
lmmax_eff = min(lmmax, (nlat - 1) // 2, (nlon - 1) // 2)   # shtns grid limits
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax_eff, lmmax_eff)
L_MAX = (nlat - 1) // 2                                     # degrees resolved by the grid

freq_sh = np.fft.fftshift(calculate_frequency(nt, dtt))
dnu = abs(freq_sh[1] - freq_sh[0])
p_factor = 2e-9 * dtt / nt / (4 * np.pi)   # |a(nu)|^2 -> sphere-averaged power per nHz

coverage = np.isfinite(up).sum(axis=(0, 1, 3)) / (nt * nr * nlon)
row_ok = coverage >= MIN_COVERAGE
colat_rad = np.deg2rad(colat)
w = np.sin(colat_rad) * np.deg2rad(abs(colat[1] - colat[0])) * row_ok
print(f'{DATASET}: r={r_sel:.5f}, rows used: lat {lat[row_ok].min():.1f} to '
      f'{lat[row_ok].max():.1f} deg ({row_ok.sum()} of {nlat}), dnu={dnu:.2f} nHz')

# %%
# -------------------- project each map onto Y_l^m, then FFT the coefficients in time
QUANTITIES = {'up': up, 'ut': ut, 'vort': vort, 'div': div}
LABELS = {'up': r'$u_\phi$', 'ut': r'$u_\theta$',
          'vort': r'$\zeta_r$', 'div': r'$\delta_h$'}
UNITS = {'up':   r'm$^2$ s$^{-2}$ nHz$^{-1}$',
         'ut':   r'm$^2$ s$^{-2}$ nHz$^{-1}$',
         'vort': r's$^{-2}$ nHz$^{-1}$',
         'div':  r's$^{-2}$ nHz$^{-1}$'}

m_max = min(M_LIM[1], L_MAX - L_MINUS_M)
m_arr = np.arange(m_max + 1)
power = {}          # quantity -> (nfreq, m_max + 1), fftshifted in frequency
for qname, q in QUANTITIES.items():
    nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(q)
    qc = np.nan_to_num(q) * nlon_by_nlonp * nt_by_ntp          # gap correction (as 'old2')
    q_lon = np.fft.fft(qc[:, 0], axis=-1)[..., :m_max + 1]     # (t, lat, m)
    del qc
    a = np.zeros((nt, m_max + 1), dtype=complex)               # a_{m+k, m}(t)
    for m in range(m_max + 1):
        a[:, m] = sh_coefficients(q_lon[..., m], [m + L_MINUS_M], m, colat_rad, w, nlon)[:, 0]
    del q_lon
    power[qname] = np.fft.fftshift(np.abs(np.fft.fft(a, axis=0))**2 * p_factor, axes=0)
    print(f'  done: {qname}')
del up, ut, vort, div

# %%
# ----------------------------------------------------------------- plot
m_sel = (m_arr >= M_LIM[0]) & (m_arr <= M_LIM[1])
fw = (freq_sh >= FREQ_LIM[0]) & (freq_sh <= FREQ_LIM[1])
f_ax = freq_sh[fw]
BIN_F = max(1, round(SMOOTH_NHZ / dnu)) if SMOOTH_NHZ else 1

# MHD Rossby branches of Mandal & Kosovichev (2026), as in power_spectrum_freqm.py
OM_PAPER, OM_CARR = 453.1, 456.0
R_PAPER = 0.98 * 6.957e8
VA_PAPER = {416: ('tab:red', '--', r'$\sigma_-$, $V_A=4.2$ m/s'),
            1156: ('tab:green', ':', r'$\sigma_\pm$, $V_A=11.6$ m/s'),
            1988: ('tab:blue', '--', r'$\sigma_+$, $V_A=19.9$ m/s')}
TABLE1_SLOW = {17: 44.42, 18: 39.09, 19: 44.03, 20: 70.27, 21: 80.70, 22: 81.86,
               23: 82.11, 24: 105.73, 25: 125.30, 26: 120.91, 27: 78.87,
               29: 120.59, 30: 151.51, 31: 190.42, 33: 193.63, 35: 185.01,
               36: 156.40, 37: 176.88, 38: 137.42}
TABLE1_FAST = {17: -46.73, 18: -62.60, 19: -59.60, 20: -47.37, 22: -59.09,
               23: -42.51, 24: -86.00, 25: -55.21, 26: -82.61, 27: -67.99,
               29: -94.77}


def mhd_rossby(m, va_cms):
    """(sigma_+, sigma_-) in nHz, Carrington frame, sectoral l = m."""
    m = np.asarray(m, dtype=float)
    om = 2 * np.pi * OM_PAPER * 1e-9
    L = m * (m + 1)
    a = -om / L
    b = np.sqrt(om**2 / L**2 + (va_cms / 100.)**2 / R_PAPER**2 * (L - 2) / L)
    to_nhz, shift = m / (2 * np.pi) * 1e9, -m * (OM_CARR - OM_PAPER)
    return (a + b) * to_nhz + shift, (a - b) * to_nhz + shift


lm_tex = '$l=m$' if L_MINUS_M == 0 else f'$l=m+{L_MINUS_M}$'
fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(9.0, 9.0), sharex=True, sharey=True)
plt.subplots_adjust(hspace=0.10, wspace=0.40, top=0.88, bottom=0.08, left=0.10, right=0.92)
ax = ax.ravel()
for i, qname in enumerate(QUANTITIES):
    p = uniform_filter1d(power[qname], BIN_F, axis=0, mode='nearest')[fw][:, m_sel]
    if NORM_PER_M:
        for half in (f_ax > 0, f_ax < 0):
            p[half] /= np.nanmax(p[half], axis=0, keepdims=True)
        p[f_ax == 0] = np.nan
        vmax, label = 1.0, f'$P[${LABELS[qname]}$]$, {lm_tex} / max (per $m$, per sign)'
    else:
        vmax = np.nanpercentile(p, CLIP_PCT)
        expo = int(np.floor(np.log10(vmax)))
        p, vmax = p / 10.**expo, vmax / 10.**expo
        label = f'$P[${LABELS[qname]}$]$, {lm_tex}  [$10^{{{expo}}}$ {UNITS[qname]}]'
    mesh = ax[i].pcolormesh(m_arr[m_sel], f_ax, p, shading='auto', cmap=CMAP,
                            vmin=0, vmax=vmax, rasterized=True)
    cb = fig.colorbar(mesh, ax=ax[i], pad=0.02, fraction=0.046)
    cb.set_label(label, fontsize=10)
    cb.ax.tick_params(labelsize=9)

    if SHOW_MHD_ROSSBY:
        mm = np.linspace(max(M_LIM[0], 1), m_max, 200)
        ax[i].plot(mm, rossby_hydro(mm, mm + L_MINUS_M), color='tab:orange', ls=':',
                   lw=1.2, label='hydrodynamic Rossby' if i == 0 else None)
        if L_MINUS_M == 0:
            for va, (col, ls_, lab) in VA_PAPER.items():
                sp, sm = mhd_rossby(mm, va)
                for k, br in enumerate({416: (sm,), 1156: (sp, sm), 1988: (sp,)}[va]):
                    ax[i].plot(mm, br, color=col, ls=ls_, lw=1.2,
                               label=lab if (i == 0 and k == 0) else None)
            for tab, col in ((TABLE1_SLOW, 'tab:blue'), (TABLE1_FAST, 'tab:red')):
                ms = np.array(list(tab))
                ax[i].plot(ms, np.array(list(tab.values())) - ms * (OM_CARR - OM_PAPER),
                           'o', mfc='none', mec=col, ms=4, mew=1.0,
                           label='M&K26 Table 1' if (i == 0 and col == 'tab:blue') else None)

ax[0].set_xlim(M_LIM[0] - 0.5, m_max + 0.5)
ax[0].set_ylim(*FREQ_LIM)
ax[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
for i in (0, 2):
    ax[i].set_ylabel('Frequency [nHz]')
for i in (2, 3):
    ax[i].set_xlabel('Azimuthal order $m$')
if SHOW_MHD_ROSSBY:
    ax[0].legend(loc='upper left', fontsize=7, framealpha=0.85)

smooth_title = (f', running mean over {BIN_F} bins ({BIN_F * dnu:.1f} nHz)'
                if BIN_F > 1 else '')
fig.suptitle(f'{DATASET}, $r/R_\\odot={r_sel:.5f}$, {t[0]:.2f}$-${t[-1]:.2f}\n'
             f'$Y_l^m$ coefficient {lm_tex}, rows ${lat[row_ok].min():.1f}\\degree$ to '
             f'${lat[row_ok].max():.1f}\\degree${smooth_title}', y=0.975, fontsize=12)

if save_fig:
    stem = (f'{OUT_DIR}/powspec_sh_' + f'{DATASET}_r{r_sel:.5f}'.replace('.', 'p')
            + f'_lm{L_MINUS_M}')
    if BIN_F > 1:
        stem += f'_run{BIN_F}'
    if NORM_PER_M:
        stem += '_norm'
    if SHOW_MHD_ROSSBY:
        stem += '_mhd'
    plt.savefig(f'{stem}.png', dpi=300, bbox_inches='tight')
    print(stem)
    plt.close(fig)
