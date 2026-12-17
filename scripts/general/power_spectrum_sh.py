# %%
"""
Frequency-m power spectra of the toroidal and poloidal flow, by spherical-harmonic degree l.

Companion to `power_spectrum_freqm.py`. Instead of averaging power over a
latitude band, the Fourier-transformed velocities are projected in latitude onto
vector spherical harmonics, which gives the power of the toroidal (vortical) and
poloidal (divergent) flow at each (l, m, nu).

Procedure
---------
1. u_theta (southward) and u_phi (prograde) at one depth are Fourier
   transformed in longitude and time (`calculate_fft_custom_window`, no
   symmetrisation, gap correction `ac_type`), as in the other spectrum scripts.
2. For each m and frequency, the amplitudes F_theta(lat), F_phi(lat) are
   projected onto the toroidal and poloidal vector harmonics of degree l,
       C_lm = (im/sin(theta) P_l^m,  -dP_l^m/dtheta)   (toroidal, = curl(Y r_hat))
       B_lm = (dP_l^m/dtheta,  im/sin(theta) P_l^m)    (poloidal, = grad_h Y)
   (P_l^m orthonormal on the sphere), with weights 2 pi sin(theta) dtheta over
   the latitude rows observed at least MIN_COVERAGE of the time (all other rows,
   including the unobserved polar caps, get weight 0):
       t_lm = sum_lat w (F_theta conj(C_theta) + F_phi conj(C_phi)) / l(l+1)
   and the same with B for the poloidal coefficient s_lm.
3. Power = |t_lm|^2 l(l+1) / 4 pi (the same for s_lm), in the units of the other
   scripts (m^2 s^-2 nHz^-1): the sphere-averaged velocity power of that
   harmonic. It is smoothed with a running mean of SMOOTH_NHZ in frequency and
   optionally normalised per m (or per l), separately for nu > 0 and nu < 0.
No symmetrisation is needed: the parity follows from l - m. Toroidal power with
even l - m is equatorially symmetric in vorticity (S = + in the other scripts);
l = m is the sectoral case of Mandal & Kosovichev (2026).

Leakage
-------
The maps do not cover the whole sphere, so the harmonics are not orthogonal on
the observed rows and power leaks between degrees l of the same m (and between
toroidal and poloidal). The third figure shows, for the actual row mask, the
fraction of the power of a pure harmonic (l', column) that comes out at l (row).
Read the spectra together with it. Leakage between different m (from the
per-time longitude gaps) is not included there; it is the same as in the other
spectrum scripts.

Settings (top cell)
-------------------
DATASET, DEPTH_IDX   flow maps and depth, as in power_spectrum_freqm.py
L_MINUS_M            the l - m values shown in figure 1 (one panel each)
M_PANELS             the m values shown in figures 2 and 3
L_MAX                highest degree projected (capped by the grid, (nlat-1)//2)
SMOOTH_NHZ           running-mean width in frequency, nHz (32 = the paper)
NORM_PER_M           normalise each column (m in fig. 1, l in fig. 2) by its max
SHOW_MHD_ROSSBY      overlay the hydrodynamic Rossby relation for each l on the
                     toroidal panels, and the MHD branches and Table 1 of
                     Mandal & Kosovichev (2026) on the l = m panel (shifted from
                     their 453.1 nHz frame to the Carrington frame)

Inputs : flow maps only (`read_flowmaps`).
Output : FIG_DIR/power_spectra/powspec_sh_<dataset>_r<r>_<what>[_run<N>][_norm][_mhd].png,
         <what> = tor_lm, pol_lm (fig. 1), fixedm (fig. 2), leakage (fig. 3).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.ndimage import uniform_filter1d
from scipy.special import sph_harm_y

from inertial_mode.config import ensure_dir, FIG_DIR
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       expand_grid_all_lats, read_flowmaps)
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

L_MINUS_M = (0, 1, 2, 3)    # figure 1: one panel per l - m
M_PANELS  = (4, 8, 16, 24)  # figures 2 and 3: one column per m
L_MAX     = 36              # highest degree projected (capped by the grid)
ac_type   = 'old2'          # amplitude (gap) correction
M_LIM     = (1, 36)         # azimuthal orders shown
FREQ_LIM  = (-300, 300)     # nHz, y axis
SMOOTH_NHZ = 32.            # running mean in frequency, nHz (None = no smoothing)
MIN_COVERAGE = 0.15         # rows observed less often than this get weight 0
CLIP_PCT  = 99.0            # colour scale saturates here (if not normalised)
CMAP      = 'Greys'
NORM_PER_M = True           # normalise each column, separately for nu > 0 and nu < 0
SHOW_MHD_ROSSBY = False     # overlay Rossby relations (see docstring)
save_fig  = True

OUT_DIR = ensure_dir(f'{FIG_DIR}/power_spectra')

# %%
# ------------------------------------------ vector spherical-harmonic projection
def vsh_basis(l_arr, m, colat_rad):
    """Latitude parts of the toroidal and poloidal vector harmonics of order m.

    Returns arrays of shape (len(l_arr), nlat):
    C_t, C_p  toroidal  (theta, phi) components, curl(Y r_hat) = (im/sin P, -dP/dtheta)
    B_t, B_p  poloidal  (theta, phi) components, grad_h Y = (dP/dtheta, im/sin P)
    P is orthonormal on the sphere (2 pi int P^2 sin dtheta = 1). Where
    sin(theta) = 0 the 1/sin terms are set to 0 (those rows get weight 0).
    """
    l_arr = np.asarray(l_arr)
    P = np.zeros((len(l_arr), len(colat_rad)))
    dP = np.zeros_like(P)
    for i, l in enumerate(l_arr):
        y, jac = sph_harm_y(int(l), m, colat_rad, 0.0, diff_n=1)
        P[i], dP[i] = y.real, jac[..., 0].real
    s = np.sin(colat_rad)
    P_over_s = np.divide(P, s, out=np.zeros_like(P), where=s > 1e-12)
    return 1j * m * P_over_s, -dP, dP, 1j * m * P_over_s


def vsh_project(F_t, F_p, l_arr, m, colat_rad, w):
    """Project (theta, phi) amplitudes at order m onto toroidal / poloidal harmonics.

    F_t, F_p : (..., nlat) complex, the order-m Fourier amplitudes of u_theta, u_phi
    w        : (nlat,) quadrature weights, 2 pi sin(theta) dtheta (0 on unused rows)
    Returns t, s of shape (..., len(l_arr)): the coefficients such that a field
    t C_lm + s B_lm (times e^{im phi}) gives back t and s on the full sphere.
    """
    C_t, C_p, B_t, B_p = vsh_basis(l_arr, m, colat_rad)
    L = np.asarray(l_arr) * (np.asarray(l_arr) + 1.)
    t = (np.einsum('...k,lk->...l', F_t * w, C_t.conj())
         + np.einsum('...k,lk->...l', F_p * w, C_p.conj())) / L
    s = (np.einsum('...k,lk->...l', F_t * w, B_t.conj())
         + np.einsum('...k,lk->...l', F_p * w, B_p.conj())) / L
    return t, s


def leakage_matrices(l_arr, m, colat_rad, w):
    """Power leakage for the row mask in w.

    Returns (TT, TP), shape (nl, nl): the fraction of the power of a pure
    toroidal harmonic l' (column) recovered as toroidal (TT) or poloidal (TP)
    power at l (row). On the full sphere TT is the identity and TP is 0.
    """
    C_t, C_p, _, _ = vsh_basis(l_arr, m, colat_rad)
    t, s = vsh_project(C_t, C_p, l_arr, m, colat_rad, w)   # rows: input l', cols: output l
    L = np.asarray(l_arr) * (np.asarray(l_arr) + 1.)
    # power ~ |coef|^2 l(l+1); the input has power l'(l'+1)
    TT = (np.abs(t)**2 * L[None, :] / L[:, None]).T
    TP = (np.abs(s)**2 * L[None, :] / L[:, None]).T
    return TT, TP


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
L_MAX_eff = min(L_MAX, (nlat - 1) // 2)
if L_MAX_eff != L_MAX:
    print(f'L_MAX {L_MAX} -> {L_MAX_eff} (limited by the {nlat}-row grid)')

freq_sh = np.fft.fftshift(calculate_frequency(nt, dtt))
dnu = abs(freq_sh[1] - freq_sh[0])
u_factor = 2e-9 * dtt / (nt * nlon * nlon)   # -> power per nHz, one-sided

coverage = np.isfinite(up).sum(axis=(0, 1, 3)) / (nt * nr * nlon)
row_ok = coverage >= MIN_COVERAGE
colat_rad = np.deg2rad(colat)
w = 2 * np.pi * np.sin(colat_rad) * np.deg2rad(abs(colat[1] - colat[0])) * row_ok
print(f'{DATASET}: r={r_sel:.5f}, rows used: lat {lat[row_ok].min():.1f} to '
      f'{lat[row_ok].max():.1f} deg ({row_ok.sum()} of {nlat}), dnu={dnu:.2f} nHz')

# %%
# ------------------------------------------ transforms and projection
m_max = min(M_LIM[1], L_MAX_eff)
F_t = calculate_fft_custom_window(ut, 'none', ac_type)[:, 0, :, :m_max + 1]
F_p = calculate_fft_custom_window(up, 'none', ac_type)[:, 0, :, :m_max + 1]
del up, ut

l_all = np.arange(L_MAX_eff + 1)
P_tor = np.full((nt, L_MAX_eff + 1, m_max + 1), np.nan)   # (nu, l, m), fftshifted in nu
P_pol = np.full_like(P_tor, np.nan)
for m in range(1, m_max + 1):
    ls = l_all[m:]
    tc, sc = vsh_project(F_t[..., m], F_p[..., m], ls, m, colat_rad, w)
    L = ls * (ls + 1.)
    P_tor[:, m:, m] = np.fft.fftshift(np.abs(tc)**2 * L / (4 * np.pi) * u_factor, axes=0)
    P_pol[:, m:, m] = np.fft.fftshift(np.abs(sc)**2 * L / (4 * np.pi) * u_factor, axes=0)
del F_t, F_p
print('projection done')

# %%
# ----------------------------------------------------------------- plots
fw = (freq_sh >= FREQ_LIM[0]) & (freq_sh <= FREQ_LIM[1])
BIN_F = max(1, round(SMOOTH_NHZ / dnu)) if SMOOTH_NHZ else 1
f_ax = freq_sh[fw]


def smooth(p):
    """Running mean of BIN_F bins along frequency (axis 0), cut to FREQ_LIM."""
    return uniform_filter1d(p, BIN_F, axis=0, mode='nearest')[fw]


def normalise(p):
    """Divide each column by its max, separately for nu > 0 and nu < 0."""
    p = p.copy()
    for half in (f_ax > 0, f_ax < 0):
        with np.errstate(invalid='ignore'):
            p[half] /= np.nanmax(p[half], axis=0, keepdims=True)
    p[f_ax == 0] = np.nan
    return p


def show(ax, x, p, label, fig):
    if NORM_PER_M:
        p, vmax, lab = normalise(p), 1.0, f'{label} / max'
    else:
        vmax = np.nanpercentile(p, CLIP_PCT)
        expo = int(np.floor(np.log10(vmax)))
        p, vmax = p / 10.**expo, vmax / 10.**expo
        lab = f'{label}  [$10^{{{expo}}}$ m$^2$ s$^{{-2}}$ nHz$^{{-1}}$]'
    mesh = ax.pcolormesh(x, f_ax, p, shading='auto', cmap=CMAP, vmin=0, vmax=vmax,
                         rasterized=True)
    cb = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(lab, fontsize=10)
    cb.ax.tick_params(labelsize=9)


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


def overlay_lm(ax, k, legend):
    mm = np.linspace(max(M_LIM[0], 1), M_LIM[1], 200)
    ax.plot(mm, rossby_hydro(mm, mm + k), color='tab:orange', ls=':', lw=1.2,
            label='hydrodynamic Rossby' if legend else None)
    if k != 0:
        return
    for va, (col, ls_, lab) in VA_PAPER.items():
        sp, sm = mhd_rossby(mm, va)
        for j, br in enumerate({416: (sm,), 1156: (sp, sm), 1988: (sp,)}[va]):
            ax.plot(mm, br, color=col, ls=ls_, lw=1.2,
                    label=lab if (legend and j == 0) else None)
    for tab, col in ((TABLE1_SLOW, 'tab:blue'), (TABLE1_FAST, 'tab:red')):
        ms = np.array(list(tab))
        ax.plot(ms, np.array(list(tab.values())) - ms * (OM_CARR - OM_PAPER), 'o',
                mfc='none', mec=col, ms=4, mew=1.0,
                label='M&K26 Table 1' if (legend and col == 'tab:blue') else None)


def axis_format(ax, xlabel):
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
    ax.set_ylim(*FREQ_LIM)


smooth_title = (f'running mean over {BIN_F} bins ({BIN_F * dnu:.1f} nHz)'
                if BIN_F > 1 else 'no smoothing')
base_title = (f'{DATASET}, $r/R_\\odot={r_sel:.5f}$, {t[0]:.2f}$-${t[-1]:.2f}\n'
              f'rows ${lat[row_ok].min():.1f}\\degree$ to ${lat[row_ok].max():.1f}\\degree$, '
              f'{smooth_title}')
stem = f'{OUT_DIR}/powspec_sh_' + f'{DATASET}_r{r_sel:.5f}'.replace('.', 'p')
suffix = (f'_run{BIN_F}' if BIN_F > 1 else '') + ('_norm' if NORM_PER_M else '') \
    + ('_mhd' if SHOW_MHD_ROSSBY else '')


def finish(fig, name):
    if save_fig:
        fig.savefig(f'{stem}_{name}{suffix}.png', dpi=300, bbox_inches='tight')
        print(f'{stem}_{name}{suffix}')
        plt.close(fig)


# ---- figure 1: (m, nu) at fixed l - m, toroidal and poloidal
m_show = np.arange(M_LIM[0], m_max + 1)
for kind, P in (('tor', P_tor), ('pol', P_pol)):
    n = len(L_MINUS_M)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4.5 * nrow),
                           sharex=True, sharey=True, squeeze=False)
    plt.subplots_adjust(hspace=0.12, wspace=0.40, top=0.88)
    ax = ax.ravel()
    for i, k in enumerate(L_MINUS_M):
        p = np.full((fw.sum(), len(m_show)), np.nan)
        for j, m in enumerate(m_show):
            if m + k <= L_MAX_eff:
                p[:, j] = smooth(P[:, m + k, m][:, None])[:, 0]
        sym = '+' if (k % 2 == 0) == (kind == 'tor') else '-'
        name = 'T' if kind == 'tor' else 'S'
        show(ax[i], m_show, p, f'$P_{name}$, $l-m={k}$ ($S={sym}$)', fig)
        if SHOW_MHD_ROSSBY and kind == 'tor':
            overlay_lm(ax[i], k, legend=(i == 0))
        axis_format(ax[i], 'm')
    for a in ax[len(L_MINUS_M):]:
        a.set_visible(False)
    ax[0].set_xlim(M_LIM[0] - 0.5, m_max + 0.5)
    for a in ax[::ncol]:
        a.set_ylabel('Frequency [nHz]')
    for a in ax[-ncol:]:
        a.set_xlabel('Azimuthal order $m$')
    if SHOW_MHD_ROSSBY and kind == 'tor':
        ax[0].legend(loc='upper left', fontsize=7, framealpha=0.85)
    word = 'toroidal (vortical)' if kind == 'tor' else 'poloidal (divergent)'
    fig.suptitle(f'{word} power by degree; {base_title}', y=0.975, fontsize=11)
    finish(fig, f'{kind}_lm')

# ---- figure 2: (l, nu) at fixed m
mp = [m for m in M_PANELS if m <= m_max]
fig, ax = plt.subplots(2, len(mp), figsize=(4.2 * len(mp), 8.4), sharey=True,
                       squeeze=False)
plt.subplots_adjust(hspace=0.25, wspace=0.45, top=0.88)
for j, m in enumerate(mp):
    ls = l_all[m:]
    for i, (name, P) in enumerate((('T', P_tor), ('S', P_pol))):
        show(ax[i, j], ls, smooth(P[:, m:, m]), f'$P_{name}$, $m={m}$', fig)
        if SHOW_MHD_ROSSBY and name == 'T':
            ax[i, j].plot(ls, rossby_hydro(m, ls), 'o', mfc='none', mec='tab:orange',
                          ms=4, label='hydrodynamic Rossby' if j == 0 else None)
        axis_format(ax[i, j], 'l')
        ax[i, j].set_xlim(m - 0.5, L_MAX_eff + 0.5)
        ax[i, j].set_xlabel('Degree $l$')
    ax[0, j].set_title(f'$m={m}$', fontsize=12)
ax[0, 0].set_ylabel('Toroidal: frequency [nHz]')
ax[1, 0].set_ylabel('Poloidal: frequency [nHz]')
if SHOW_MHD_ROSSBY:
    ax[0, 0].legend(loc='lower right', fontsize=7)
fig.suptitle(f'power by degree at fixed $m$; {base_title}', y=0.98, fontsize=11)
finish(fig, 'fixedm')

# ---- figure 3: leakage matrices for the row mask
fig, ax = plt.subplots(2, len(mp), figsize=(4.0 * len(mp), 8.0), squeeze=False)
plt.subplots_adjust(hspace=0.30, wspace=0.40, top=0.88)
for j, m in enumerate(mp):
    ls = l_all[m:]
    TT, TP = leakage_matrices(ls, m, colat_rad, w)
    for i, (Mx, lab) in enumerate(((TT, 'toroidal $\\to$ toroidal'),
                                   (TP, 'toroidal $\\to$ poloidal'))):
        im = ax[i, j].pcolormesh(ls, ls, Mx, shading='auto', cmap='viridis',
                                 vmin=0, vmax=1)
        ax[i, j].set_aspect('equal')
        ax[i, j].set_title(f'$m={m}$: {lab}', fontsize=10)
        ax[i, j].set_xlabel("input $l'$")
        ax[i, j].set_ylabel('recovered $l$')
        fig.colorbar(im, ax=ax[i, j], fraction=0.046, pad=0.03)
fig.suptitle(f'power leakage for the observed rows ($\\geq${MIN_COVERAGE:.0%} coverage); '
             f'{DATASET}, $r/R_\\odot={r_sel:.5f}$', y=0.97, fontsize=11)
finish(fig, 'leakage')
