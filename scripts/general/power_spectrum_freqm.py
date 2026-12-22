# %%
"""
Frequency-m power spectrum averaged over one latitude range (simple version).

A stripped-down companion to `power_spectra.py`: one dataset, one depth, one
latitude range, one figure. The figure has four panels (prograde velocity
u_phi, southward velocity u_theta, radial vorticity zeta_r, horizontal
divergence delta_h), each showing power averaged over the latitude range as a
function of azimuthal order m (x axis) and frequency (y axis).

Settings (top cell)
-------------------
DATASET    map_ID passed to `read_flowmaps` (e.g. 'hmi_rda_05_new_300').
DEPTH_IDX  index into that dataset's radius grid (HMI 5 deg maps:
           r = [0.99, 0.993, 0.995, 0.99725], -1 is the shallowest).
LAT_RANGE  (lo, hi) in signed degrees, inclusive. (-30, 30) averages both
           hemispheres up to 30 deg; (30, 60) the northern mid latitudes only.
SYM        'none' (default) for the plain spectra, or '+' / '-' to keep only
           equatorially symmetric / antisymmetric modes. As in
           `power_spectra.py` (SYM_CONVENTION = 'mode'), S = '+' takes u_phi
           '-', u_theta '+', zeta_r '+', delta_h '-'; S = '-' the opposite.
           With a symmetry, use a range symmetric about the equator.

The three scenario knobs (dataset, depth, latitude range) and the symmetry
appear in the figure title and the filename, so runs do not overwrite each
other. The title also gives the time span of the maps and the frequency
binning: power is averaged over BIN_F adjacent frequency bins, with BIN_F
chosen so that about N_FREQ_BINS bins span FREQ_LIM. With FREQ_SMOOTH =
'running' the same BIN_F is used as a running boxcar instead, keeping the full
frequency grid (filename suffix _run<BIN_F>). SMOOTH_NHZ sets the width in
nHz directly (32 nHz matches the boxcar of Mandal & Kosovichev 2026).

Comparison with Mandal & Kosovichev (2026, arXiv:2612.22887), Fig. 1
-------------------------------------------------------------------
NORM_PER_M   divides each m column by its maximum, separately for nu > 0 and
             nu < 0, as in their Fig. 1 (filename suffix _norm).
SHOW_MHD_ROSSBY overlays their MHD Rossby branches (Eqs. 1-3, V_A = 416,
             1156, 1988 cm/s) and their Table 1 frequencies (suffix _mhd).
Their frequencies are in a frame rotating at 453.1 nHz and are shifted here by
-m (456.0 - 453.1) nHz into the Carrington frame of the maps. Their modes are
sectoral and toroidal, so compare against zeta_r and u_theta with SYM = '+'.
Latitudes sampled less than MIN_COVERAGE of the time are dropped from the
average (their amplitude-corrected power is amplified noise).

NORM_BAND (overrides NORM_PER_M) divides each m column by its maximum inside a
band of half-width NORM_BAND_HW that tracks the prograde branch in
NORM_BAND_REF (u_phi by default): centred on NORM_BAND_C0 at the first m, then
at each next m on the peak within +-NORM_BAND_SEARCH of the previous centre +
NORM_BAND_SLOPE (the advection slope, ~7.5 nHz per m). The same band is used
in all four panels, or with NORM_BAND_REF = None each panel tracks its own
(suffix _each). Band edges are drawn as red dashed lines; power outside the
band can exceed 1 and saturates (filename suffix _normband<HW>).

Inputs : flow maps only (`read_flowmaps`).
Output : FIG_DIR/power_spectra/powspec_freqm_simple_<dataset>_r<r>_lat<lo>to<hi>_<sym>
         [_run<BIN_F>][_normband<HW>[_each] | _norm][_mhd].png
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from inertial_mode.config import ensure_dir, FIG_DIR
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)
from scipy.ndimage import uniform_filter1d

from inertial_mode.binning import bin_1d_freq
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
LAT_RANGE = (-30., 30.)            # signed latitude, degrees, inclusive
SYM       = 'none'                 # 'none', '+' or '-' (mode symmetry)

lmmax    = 40               # spherical-harmonic truncation for vorticity/divergence
ac_type  = 'old2'           # amplitude correction
M_LIM    = (1, 36)          # azimuthal orders shown (m=0 dominates the colour scale)
FREQ_LIM = (-300, 300)      # nHz, y axis
N_FREQ_BINS = 40            # power is averaged in frequency so that about this many
                            # bins span FREQ_LIM (factor in the title); 0 = no binning
FREQ_SMOOTH = 'bin'         # 'bin': average BIN_F adjacent bins into one (coarser grid);
                            # 'running': running mean over BIN_F bins, full grid kept
SMOOTH_NHZ = None           # if set (nHz), BIN_F = SMOOTH_NHZ / dnu instead of
                            # coming from N_FREQ_BINS (32 = Mandal & Kosovichev 2026)
MIN_COVERAGE = 0.15         # drop latitudes sampled less than this fraction of the time
CLIP_PCT = 99.0             # colour scale saturates at this percentile of the plotted window
CMAP     = 'Greys'
NORM_PER_M = False          # divide each m column by its maximum, separately for
                            # nu > 0 and nu < 0 (as Fig. 1 of Mandal & Kosovichev 2026)
SHOW_MHD_ROSSBY = False     # overlay the MHD Rossby-wave branches of that paper
NORM_BAND = False           # divide each m column by its maximum inside a band that
                            # tracks the prograde branch (overrides NORM_PER_M)
NORM_BAND_HW = 50.          # nHz, half-width of that band
NORM_BAND_C0 = 0.           # nHz, band centre at the first m of M_LIM
NORM_BAND_REF = 'up'        # quantity whose branch is tracked; band used in all panels
                            # (None: each panel tracks its own branch)
NORM_BAND_SLOPE = 7.5       # nHz per m, expected rise of the branch between m and m+1
NORM_BAND_SEARCH = 15.      # nHz, search half-width around the expected centre
save_fig = True

OUT_DIR = ensure_dir(f'{FIG_DIR}/power_spectra')

# %%
# ----------------------------------------------------------------- load data
up, ut, lat, lon, r_grid, t, dtt = read_flowmaps(DATASET)
r_sel = float(r_grid[DEPTH_IDX])
up, ut = up[:, DEPTH_IDX][:, None], ut[:, DEPTH_IDX][:, None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)

nt, nr, nlat, nlon = up.shape
lmmax_eff = min(lmmax, (nlat - 1) // 2, (nlon - 1) // 2)   # shtns grid limits
if lmmax_eff != lmmax:
    print(f'lmmax {lmmax} -> {lmmax_eff} (limited by the {nlat}x{nlon} grid)')
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax_eff, lmmax_eff)

freq_sh = np.fft.fftshift(calculate_frequency(nt, dtt))
u_factor = 2e-9 * dtt / (nt * nlon * nlon)   # -> power per nHz, one-sided

coverage = np.isfinite(up).sum(axis=(0, 1, 3)) / (nt * nr * nlon)
lat_mask = (lat >= LAT_RANGE[0]) & (lat <= LAT_RANGE[1]) & (coverage >= MIN_COVERAGE)
if not lat_mask.any():
    raise ValueError(f'no latitudes in {LAT_RANGE} with coverage >= '
                     f'{MIN_COVERAGE:.0%} for {DATASET}')
lat_in = lat[lat_mask]
print(f'{DATASET}: r={r_sel:.5f}, lat {lat_in.min():.1f} to {lat_in.max():.1f} deg '
      f'({lat_mask.sum()} rows), dnu={abs(freq_sh[1] - freq_sh[0]):.2f} nHz')

# %%
# ------------------------------------------- transforms, averaged over the band
QUANTITIES = {'up': up, 'ut': ut, 'vort': vort, 'div': div}
LABELS = {'up': r'$u_\phi$', 'ut': r'$u_\theta$',
          'vort': r'$\zeta_r$', 'div': r'$\delta_h$'}
UNITS = {'up':   r'm$^2$ s$^{-2}$ nHz$^{-1}$',
         'ut':   r'm$^2$ s$^{-2}$ nHz$^{-1}$',
         'vort': r's$^{-2}$ nHz$^{-1}$',
         'div':  r's$^{-2}$ nHz$^{-1}$'}
MODE_PARITY = {'+':    {'up': '-', 'ut': '+', 'vort': '+', 'div': '-'},
               '-':    {'up': '+', 'ut': '-', 'vort': '-', 'div': '+'},
               'none': {q: 'none' for q in QUANTITIES}}

m_arr = np.arange(nlon // 2)
band_power = {}     # quantity -> (nfreq, nm), fftshifted in frequency
for qname, q in QUANTITIES.items():
    f = calculate_fft_custom_window(q, MODE_PARITY[SYM][qname], ac_type)
    p = np.abs(f[:, 0][:, lat_mask, :nlon // 2])**2 * u_factor
    del f
    band_power[qname] = np.fft.fftshift(np.nanmean(p, axis=1), axes=0)
    print(f'  done: {qname}')

# %%
# ----------------------------------------------------------------- plot
m_sel = (m_arr >= M_LIM[0]) & (m_arr <= M_LIM[1])
fw = (freq_sh >= FREQ_LIM[0]) & (freq_sh <= FREQ_LIM[1])
# Bin only the plotted window, so the bins tile FREQ_LIM.
dnu = abs(freq_sh[1] - freq_sh[0])
if SMOOTH_NHZ:
    BIN_F = max(1, round(SMOOTH_NHZ / dnu))
else:
    BIN_F = max(1, round(fw.sum() / N_FREQ_BINS)) if N_FREQ_BINS else 1


def smooth_in_freq(p):
    """Average (nfreq, nm) power over BIN_F frequency bins, restricted to FREQ_LIM.

    'bin' returns BIN_F-times fewer bins; 'running' keeps every bin and applies
    a boxcar of BIN_F bins, computed on the full axis so FREQ_LIM has no edge.
    """
    if FREQ_SMOOTH == 'running':
        return uniform_filter1d(p, BIN_F, axis=0, mode='nearest')[fw], freq_sh[fw]
    return bin_1d_freq(p[fw], freq_sh[fw], BIN_F)


f_ax = smooth_in_freq(band_power['up'])[1]
print(f'frequency smoothing ({FREQ_SMOOTH}) x{BIN_F} = {BIN_F * dnu:.1f} nHz: '
      f'{len(f_ax)} frequencies shown')

# ------------------------------- MHD Rossby branches (Mandal & Kosovichev 2026)
# Shallow-water MHD Rossby waves for sectoral modes (l = m) in a toroidal field
# B0 sin(theta), their Eqs. 1-3, and their fitted frequencies (Table 1). The
# paper's frequencies are in a frame rotating at OM_PAPER = 453.1 nHz (their
# hydrodynamic curve only fits the low-m ridge in that frame); our maps are in
# the Carrington frame, so everything is shifted by -m (OM_CARR - OM_PAPER).
OM_PAPER, OM_CARR = 453.1, 456.0        # nHz
R_PAPER = 0.98 * 6.957e8                # m, radius used for the Alfven term
VA_PAPER = {416: ('tab:red', '--', r'$\sigma_-$, $V_A=4.2$ m/s'),
            1156: ('tab:green', ':', r'$\sigma_\pm$, $V_A=11.6$ m/s'),
            1988: ('tab:blue', '--', r'$\sigma_+$, $V_A=19.9$ m/s')}   # cm/s
TABLE1_SLOW = {17: 44.42, 18: 39.09, 19: 44.03, 20: 70.27, 21: 80.70, 22: 81.86,
               23: 82.11, 24: 105.73, 25: 125.30, 26: 120.91, 27: 78.87,
               29: 120.59, 30: 151.51, 31: 190.42, 33: 193.63, 35: 185.01,
               36: 156.40, 37: 176.88, 38: 137.42}
TABLE1_FAST = {17: -46.73, 18: -62.60, 19: -59.60, 20: -47.37, 22: -59.09,
               23: -42.51, 24: -86.00, 25: -55.21, 26: -82.61, 27: -67.99,
               29: -94.77}


def mhd_rossby(m, va_cms):
    """Return (sigma_+, sigma_-, sigma_hydro) in nHz, Carrington frame."""
    m = np.asarray(m, dtype=float)
    om = 2 * np.pi * OM_PAPER * 1e-9
    L = m * (m + 1)
    va = va_cms / 100.
    a = -om / L
    b = np.sqrt(om**2 / L**2 + va**2 / R_PAPER**2 * (L - 2) / L)
    to_nhz = m / (2 * np.pi) * 1e9
    shift = -m * (OM_CARR - OM_PAPER)
    return ((a + b) * to_nhz + shift, (a - b) * to_nhz + shift,
            -2 * om / L * to_nhz + shift)


def track_band(p, f, m):
    """Centre (nHz) of the normalisation band for each m column of p (nfreq, nm).

    The first m is centred on NORM_BAND_C0. Each next centre is the frequency of
    the peak power within +-NORM_BAND_SEARCH of the previous centre plus
    NORM_BAND_SLOPE per step in m, so the band follows a prograde branch rising
    at about that slope without ratcheting onto noise. A copy is in
    power_spectrum_slices.py: keep the two in sync.
    """
    centres = np.empty(p.shape[1])
    c = NORM_BAND_C0
    for j in range(p.shape[1]):
        if j > 0:
            c_exp = c + NORM_BAND_SLOPE * (m[j] - m[j - 1])
            win = (np.abs(f - c_exp) <= NORM_BAND_SEARCH) & np.isfinite(p[:, j])
            c = f[win][np.argmax(p[win, j])] if win.any() else c_exp
        centres[j] = c
    return centres


if NORM_BAND:
    band_centres = {q: track_band(smooth_in_freq(band_power[NORM_BAND_REF or q])[0][:, m_sel],
                                  f_ax, m_arr[m_sel])
                    for q in QUANTITIES}


fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(9.0, 9.0),
                       sharex=True, sharey=True)
plt.subplots_adjust(hspace=0.10, wspace=0.40,
                    top=0.88, bottom=0.08, left=0.10, right=0.92)
ax = ax.ravel()

for i, qname in enumerate(QUANTITIES):
    p = smooth_in_freq(band_power[qname])[0][:, m_sel]
    sup = {'+': '^+', '-': '^-', 'none': ''}[MODE_PARITY[SYM][qname]]
    if NORM_BAND:
        centres = band_centres[qname]
        in_band = np.abs(f_ax[:, None] - centres[None, :]) <= NORM_BAND_HW
        p /= np.nanmax(np.where(in_band, p, np.nan), axis=0, keepdims=True)
        vmax, label = 1.0, f'$P[${LABELS[qname]}$]{sup}$ / max in band (per $m$)'
    elif NORM_PER_M:
        for half in (f_ax > 0, f_ax < 0):
            p[half] /= np.nanmax(p[half], axis=0, keepdims=True)
        p[f_ax == 0] = np.nan
        vmax, label = 1.0, f'$P[${LABELS[qname]}$]{sup}$ / max (per $m$, per sign)'
    else:
        vmax = np.nanpercentile(p, CLIP_PCT)
        # Put the power of ten in the colourbar label rather than as an offset
        # text above the colourbar, where it collides with the panel.
        expo = int(np.floor(np.log10(vmax)))
        p, vmax = p / 10.**expo, vmax / 10.**expo
        label = f'$P[${LABELS[qname]}$]{sup}$  [$10^{{{expo}}}$ {UNITS[qname]}]'
    mesh = ax[i].pcolormesh(m_arr[m_sel], f_ax, p, shading='auto', cmap=CMAP,
                            vmin=0, vmax=vmax, rasterized=True)
    cb = fig.colorbar(mesh, ax=ax[i], pad=0.02, fraction=0.046)
    cb.set_label(label, fontsize=10)
    cb.ax.tick_params(labelsize=9)

    if NORM_BAND:
        for edge in (centres - NORM_BAND_HW, centres + NORM_BAND_HW):
            ax[i].step(m_arr[m_sel], edge, where='mid', color='tab:red',
                       lw=1.0, ls='--')

    if SHOW_MHD_ROSSBY:
        mm = np.linspace(max(M_LIM[0], 2), M_LIM[1], 200)
        ax[i].plot(mm, mhd_rossby(mm, 0)[2], color='tab:orange', ls=':', lw=1.2,
                   label='hydrodynamic Rossby' if i == 0 else None)
        for va, (col, ls, lab) in VA_PAPER.items():
            sp, sm, _ = mhd_rossby(mm, va)
            branches = {416: (sm,), 1156: (sp, sm), 1988: (sp,)}[va]
            for k, br in enumerate(branches):
                ax[i].plot(mm, br, color=col, ls=ls, lw=1.2,
                           label=lab if (i == 0 and k == 0) else None)
        shift = OM_CARR - OM_PAPER
        for tab, col in ((TABLE1_SLOW, 'tab:blue'), (TABLE1_FAST, 'tab:red')):
            ms = np.array(list(tab))
            ax[i].plot(ms, np.array(list(tab.values())) - ms * shift, 'o',
                       mfc='none', mec=col, ms=4, mew=1.0,
                       label='M&K26 Table 1' if (i == 0 and col == 'tab:blue')
                       else None)

ax[0].set_xlim(M_LIM[0] - 0.5, M_LIM[1] + 0.5)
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

sym_title = {'none': '', '+': r', $S=+$', '-': r', $S=-$'}[SYM]
bin_title = '' if BIN_F == 1 else (
    f', running mean over {BIN_F} bins ({BIN_F * dnu:.1f} nHz)'
    if FREQ_SMOOTH == 'running' else
    f', binned $\\times{BIN_F}$ in frequency ({BIN_F * dnu:.1f} nHz)')
fig.suptitle(f'{DATASET}, $r/R_\\odot={r_sel:.5f}$, {t[0]:.2f}$-${t[-1]:.2f}\n'
             f'latitude ${lat_in.min():.1f}\\degree$ to '
             f'${lat_in.max():.1f}\\degree${sym_title}{bin_title}',
             y=0.975, fontsize=12)

if save_fig:
    sym_tag = {'+': 'sympos', '-': 'symneg', 'none': 'nosym'}[SYM]
    tag = (f'{DATASET}_r{r_sel:.5f}'
           f'_lat{LAT_RANGE[0]:g}to{LAT_RANGE[1]:g}').replace('.', 'p')
    stem = f'{OUT_DIR}/powspec_freqm_simple_{tag}_{sym_tag}'
    if FREQ_SMOOTH == 'running' and BIN_F > 1:
        stem += f'_run{BIN_F}'
    if NORM_BAND:
        stem += f'_normband{NORM_BAND_HW:g}' + ('' if NORM_BAND_REF else '_each')
    elif NORM_PER_M:
        stem += '_norm'
    if SHOW_MHD_ROSSBY:
        stem += '_mhd'
    plt.savefig(f'{stem}.png', dpi=300, bbox_inches='tight')
    print(stem)
    plt.close(fig)
