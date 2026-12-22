# %%
"""
Waterfall of 1D power spectra (frequency slices, one per m) along a tracked branch.

Companion to `power_spectrum_freqm.py`: the same band-averaged power (one
dataset, one depth, one latitude range, one symmetry), shown as one 1D spectrum
per azimuthal order m, stacked vertically, in four columns (u_phi, u_theta,
zeta_r, delta_h). It is meant to check whether a series of peaks seen in the
frequency-m diagram is a real branch of modes: a branch shows up as peaks that
line up from one m to the next, noise as wiggles that do not.

Two figures per run:
  _power  raw power (light, background) and power smoothed by a running mean
          over SMOOTH_NHZ (dark). Each m is divided by the maximum of the
          smoothed power inside the tracked band (as NORM_BAND in
          power_spectrum_freqm.py), so the band peak is one step high; power
          above that is clipped at CLIP_STEPS.
  _snr    the same two curves divided by a background, the running median of
          the smoothed power over BG_NHZ (the smoothed power is nearly Gaussian,
          so its median is close to its mean; the median of the raw, chi^2-like
          power would sit below the mean and bias S/N up): signal-to-noise,
          1 = background. Each m is drawn with its baseline (S/N = 1) on the m
          level and S/N - 1 scaled by SNR_GAIN. The dotted line is an empirical
          noise guide for each m, 1 + NOISE_SIGMA * sigma_m, with sigma_m the
          robust spread (1.4826 x MAD) of that m's smoothed S/N over FREQ_LIM;
          smoothed S/N above it is filled. Empirical, because neighbouring
          frequency bins are correlated (gap correction, window), so the
          1/sqrt(BIN_F) of independent bins underestimates the scatter.

The tracked band (red: centre, dashed: +-NORM_BAND_HW) is computed as in
`power_spectrum_freqm.py` (keep `track_band` in sync with it): centred on
NORM_BAND_C0 at the first m, then at each next m on the peak of the smoothed
power within +-NORM_BAND_SEARCH of the previous centre + NORM_BAND_SLOPE.
NORM_BAND_REF = None tracks each component separately, 'up' tracks u_phi and
uses that band for all four.

Settings (top cell)
-------------------
DATASET, DEPTH_IDX, LAT_RANGE, SYM, lmmax, ac_type, MIN_COVERAGE: as in
power_spectrum_freqm.py. M_LIM: m range (one slice per m). FREQ_LIM: plotted
frequency window (nHz). SMOOTH_NHZ: running-mean width. BG_NHZ: width of the
running median used as background for _snr.

Inputs : flow maps only (`read_flowmaps`).
Output : FIG_DIR/power_spectra/powspec_slices_<dataset>_r<r>_lat<lo>to<hi>_<sym>
         _run<BIN_F>_band<HW>[_each]_{power,snr}.png
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, uniform_filter1d

from inertial_mode.config import ensure_dir, FIG_DIR
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)

plt.rcParams['font.size'] = 13
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['xtick.top'] = True

# %%
# ----------------------------------------------------------------- settings
DATASET   = 'hmi_rda_05_new_300'   # any map_ID accepted by read_flowmaps
DEPTH_IDX = -1                     # index into the dataset's radius grid
LAT_RANGE = (-10., 10.)            # signed latitude, degrees, inclusive
SYM       = '+'                    # 'none', '+' or '-' (mode symmetry)

lmmax    = 40               # spherical-harmonic truncation for vorticity/divergence
ac_type  = 'old2'           # amplitude correction
MIN_COVERAGE = 0.15         # drop latitudes sampled less than this fraction of the time
M_LIM    = (1, 36)          # one slice per m (capped at the grid's Nyquist m)
FREQ_LIM = (-400, 600)      # nHz, plotted window
SMOOTH_NHZ = 32             # nHz, running mean of the dark curve
BG_NHZ   = 200              # nHz, running median of the smoothed power = background (_snr)

NORM_BAND_HW = 50.          # nHz, half-width of the tracked band
NORM_BAND_C0 = 0.           # nHz, band centre at the first m of M_LIM
NORM_BAND_REF = None        # None: each component tracks its own; 'up': u_phi for all
NORM_BAND_SLOPE = 7.5       # nHz per m, expected rise of the branch between m and m+1
NORM_BAND_SEARCH = 15.      # nHz, search half-width around the expected centre

CLIP_STEPS = 1.5            # _power: curves clipped at this many steps above their m level
SNR_GAIN = 0.5              # _snr: steps per unit of S/N - 1 (S/N = 3 reaches the next m)
NOISE_SIGMA = 3.            # _snr: noise guide at 1 + NOISE_SIGMA * (robust spread of S/N), per m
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
dnu = abs(freq_sh[1] - freq_sh[0])
print(f'{DATASET}: r={r_sel:.5f}, lat {lat_in.min():.1f} to {lat_in.max():.1f} deg '
      f'({lat_mask.sum()} rows), dnu={dnu:.2f} nHz')

# %%
# ------------------------------------------- transforms, averaged over the band
QUANTITIES = {'up': up, 'ut': ut, 'vort': vort, 'div': div}
LABELS = {'up': r'u_\phi', 'ut': r'u_\theta', 'vort': r'\zeta_r', 'div': r'\delta_h'}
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
# ------------------------------------------- smoothing, background, band tracking
m_sel = (m_arr >= M_LIM[0]) & (m_arr <= M_LIM[1])
m_plot = m_arr[m_sel]
fw = (freq_sh >= FREQ_LIM[0]) & (freq_sh <= FREQ_LIM[1])
f_ax = freq_sh[fw]
BIN_F = max(1, round(SMOOTH_NHZ / dnu))
BG_BINS = max(3, round(BG_NHZ / dnu)) | 1     # odd
print(f'running mean x{BIN_F} = {BIN_F * dnu:.1f} nHz, background median over '
      f'{BG_BINS} bins = {BG_BINS * dnu:.0f} nHz')

# full frequency axis first, so FREQ_LIM has no edge effects
raw = {q: band_power[q][:, m_sel] for q in QUANTITIES}
smooth = {q: uniform_filter1d(raw[q], BIN_F, axis=0, mode='nearest') for q in QUANTITIES}
bg = {q: median_filter(smooth[q], size=(BG_BINS, 1), mode='nearest') for q in QUANTITIES}
raw = {q: v[fw] for q, v in raw.items()}
smooth = {q: v[fw] for q, v in smooth.items()}
bg = {q: v[fw] for q, v in bg.items()}

# empirical noise guide per (quantity, m): 1 + NOISE_SIGMA x robust spread of the smoothed S/N
noise_guide = {}
for q in QUANTITIES:
    snr = smooth[q] / bg[q]
    mad = np.nanmedian(np.abs(snr - np.nanmedian(snr, axis=0)), axis=0)
    noise_guide[q] = 1 + NOISE_SIGMA * 1.4826 * mad
    print(f'  {q}: noise guide S/N {noise_guide[q].min():.2f} to {noise_guide[q].max():.2f}')


def track_band(p, f, m):
    """Centre (nHz) of the tracked band for each m column of p (nfreq, nm).

    Same as in power_spectrum_freqm.py: the first m is centred on NORM_BAND_C0;
    each next centre is the frequency of the peak power within +-NORM_BAND_SEARCH
    of the previous centre plus NORM_BAND_SLOPE per step in m.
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


band_centres = {q: track_band(smooth[NORM_BAND_REF or q], f_ax, m_plot) for q in QUANTITIES}

# %%
# ----------------------------------------------------------------- plot


def waterfall(kind):
    """kind 'power' or 'snr': one column per quantity, one stacked slice per m."""
    nm = len(m_plot)
    fig, ax = plt.subplots(ncols=4, figsize=(18, 2.5 + 0.32 * nm), sharey=True)
    for i, qname in enumerate(QUANTITIES):
        a = ax[i]
        centres = band_centres[qname]
        in_band = np.abs(f_ax[:, None] - centres[None, :]) <= NORM_BAND_HW
        if kind == 'power':
            scale = np.nanmax(np.where(in_band, smooth[qname], np.nan), axis=0)
            y_raw, y_sm = raw[qname] / scale, smooth[qname] / scale
        else:
            y_raw = (raw[qname] / bg[qname] - 1) * SNR_GAIN
            y_sm = (smooth[qname] / bg[qname] - 1) * SNR_GAIN
        y_raw = np.clip(y_raw, None, CLIP_STEPS)
        y_sm = np.clip(y_sm, None, CLIP_STEPS)
        for j, m in enumerate(m_plot):
            a.plot(f_ax, j + y_raw[:, j], color='0.75', lw=0.4, zorder=1)
            a.plot(f_ax, j + y_sm[:, j], color='k', lw=0.9, zorder=3)
            if kind == 'snr':
                g = (noise_guide[qname][j] - 1) * SNR_GAIN
                a.axhline(j, color='0.6', lw=0.4, zorder=0)
                a.plot(FREQ_LIM, [j + g] * 2, color='tab:blue', ls=':', lw=0.7, zorder=2)
                a.fill_between(f_ax, j + g, j + y_sm[:, j], where=y_sm[:, j] > g,
                               color='tab:blue', alpha=0.35, lw=0, zorder=2)
        yc = np.arange(nm)
        a.plot(centres, yc, color='tab:red', lw=1.0, marker='o', ms=2.5, zorder=4)
        for edge in (centres - NORM_BAND_HW, centres + NORM_BAND_HW):
            a.plot(edge, yc, color='tab:red', ls='--', lw=0.7, zorder=4)
        par = MODE_PARITY[SYM][qname]
        a.set_title(f'${LABELS[qname]}' + ('' if par == 'none' else f'^{par}') + '$')
        a.set_xlim(*FREQ_LIM)
        a.set_xlabel('Frequency [nHz]')
        a.axvline(0, color='0.85', lw=0.6, zorder=0)
    step = max(1, nm // 12)
    ax[0].set_yticks(np.arange(0, nm, step))
    ax[0].set_yticklabels([f'${m}$' for m in m_plot[::step]])
    ax[0].set_ylabel('Azimuthal order $m$')
    ax[0].set_ylim(-0.5, nm - 1 + CLIP_STEPS + 0.2)

    sym_title = {'none': '', '+': r', $S=+$', '-': r', $S=-$'}[SYM]
    ref = 'each component' if NORM_BAND_REF is None else f'${LABELS[NORM_BAND_REF]}$'
    what = (f'grey: raw, black: running mean {BIN_F * dnu:.0f} nHz; each $m$ divided by the '
            f'smoothed maximum in the band' if kind == 'power' else
            f'S/N = power / running median of smoothed power over {BG_BINS * dnu:.0f} nHz '
            f'(baseline at $m$, {SNR_GAIN:g} step per unit); dotted: 1 + {NOISE_SIGMA:g}'
            f'$\\sigma_m$ (robust spread of smoothed S/N)')
    fig.suptitle(f'{DATASET}, $r/R_\\odot={r_sel:.5f}$, {t[0]:.2f}$-${t[-1]:.2f}, latitude '
                 f'${lat_in.min():.1f}\\degree$ to ${lat_in.max():.1f}\\degree${sym_title}\n'
                 f'{what}; red: band tracked on {ref} ($\\pm${NORM_BAND_HW:g} nHz)',
                 fontsize=12)
    fig.tight_layout()
    return fig


sym_tag = {'+': 'sympos', '-': 'symneg', 'none': 'nosym'}[SYM]
tag = (f'{DATASET}_r{r_sel:.5f}_lat{LAT_RANGE[0]:g}to{LAT_RANGE[1]:g}').replace('.', 'p')
stem = (f'{OUT_DIR}/powspec_slices_{tag}_{sym_tag}_run{BIN_F}_band{NORM_BAND_HW:g}'
        + ('_each' if NORM_BAND_REF is None else ''))
for kind in ('power', 'snr'):
    fig = waterfall(kind)
    if save_fig:
        fig.savefig(f'{stem}_{kind}.png', dpi=200, bbox_inches='tight')
        print(f'{stem}_{kind}.png')
        plt.close(fig)
