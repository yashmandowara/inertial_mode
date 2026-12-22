# %%
"""
Power spectra of the flow maps.

Collects the power-spectrum diagnostics that sit between the flow maps and
`modes_extraction.py`. That script collapses a spectrum to one
dimension (`pfit`, a latitude average over a band) before fitting a Lorentzian;
the plots here keep the full dependence, so you can see which latitudes and
frequencies a ridge actually occupies before choosing the latitude band and fit
range for the extraction.

Throughout, the four quantities are the ones the pipeline works with: prograde
velocity u_phi, southward velocity u_theta, radial vorticity zeta_r and
horizontal divergence delta_h.

Sections
--------
1. Latitude-frequency, at a selected m --- one 2x2 figure (one panel per
   quantity) per (m, symmetry). Shows which latitudes a ridge occupies.
2. Frequency-m, averaged over a latitude band (low |lat| < 30, mid 30-60,
   high 60-75) --- one 2x2 figure per (band, symmetry). Shows the dispersion
   of a mode family across m.

Both read the same transforms, computed once in the cell above section 1, so
further spectrum types belong in their own sections below rather than in a
separate script. With BIN_FREQ set, every section additionally emits a copy of
each figure averaged over BIN_F frequency bins (suffix _bin<N>).

Symmetry
--------
`calculate_fft_custom_window(u, s)` symmetrises ('+') or antisymmetrises ('-')
the field about the equator before transforming. The parity of a *field* and
the parity of the *mode* it belongs to are not the same thing, so SYM_CONVENTION
picks which one the figures are grouped by:

  'mode'  (default) --- one figure per mode symmetry, the grouping
          `modes_extraction.py` uses. An equatorially symmetric mode
          (S = '+') has u_theta even and u_phi odd about the equator; zeta_r is
          then even and delta_h odd (both follow from the curl and divergence of
          a field with that parity). So S = '+' takes u_phi '-', u_theta '+',
          zeta_r '+', delta_h '-', and S = '-' takes the opposite in each panel.
          All four panels of one figure then show the same family of modes.

  'field' --- one figure per field parity: every panel symmetrised the same way.
          Use this to check the symmetrisation itself, not to read off modes.

Set SYMS to include 'none' for the unsymmetrised spectra as well.

Scenarios
---------
`dataset` and `DEPTH_IDX` at the top select which map_ID and which radius of
that dataset to analyse; both, and the amplitude correction `ac_type`, are
stamped into every filename via RUN_TAG (dataset and radius also into the
titles), so successive runs accumulate in OUT_DIR instead of overwriting each
other. A latitude band that the chosen dataset does not reach is skipped with a
message rather than failing.

Saved spectra (SAVE_SPECTRA)
----------------------------
With SAVE_SPECTRA on, the run also saves the full power spectra, for EVERY depth
of the dataset (not only DEPTH_IDX), of u_phi ('up'), u_theta ('ut'), radial
vorticity ('vort') and horizontal divergence ('div'), for each field parity in
SAVE_PARITIES: 'plus' = the equator-symmetric part of the field, 'minus' = the
antisymmetric part, 'none' = no symmetrisation (field parity, as
SYM_CONVENTION = 'field'; a mode of symmetry S = '+' has up minus, ut plus,
vort plus, div minus, and S = '-' the opposite). Power only (|FFT|^2 x
u_factor, per nHz, one-sided), float32, over the whole time series, into

  SPECTRA_DIR/<dataset>_<ac_type>/r<r>/
    <q>_<parity>.npy       (nfreq, nlat, nm)       raw, frequency increasing
    <q>_<parity>_bin.npy   (nfreq_bin, nlat, nm)   averaged over binned_nbins
                                                   bins (about SAVE_BIN_NHZ), one
                                                   bin starting at 0 nHz
                                                   (binning.bin_spectrum, as the
                                                   binned spectra of
                                                   multi_mode_extraction.py)
    meta.npz               freq, freq_bin, binned_nbins, lat (pole to pole; rows
                           outside the data are NaN), m (0..nlon/2), coverage
                           (fraction of maps observed, per latitude), dataset,
                           r, depth_index, ac_type, lmmax (vort/div), t_range,
                           nt, dt, u_factor, units, git_commit

Frequencies are in nHz in the Carrington frame (retrograde < 0). The .npy files
can be read lazily with np.load(..., mmap_mode='r'). An existing folder of the
same dataset, ac_type and radius is overwritten.

Inputs : flow maps only (`read_flowmaps`), plus GLOBAL_HS_FITS for the optional
         differential-rotation overlay.
Outputs: SAVE_SPECTRA: SPECTRA_DIR (above).
         All figures go to OUT_DIR = FIG_DIR/power_spectra (created if
         missing), as .png:
           powspec_latfreq_<RUN_TAG>_m<m>_<sym>[_bin<N>]      (section 1)
           powspec_freqm_<RUN_TAG>_<band>_<sym>[_bin<N>]      (section 2)
"""
import subprocess
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from astropy.io import fits

from inertial_mode.config import ensure_dir, FIG_DIR, GLOBAL_HS_FITS, SPECTRA_DIR
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       expand_grid_all_lats, read_flowmaps)
from inertial_mode.binning import bin_1d_freq, bin_spectrum
from inertial_mode.plotting_helpers import (math_ticklabel0,
                                            mathdegree_ticklabel)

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
# The two scenario knobs. Both appear in every output filename, so runs over
# different depths or datasets sit side by side in OUT_DIR without overwriting.
dataset   = 'hmi_rda_05_new_300'   # any map_ID accepted by read_flowmaps
DEPTH_IDX = -1              # index into that dataset's radius grid; for the HMI
                            # 5 deg maps r = [0.99, 0.993, 0.995, 0.99725], so
                            # -1 (or 3) is the shallowest and 0 the deepest.

lmmax    = 30               # spherical-harmonic truncation for vorticity/divergence
ac_type  = 'old2'            # amplitude correction

M_LIST   = [1, 2, 3, 4, 5]     # azimuthal orders to plot; one figure per m per symmetry
SYMS     = ['+', '-']       # add 'none' for the unsymmetrised spectra
SYM_CONVENTION = 'mode'     # 'mode' (group by mode symmetry) or 'field' (by field parity)

# Latitude bands for the frequency-m spectra, as |lat| in degrees, half-open
# [lo, hi). Both hemispheres are averaged together.
LAT_BANDS = {'low':  (0., 30.),
             'mid':  (30., 60.),
             'high': (60., 76.)}
M_PLOT_LIM = (1, 20)        # azimuthal orders on the frequency-m figures. m=0 is
                            # excluded by default: the axisymmetric flow carries
                            # orders of magnitude more power than any mode.

FREQ_LIM = (-400, 100)      # nHz, x-axis
LAT_LIM  = (-90, 90)        # degrees, y-axis
MIN_COVERAGE = 0.15         # blank latitudes sampled less than this fraction of the time
                            # (0.15 -> |lat| <= 75 deg, the band the extraction uses)
CLIP_PCT = 99.0             # colour scale saturates at this percentile of the plotted window
NORMALIZE = False           # divide each latitude row by its median over FREQ_LIM
CMAP     = 'Greys'
SHOW_DIFFROT = True         # overlay nu = m (Omega(lat) - Omega_carr)
save_fig = True

# Frequency binning. With BIN_FREQ on, every figure is produced twice: once
# unbinned and once averaged over BIN_F frequency bins, saved alongside it with
# a _bin<N> suffix. Binning trades resolution for contrast --- a mode wider than
# BIN_F * dnu survives while the noise between bins averages down, so a ridge
# that is only suggested in the unbinned figure firms up. Keep both: a feature
# that appears only after binning is not evidence on its own.
BIN_FREQ = True             # master switch for the extra binned figures
BIN_F    = 4                # bins averaged together (4 * 2.08 nHz = 8.3 nHz)

# Save the full spectra of every depth (see "Saved spectra" in the docstring).
SAVE_SPECTRA = False        # also save the full power spectra of all depths as .npy
SAVE_PARITIES = ['+', '-', 'none']   # field parities saved: plus, minus, none
SAVE_BIN_NHZ = 8.           # nHz, width of the saved binned spectra

# Every figure from this script goes here rather than into FIG_DIR itself,
# which the paper-figure scripts write to. Created if missing.
OUT_DIR = ensure_dir(f'{FIG_DIR}/power_spectra')

# %%
# ----------------------------------------------------------------- load data
up_all, ut_all, lat_raw, lon, r_grid, t, dtt = read_flowmaps(dataset)
r_sel = float(r_grid[DEPTH_IDX])            # the radius actually analysed
# Collapse to that one depth. Everything downstream indexes the depth axis with
# 0, never DEPTH_IDX: after this slice the axis has length 1, so reusing
# DEPTH_IDX there would break for any depth other than the first or last.
# up_all, ut_all keep every depth for SAVE_SPECTRA and are dropped after it.
up, ut = up_all[:, DEPTH_IDX][:, None], ut_all[:, DEPTH_IDX][:, None]
up = expand_grid_all_lats(up, lat_raw)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat_raw)

nt, nr, nlat, nlon = up.shape
# shtns needs nlat > 2*lmax for an accurate analysis (nlat > lmax just to run)
# and nphi > 2*mmax, so the coarser grids (the 15 deg maps have only 25 latitudes
# and 48 longitudes once padded to the poles) cannot take the 5 deg truncation.
# Cap it rather than let shtns raise or lose accuracy.
lmmax_eff = min(lmmax, (nlat - 1) // 2, (nlon - 1) // 2)
if lmmax_eff != lmmax:
    print(f'lmmax {lmmax} -> {lmmax_eff} (limited by the {nlat}x{nlon} grid)')
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax_eff, lmmax_eff)

freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)
u_factor = 2e-9 * dtt / (nt * nlon * nlon)   # -> power per nHz, one-sided

# Scenario tag: dataset and depth, carried into every filename and title.
RUN_TAG = f"{dataset}_r{r_sel:.5f}_{ac_type}".replace('.', 'p')
RUN_TITLE = f'{dataset}, $r/R_\\odot={r_sel:.5f}$'
print(f'{dataset}: nt={nt} nlat={nlat} nlon={nlon} '
      f'r={r_sel:.5f} (index {DEPTH_IDX} of {len(r_grid)}) '
      f'dnu={abs(freq_sh[1] - freq_sh[0]):.2f} nHz  ac={ac_type}')

# Ring-diagram coverage falls off steeply towards the poles (2.6% of samples at
# 85 deg against 24% at 70 deg). The amplitude correction in
# `calculate_fft_custom_window` divides by that coverage, so the sparsest rows
# come back as a band of amplified noise that dominates any percentile-based
# colour scale. Blank them rather than let them set the scale.
coverage = np.isfinite(up).sum(axis=(0, 1, 3)) / (nt * nr * nlon)
lat_ok = coverage >= MIN_COVERAGE
print(f'latitudes kept: |lat| <= {np.max(np.abs(lat[lat_ok])):.1f} deg '
      f'({lat_ok.sum()}/{nlat} rows, coverage >= {MIN_COVERAGE:.0%})')

# A band can come out empty on a dataset that does not reach those latitudes
# (or once MIN_COVERAGE has trimmed them); drop it rather than fail later.
band_masks = {}
for bname, (lo, hi) in LAT_BANDS.items():
    mask = (np.abs(lat) >= lo) & (np.abs(lat) < hi) & lat_ok
    if not mask.any():
        print(f'  band {bname:>4s}: no latitudes in {lo:.0f}-{hi:.0f} deg '
              f'for this dataset -- skipped')
        continue
    band_masks[bname] = mask
    inband = np.abs(lat[mask])
    print(f'  band {bname:>4s}: |lat| = {inband.min():.1f}-{inband.max():.1f} deg, '
          f'{mask.sum()} rows (both hemispheres)')

QUANTITIES = {'up': up, 'ut': ut, 'vort': vort, 'div': div}
LABELS = {'up':   r'$u_\phi$',
          'ut':   r'$u_\theta$',
          'vort': r'$\zeta_r$',
          'div':  r'$\delta_h$'}
UNITS = {'up':   r'm$^2$ s$^{-2}$ nHz$^{-1}$',
         'ut':   r'm$^2$ s$^{-2}$ nHz$^{-1}$',
         'vort': r's$^{-2}$ nHz$^{-1}$',
         'div':  r's$^{-2}$ nHz$^{-1}$'}

# %%
# ------------------------------------------- saved spectra, every depth
PARITY_NAME = {'+': 'plus', '-': 'minus', 'none': 'none'}
SAVE_UNITS = {'up': 'm^2 s^-2 nHz^-1', 'ut': 'm^2 s^-2 nHz^-1',
              'vort': 's^-2 nHz^-1', 'div': 's^-2 nHz^-1'}


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:
        return 'unknown'


if SAVE_SPECTRA:
    nm_save = nlon // 2 + 1                       # m = 0 .. nlon/2
    order = np.argsort(freq)                      # frequency increasing
    nb_save = max(1, int(round(SAVE_BIN_NHZ / abs(freq_sh[1] - freq_sh[0]))))
    freq_bin = bin_spectrum(freq, np.zeros(len(freq)), nb_save)[0]
    commit = git_commit()
    for k, r_k in enumerate(r_grid):
        u_k = expand_grid_all_lats(up_all[:, k][:, None], lat_raw)[0]
        t_k = expand_grid_all_lats(ut_all[:, k][:, None], lat_raw)[0]
        v_k, d_k = calculate_vort_and_div_shtns(u_k, t_k, colat, lon, lmmax_eff, lmmax_eff)
        cov_k = np.isfinite(u_k).sum(axis=(0, 1, 3)) / (nt * nlon)
        out = ensure_dir(f'{SPECTRA_DIR}/{dataset}_{ac_type}/r{float(r_k):.5f}')
        for qname, q in {'up': u_k, 'ut': t_k, 'vort': v_k, 'div': d_k}.items():
            for par in SAVE_PARITIES:
                f = calculate_fft_custom_window(q, par, ac_type)
                p = (np.abs(f[:, 0, :, :nm_save])**2 * u_factor).astype(np.float32)
                del f
                np.save(f'{out}/{qname}_{PARITY_NAME[par]}.npy', p[order])
                np.save(f'{out}/{qname}_{PARITY_NAME[par]}_bin.npy',
                        bin_spectrum(freq, p, nb_save)[1].astype(np.float32))
                del p
        np.savez(f'{out}/meta.npz', freq=freq[order], freq_bin=freq_bin,
                 binned_nbins=nb_save, lat=lat, m=np.arange(nm_save), coverage=cov_k,
                 dataset=dataset, r=float(r_k), depth_index=k, ac_type=ac_type,
                 lmmax=lmmax_eff, t_range=(t[0], t[-1]), nt=nt, dt=dtt, u_factor=u_factor,
                 units=str(SAVE_UNITS), git_commit=commit)
        del u_k, t_k, v_k, d_k
        print(f'  saved spectra: r={float(r_k):.5f} ({k + 1}/{len(r_grid)}) -> {out}')
del up_all, ut_all

# %%
# ------------------------------------------- differential rotation (overlay)
hdus = fits.open(f'{GLOBAL_HS_FITS}')
om = np.nanmean(hdus['rot_nHz'].data, axis=0)     # [r, lat], one hemisphere, nHz
latMesh = hdus['latitude'].data['lat']            # one hemisphere, degrees
r_dr = hdus['rmesh'].data['r']                    # Rsun
r_index = np.argmin(np.abs(r_dr - r_sel))
om_surf = om[r_index]
OM_CARR = 456                                   # Carrington rate, nHz

# latMesh is stored pole-to-equator (90 -> 0). np.interp needs an increasing
# abscissa, so keep a sorted copy for looking up Omega at a given latitude.
_srt = np.argsort(latMesh)
latMesh_srt, om_surf_srt = latMesh[_srt], om_surf[_srt]

# %%
# =========================================================================
# The transforms --- one FFT per (quantity, parity), reduced two ways
# =========================================================================
# The full transform is ~2.5 GB, so it is reduced and dropped immediately:
#   spectra[...]      keeps every latitude at the selected m   (section 1)
#   band_spectra[...] keeps every m, averaged over a latitude band (section 2)
parities = sorted({p for p in SYMS} |
                  ({'+', '-'} if SYM_CONVENTION == 'mode' and
                   set(SYMS) & {'+', '-'} else set()))

spectra = {}        # (quantity, parity, m)    -> power, (nfreq, nlat), fftshifted
band_spectra = {}   # (quantity, parity, band) -> power, (nfreq, nm),   fftshifted
for qname, q in QUANTITIES.items():
    for parity in parities:
        f = calculate_fft_custom_window(q, parity, ac_type)
        p_full = np.abs(f[:, 0])**2 * u_factor          # (nfreq, nlat, nlon)
        del f
        for m in M_LIST:
            spectra[(qname, parity, m)] = np.fft.fftshift(p_full[:, :, m], axes=0)
        for bname, bmask in band_masks.items():
            band_spectra[(qname, parity, bname)] = np.fft.fftshift(
                np.nanmean(p_full[:, bmask, :], axis=1), axes=0)
        del p_full
        print(f'  spectra done: {qname:>4s}  parity {parity}')

# %%
# --------------------------------------------- shared by every plot section
# Which window parity each panel uses, for each figure grouping.
MODE_PARITY = {'+':    {'up': '-', 'ut': '+', 'vort': '+', 'div': '-'},
               '-':    {'up': '+', 'ut': '-', 'vort': '-', 'div': '+'},
               'none': {q: 'none' for q in QUANTITIES}}
FIELD_PARITY = {s: {q: s for q in QUANTITIES} for s in ('+', '-', 'none')}
PARITY_MAP = MODE_PARITY if SYM_CONVENTION == 'mode' else FIELD_PARITY

SYM_TITLE = {'mode':  {'+': 'equatorially symmetric modes ($S=+$)',
                       '-': 'equatorially antisymmetric modes ($S=-$)',
                       'none': 'no symmetry decomposition'},
             'field': {'+': 'equator-symmetric part of each field',
                       '-': 'equator-antisymmetric part of each field',
                       'none': 'no symmetry decomposition'}}[SYM_CONVENTION]
SYM_TAG = {'+': 'sympos', '-': 'symneg', 'none': 'nosym'}

# Every plot section loops over this: 1 is the unbinned figure, anything else
# is an extra figure averaged over that many frequency bins.
BIN_LIST = [1, BIN_F] if BIN_FREQ else [1]


def binned_in_freq(p, bin_f):
    """Average a (nfreq, X) power array over ``bin_f`` frequency bins.

    Returns the binned array, its frequency grid, and the mask selecting
    FREQ_LIM on that grid. ``bin_f == 1`` is a no-op.
    """
    if bin_f == 1:
        p_b, f_b = p, freq_sh
    else:
        p_b, f_b = bin_1d_freq(p, freq_sh, bin_f)
    return p_b, f_b, (f_b >= FREQ_LIM[0]) & (f_b <= FREQ_LIM[1])


def bin_suffix(bin_f):
    """Filename suffix and title fragment for a binning factor."""
    if bin_f == 1:
        return '', ''
    return f'_bin{bin_f}', f', binned $\\times{bin_f}$ in frequency'

# %%
# =========================================================================
# 1. Latitude-frequency spectra at selected m
# =========================================================================
for m in M_LIST:
  for sym in SYMS:
    for bin_f in BIN_LIST:
        fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(11.5, 7.0),
                               sharex=True, sharey=True)
        plt.subplots_adjust(hspace=0.10, wspace=0.22,
                            top=0.90, bottom=0.09, left=0.07, right=0.94)
        ax = ax.ravel()

        for i, qname in enumerate(QUANTITIES):
            parity = PARITY_MAP[sym][qname]
            p = spectra[(qname, parity, m)].copy()
            p[:, ~lat_ok] = np.nan
            p, f_ax, fw = binned_in_freq(p, bin_f)

            if NORMALIZE:
                ref = np.nanmedian(p[fw], axis=0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    p = p / ref[None, :]
                p[:, ~np.isfinite(ref)] = np.nan

            vmax = np.nanpercentile(p[fw], CLIP_PCT)
            mesh = ax[i].pcolormesh(f_ax, lat, p.T, shading='auto', cmap=CMAP,
                                    vmin=0, vmax=vmax, rasterized=True)

            if SHOW_DIFFROT:
                nu_adv = m * (om_surf - OM_CARR)
                for sgn in (+1, -1):
                    ax[i].plot(nu_adv, sgn * latMesh, color='tab:red', lw=1.0,
                               ls='--', alpha=0.8,
                               label=r'$m\,(\Omega-\Omega_{\rm carr})$'
                                     if (i == 0 and sgn == +1) else None)

            cb = fig.colorbar(mesh, ax=ax[i], pad=0.02, fraction=0.046)
            cb.formatter.set_powerlimits((0, 0))
            cb.set_label('normalised power' if NORMALIZE else UNITS[qname],
                         fontsize=10)
            cb.ax.tick_params(labelsize=9)

            sup = {'+': '^+', '-': '^-', 'none': ''}[parity]
            ax[i].text(0.025, 0.95, f'({"abcd"[i]}) $P[${LABELS[qname]}$]{sup}$',
                       transform=ax[i].transAxes, va='top', ha='left',
                       bbox=dict(facecolor='white', alpha=0.75,
                                 edgecolor='none', pad=2))

        ax[0].set_xlim(*FREQ_LIM)
        ax[0].set_ylim(*LAT_LIM)
        ax[0].set_yticks(np.arange(-90, 91, 30))
        ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(mathdegree_ticklabel))
        ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
        for i in (0, 2):
            ax[i].set_ylabel('Latitude')
        for i in (2, 3):
            ax[i].set_xlabel('Frequency [nHz]')
        if SHOW_DIFFROT:
            ax[0].legend(loc='lower left', fontsize=9, framealpha=0.75)

        btag, btitle = bin_suffix(bin_f)
        fig.suptitle(f'$m={m}$ --- {SYM_TITLE[sym]}{btitle}\n{RUN_TITLE}',
                     y=0.985, fontsize=12)

        if save_fig:
            stem = f'{OUT_DIR}/powspec_latfreq_{RUN_TAG}_m{m}_{SYM_TAG[sym]}{btag}'
            if NORMALIZE:
                stem += '_norm'
            plt.savefig(f'{stem}.png', dpi=300, bbox_inches='tight')
            print(stem)
            plt.close(fig)

# %%
# =========================================================================
# 2. Frequency-m spectra, averaged over a latitude band
# =========================================================================
# Same four quantities and the same symmetry grouping as section 1, but now
# power is averaged over |lat| within a band and plotted against m. This is the
# view in which a mode ridge is a sequence of blobs, one per m, and in which
# advected (non-wave) power falls on the wedge drawn by the overlay.
m_arr = np.arange(nlon // 2)
m_sel = (m_arr >= M_PLOT_LIM[0]) & (m_arr <= M_PLOT_LIM[1])

for bname in band_masks:            # skips any band empty for this dataset
  lo, hi = LAT_BANDS[bname]
  for sym in SYMS:
    for bin_f in BIN_LIST:
        fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(7.0, 11.5),
                               sharex=True, sharey=True)
        plt.subplots_adjust(hspace=0.10, wspace=0.22,
                            top=0.90, bottom=0.09, left=0.07, right=0.94)
        ax = ax.ravel()

        for i, qname in enumerate(QUANTITIES):
            parity = PARITY_MAP[sym][qname]
            p = band_spectra[(qname, parity, bname)][:, :nlon // 2].copy()
            p, f_ax, fw = binned_in_freq(p, bin_f)

            if NORMALIZE:
                ref = np.nanmedian(p[fw], axis=0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    p = p / ref[None, :]
                p[:, ~np.isfinite(ref)] = np.nan

            vmax = np.nanpercentile(p[np.ix_(fw, m_sel)], CLIP_PCT)
            mesh = ax[i].pcolormesh(m_arr[m_sel], f_ax, p[:, m_sel],
                                    shading='auto', cmap=CMAP,
                                    vmin=0, vmax=vmax, rasterized=True)

            if SHOW_DIFFROT:
                # Power advected by the mean flow at the band edges lies on
                # nu = m (Omega(lat) - Omega_carr); the two lines bracket where
                # everything merely carried around by rotation falls.
                edges = np.interp([lo, min(hi, latMesh.max())],
                                  latMesh_srt, om_surf_srt)
                for k, om_edge in enumerate(edges):
                    ax[i].plot(m_arr[m_sel], m_arr[m_sel] * (om_edge - OM_CARR),
                               color='tab:red', lw=1.0, ls='--', alpha=0.8,
                               label=r'$m\,(\Omega-\Omega_{\rm carr})$'
                                     if (i == 0 and k == 0) else None)

            cb = fig.colorbar(mesh, ax=ax[i], pad=0.02, fraction=0.046)
            cb.formatter.set_powerlimits((0, 0))
            cb.set_label('normalised power' if NORMALIZE else UNITS[qname],
                         fontsize=10)
            cb.ax.tick_params(labelsize=9)

            sup = {'+': '^+', '-': '^-', 'none': ''}[parity]
            ax[i].text(0.025, 0.95, f'({"abcd"[i]}) $P[${LABELS[qname]}$]{sup}$',
                       transform=ax[i].transAxes, va='top', ha='left',
                       bbox=dict(facecolor='white', alpha=0.75,
                                 edgecolor='none', pad=2))

        ax[0].set_xlim(M_PLOT_LIM[0] - 0.5, M_PLOT_LIM[1] + 0.5)
        ax[0].set_ylim(*FREQ_LIM)
        ax[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax[0].xaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
        ax[0].yaxis.set_major_formatter(mticker.FuncFormatter(math_ticklabel0))
        for i in (0, 2):
            ax[i].set_ylabel('Frequency [nHz]')
        for i in (2, 3):
            ax[i].set_xlabel('Azimuthal order $m$')
        if SHOW_DIFFROT:
            ax[0].legend(loc='lower left', fontsize=9, framealpha=0.75)

        inband = np.abs(lat[band_masks[bname]])
        btag, btitle = bin_suffix(bin_f)
        fig.suptitle(f'${inband.min():.0f}\\degree\\leq|\\mathrm{{lat}}|'
                     f'\\leq{inband.max():.0f}\\degree$ ({bname})'
                     f' --- {SYM_TITLE[sym]}{btitle}\n{RUN_TITLE}',
                     y=0.985, fontsize=12)

        if save_fig:
            stem = f'{OUT_DIR}/powspec_freqm_{RUN_TAG}_{bname}_{SYM_TAG[sym]}{btag}'
            if NORMALIZE:
                stem += '_norm'
            plt.savefig(f'{stem}.png', dpi=300, bbox_inches='tight')
            print(stem)
            plt.close(fig)
