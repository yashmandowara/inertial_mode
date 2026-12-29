# %%
"""
Extract and smooth the eigenfunction of ONE mode, chosen by (m, comp, frequency).

Combines `modes_extraction.py` (SVD extraction) and
`modes_smoothing_and_errors.py` (Legendre smoothing) for a single mode
and writes the raw and the smoothed eigenfunctions of u_phi, u_theta, the
horizontal divergence and the radial vorticity to one .npz file:

    OUT_DIR/<dataset>_<m>_<comp>_<nu0>_t<t0>-<t1>.npz
    OUT_DIR = OUTPUT_ROOT/eigenfunctions_general/<dataset>_r<radius>_<SVD_FIELDS>[_unsym]

<t0>-<t1> is the time span actually used, in decimal years (2 decimals): the
whole series by default, or the part of it inside TIME_RANGE.

Workflow
--------
1. Pick m, comp and FREQ_FIT_RANGE in the settings cell, the time span
   (TIME_RANGE; None = full series), which pair of fields the SVD is done on
   (SVD_FIELDS) and whether to symmetrise (SYMMETRIZE). VORTDIV chooses
   computed or stored (LCT maps only) vorticity and divergence.
2. Either fit a Lorentzian to the 1D target spectrum (DO_FIT = True), or give
   the peak frequency NU0 and linewidth GAMMA by hand (DO_FIT = False).
   With FIT_SMOOTH_NBINS = N > 1 (odd) the spectrum is smoothed by a running
   mean over N bins before the fit, and the model is the Lorentzian smoothed
   the same way, so gamma is not broadened. The Hessian errors (sigma_*) are
   then NaN and the errors come from the MC (N_MC_FIT), in which each
   realisation is smoothed and refitted. The filter and the extraction use
   the raw spectrum. FIT_INIT ([nu0, gamma, A, B], linear, nan = automatic)
   sets the starting point of the fit, FIT_TOL the ftol of L-BFGS-B (N > 1
   fit and all MC refits; the N = 1 fit uses BFGS as before).
3. With SHOW_SPECTRUM = True the spectra are plotted before the (slow)
   extraction starts. Top panel: the 1D target spectrum, with the Lorentzian
   fit if DO_FIT, otherwise with the input NU0 marked. Bottom panel: the
   spectra of the SVD pair, in the same latitude band. Check them, then run the rest.

comp keyword
------------
Three characters, e.g. 'hp-', 'lt+':
  [0] latitude band of the 1D target spectrum: 'h' 60-75, 'm' 30-60, 'l' 0-15 deg
  [1] quantity: 'p' u_phi, 't' u_theta, 'v' radial vorticity, 'd' divergence
  [2] parity of that quantity's field symmetrisation: '+' or '-'
comp sets the target spectrum, the latitude range used in the SVD, and the
mode symmetry; it does not choose the fields the SVD is done on (SVD_FIELDS does).

Mode symmetry
-------------
"Symmetric" and "antisymmetric" refer to the radial vorticity of the mode
about the equator. A symmetric mode has u_theta and vorticity symmetric (+),
u_phi and divergence antisymmetric (-); an antisymmetric mode the opposite.
In comp, 't+', 'v+', 'p-' and 'd-' therefore mean a symmetric mode.

SVD_FIELDS
----------
The mode's time dependence comes from an SVD of one pair of fields:
'vel'     (default) u_phi and u_theta,
'vortdiv' horizontal divergence and radial vorticity.
All four fields are then projected onto that same time dependence, so the
velocity and the vorticity/divergence eigenfunctions share one phase. In each
pair the first field has u_phi's parity and the second u_theta's: (up, ut)
and (ud, uv) (divergence has u_phi's parity, vorticity has u_theta's).

SYMMETRIZE
----------
True  (default) fields are (anti)symmetrised about the equator before the
      Fourier transform, and the Legendre smoothing keeps only the l of the
      matching parity.
False unsymmetrised data throughout (FFTs with sym 'none', smoothing with
      symmetryuphi='none'). comp[2] then only sets the nominal
      mode_symmetry.

Output keys (X = up, ut, ud, uv)
--------------------------------
Products: rs = <u_phi u_theta> (Reynolds stress), dz = <delta zeta>, each
averaged over longitude.
Raw (velocity names as in modes_extraction / SFF_DIR files):
  X_ef, efp_arr, eft_arr, efd_arr, efv_arr, rs, dz, time_dep, s,
  freq, pfit, freq_fit, fit_range, freq_filt, freq_bins, nu0, gamma, A, B, ...
  Defined on the full grid lat; NaN at latitudes without data.
Latitudes (boolean masks over lat): lat_data (latitudes with data in the time
  span), lat_band (averaged into pfit), lat_svd (used in the SVD). Both bands are
  the requested range (lat_band_range, |lat| in deg; lat_svd_range) restricted to lat_data.
Smoothed (velocity names as in modes_smoothing_and_errors):
  X_sm, X_sm2d, X_err_r, X_err_i, fl_X,
  rs_sm, rs_sm2d, rs_err, fl_rs, dz_sm, dz_sm2d, dz_err, fl_dz, l_arr, mask
Mode: m, comp, mode_name (= comp), component (phi | theta | vorticity | divergence),
  mode_symmetry (symmetric | antisymmetric; the parities follow from it, see
  above, and are applied only if symmetrize), y_1d, svd_fields, symmetrize,
  crit_lat, crit_lat_surf, nu_err, gamma_err, fit_smooth_nbins, fit_init, fit_tol
Settings: ..., lmmax, vortdiv_source (computed | stored; VORTDIV)
"""
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

from inertial_mode.config import (ensure_dir, FIG_DIR, GLOBAL_HS_FITS,
                                  OUTPUT_ROOT)
from inertial_mode.pipeline_v2 import (boxcar_fit_grid, boxcar_mean,
                                       calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       compute_lorentz_boxcar_ln,
                                       compute_lorentz_ln,
                                       concatenate_fourier_transforms,
                                       estimate_errors_mc_boxcar,
                                       expand_grid_all_lats,
                                       find_time_dependence, fit_MLE_boxcar,
                                       fit_MLE_params,
                                       freq_filter, gen_lat_mask,
                                       get_eigenfunction_2d,
                                       LCT_TAGS, project_time_dependence,
                                       read_flowmaps, read_stored_vortdiv,
                                       trim_empty_lats)
from inertial_mode.legendre_projection import project_onto_legendre_rs

# %%
#   settings
dataset   = 'hmi_rda_05_new_300'
DEPTH_IDX = -1                 # index into the dataset's radius grid
lmmax     = 35                 # SH truncation for vorticity / divergence (computed only)
VORTDIV   = 'auto'             # vorticity, divergence: 'computed' from the flow maps (lmmax) or 'stored'
                               #   (LCT maps only, lmmax 35); 'auto' = stored for hmi_lct_*, computed otherwise
ac_type   = 'old2'             # amplitude correction

m              = 1
comp           = 'hp-'
FREQ_FIT_RANGE = [-250, 50]    # nHz, range of the 1D spectrum used for the fit / peak search

SVD_FIELDS = 'vel'             # pair the SVD is done on: 'vel' (u_phi, u_theta) or 'vortdiv' (divergence, vorticity)
SYMMETRIZE = True              # False -> use the unsymmetrised data throughout

DO_FIT = True
FIT_SMOOTH_NBINS = 1           # odd; running mean over this many frequency bins before the fit (1 = off)
FIT_INIT = [np.nan] * 4        # starting [nu0 nHz, gamma nHz, A, B]; nan = automatic (as before: maximum, 20 nHz, max - median, median)
FIT_TOL  = 1e-14               # ftol of L-BFGS-B, N > 1 fit and MC refits (1e-14 = the value used before)
# Only used if DO_FIT = False:
NU0   = -100.                  # nHz, input peak frequency
GAMMA = 7.5                    # nHz, input linewidth (filter half-width = GAMMA)
# Optional explicit frequency filter [lo, hi] in nHz; None -> [nu0-gamma, nu0+gamma]
FREQ_FILT = None

TIME_RANGE = (2018, 2021)              # (start, end) in decimal years, e.g. (2012, 2015); None -> full time series


# smoothing
L_CUTOFF   = 25
N_SAMPLES  = 1000              # MC samples for the smoothing error bars
LAT_VALID  = 85.               # |lat| beyond which the smoothed eigenfunction is set to NaN
N_MC_FIT   = 1000              # MC realisations for the Lorentzian parameter errors (DO_FIT only)

SHOW_SPECTRUM = True           # plot the target spectrum (with fit / input nu0) and the extraction fields' spectra
SAVE_SPECTRUM = False          # also save that figure to FIG_DIR/eigenfunction_extraction

# %%
#   comp keyword, fields, symmetry
assert len(comp) == 3 and comp[0] in 'hml' and comp[1] in 'ptvd' and comp[2] in '+-', \
    f"comp must look like 'hp-' / 'lt+', got {comp!r}"
assert SVD_FIELDS in ('vel', 'vortdiv'), f"SVD_FIELDS must be 'vel' or 'vortdiv', got {SVD_FIELDS!r}"
band, qty, fsym = comp[0], comp[1], comp[2]

# latitude band of the target spectrum, latitude range used in the SVD
BANDS = {'h': ((60, 75), [-80, 80],     r'$60\degree\leq|90\degree-\theta|\leq 75\degree$', 'HL'),
         'm': ((30, 60), [-72.5, 72.5], r'$30\degree\leq|90\degree-\theta|\leq 60\degree$', 'ML'),
         'l': ((0, 15),  [-60, 60],     r'$|90\degree-\theta|\leq 15\degree$',               'ER')}
(band_lo, band_hi), lat_lims, band_label, band_name = BANDS[band]

# mode symmetry (of the radial vorticity): u_theta, vorticity even / u_phi, divergence odd  <=>  sym = '+'
even_for_sym_plus = {'t': '+', 'v': '+', 'p': '-', 'd': '-'}[qty]
sym = '+' if fsym == even_for_sym_plus else '-'
flip = {'+': '-', '-': '+'}
modetype = f'{band_name}${sym}$'
if SYMMETRIZE:
    sym_p, sym_t = flip[sym], sym      # parities of the A (u_phi-like) and B (u_theta-like) fields
    fsym_used = fsym
else:
    sym_p = sym_t = fsym_used = 'none'

# field pairs: the first has u_phi's parity, the second u_theta's
PAIRS = {'vel': ('up', 'ut'), 'vortdiv': ('ud', 'uv')}
PARITY = {'up': sym_p, 'ud': sym_p, 'ut': sym_t, 'uv': sym_t}
A_KEY, B_KEY = PAIRS[SVD_FIELDS]                                         # SVD pair
OTHER_KEYS = PAIRS['vortdiv' if SVD_FIELDS == 'vel' else 'vel']          # projected onto its time dependence
TEX = {'p': r'\phi', 't': r'\theta', 'v': r'\zeta', 'd': r'\delta'}
FIELD_TEX = {'up': TEX['p'], 'ut': TEX['t'], 'uv': TEX['v'], 'ud': TEX['d']}

def p_label(tex, s):
    return f'$P_{{{tex}}}^{s}$' if s != 'none' else f'$P_{{{tex}}}$'

y_1d = f'{p_label(TEX[qty], fsym_used)} {band_label}'
sym_tag = '' if SYMMETRIZE else '_unsym'
print(f'm={m}  comp={comp}  ->  mode symmetry {sym} ({modetype}); SVD on {A_KEY} [{sym_p}], '
      f'{B_KEY} [{sym_t}]' + ('' if SYMMETRIZE else '  (unsymmetrised)'))

# %%
#   load data
assert VORTDIV in ('auto', 'computed', 'stored'), f"VORTDIV must be 'auto', 'computed' or 'stored', got {VORTDIV!r}"
vortdiv_source = ('stored' if dataset in LCT_TAGS else 'computed') if VORTDIV == 'auto' else VORTDIV
if vortdiv_source == 'stored' and dataset not in LCT_TAGS:
    raise ValueError(f"VORTDIV = 'stored' exists only for {sorted(LCT_TAGS)}")
up, ut, lat, lon, r_grid, t, dtt = read_flowmaps(dataset)
t_sel = np.ones(len(t), bool)
if TIME_RANGE is not None:
    t_sel = (t >= TIME_RANGE[0]) & (t <= TIME_RANGE[1])
    if not t_sel.any():
        raise ValueError(f'TIME_RANGE {TIME_RANGE} lies outside the data, {t[0]:.2f}-{t[-1]:.2f}')
    up, ut, t = up[t_sel], ut[t_sel], t[t_sel]
t_tag = f't{t[0]:.2f}-{t[-1]:.2f}'
print(f'time span {t[0]:.2f}-{t[-1]:.2f} ({len(t)} maps)')
r_sel = float(r_grid[DEPTH_IDX])
# Collapse to the chosen depth; from here on the depth axis has length 1, index it with R_IDX.
up, ut = up[:, DEPTH_IDX][:, None], ut[:, DEPTH_IDX][:, None]
R_IDX = 0
lat_in = lat
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)
freq = calculate_frequency(nt, dtt)
# latitudes with data in the time span; rows without data are left out of every average and of the SVD
lat_data = np.zeros(nlat, bool)
lat_data[trim_empty_lats(up, R_IDX)] = True

fields = {'up': up, 'ut': ut}
# shtns: nlat > 2*lmax for an accurate analysis (nlat > lmax just to run), nlon > 2*mmax
if vortdiv_source == 'stored':
    uv, ud, lmmax_eff = read_stored_vortdiv(dataset, t_sel)
    fields['uv'] = expand_grid_all_lats(uv, lat_in)[0]
    fields['ud'] = expand_grid_all_lats(ud, lat_in)[0]
    del uv, ud
    print(f'stored vorticity and divergence (lmmax = {lmmax_eff}; the lmmax setting is not used)')
else:
    lmmax_eff = min(lmmax, (nlat - 1) // 2, (nlon - 1) // 2)
    if lmmax_eff < lmmax:
        print(f'lmmax {lmmax} -> {lmmax_eff} (limited by the {nlat}x{nlon} grid)')
if m > lmmax_eff:
    raise ValueError(f'm = {m} > lmmax = {lmmax_eff}: vorticity and divergence would have no signal at this m')
if vortdiv_source == 'computed':
    fields['uv'], fields['ud'] = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax_eff, lmmax_eff)
QTY_KEY = {'p': 'up', 't': 'ut', 'v': 'uv', 'd': 'ud'}[qty]
uA, uB = fields[A_KEY], fields[B_KEY]

OUT_DIR = ensure_dir(f'{OUTPUT_ROOT}/eigenfunctions_general/{dataset}_r{r_sel:.5f}_{SVD_FIELDS}{sym_tag}')

# high-res differential rotation for the critical latitude
hdus = fits.open(GLOBAL_HS_FITS)
om = np.nanmean(hdus['rot_nHz'].data, axis=0)   # [r, lat], one hemisphere, nHz
latMesh = hdus['latitude'].data['lat']
r_dr = hdus['rmesh'].data['r']
r_index = np.argmin(np.abs(r_dr - r_sel))
r_index_surf = np.argmin(np.abs(r_dr - 1))

# %%
#   target 1D spectrum
def data_mask(requested, what):
    """requested & lat_data; report the requested latitudes without data, fail if none is left."""
    dropped = lat[requested & ~lat_data]
    if dropped.size:
        print(f'{what}: latitudes without data left out: {dropped.tolist()}')
    if not (requested & lat_data).any():
        raise ValueError(f'{what}: no latitude with data; data cover {lat[lat_data].min():g} to {lat[lat_data].max():g} deg')
    return requested & lat_data

lat_filt = data_mask((abs(lat) >= band_lo) & (abs(lat) <= band_hi), 'target band')
freq_fit = freq_filter(freq, FREQ_FIT_RANGE)

def band_power(f):
    """Power at this m, averaged over the latitude band of comp."""
    return np.mean(abs(f[:, R_IDX, lat_filt, m])**2 * u_factor, axis=-1)

def fts(uA_s, uB_s):
    """Fourier transforms of the extraction pair with the parities of this mode."""
    return (calculate_fft_custom_window(uA_s, sym_p, ac_type),
            calculate_fft_custom_window(uB_s, sym_t, ac_type))

fA, fB = fts(uA, uB)
pA, pB = band_power(fA), band_power(fB)
if (QTY_KEY, fsym_used) == (A_KEY, sym_p):
    pfit = pA
elif (QTY_KEY, fsym_used) == (B_KEY, sym_t):
    pfit = pB
else:
    pfit = band_power(calculate_fft_custom_window(fields[QTY_KEY], fsym_used, ac_type))

nan2 = (np.nan, np.nan)

def fit_start(nu, p):
    """Starting [nu0, log gamma, log A, log B]: the automatic guess, replaced by FIT_INIT where finite."""
    B0 = np.median(p)
    start = [nu[np.argmax(p)], np.log(20), np.log(max(p.max() - B0, 1e-3 * B0)), np.log(B0)]
    for k, v in enumerate(FIT_INIT):
        if np.isfinite(v):
            start[k] = v if k == 0 else np.log(v)
    return start

assert len(FIT_INIT) == 4 and all(not np.isfinite(v) or v > 0 for v in FIT_INIT[1:]), \
    'FIT_INIT must be [nu0, gamma, A, B] with gamma, A, B > 0 or nan'
assert FIT_SMOOTH_NBINS >= 1 and FIT_SMOOTH_NBINS % 2 == 1, 'FIT_SMOOTH_NBINS must be odd'
dfreq = abs(freq[1] - freq[0])
if DO_FIT and FIT_SMOOTH_NBINS > 1:
    # smoothed over FIT_SMOOTH_NBINS bins, padded beyond the fit range so without edge effects
    fit_idx_pad = boxcar_fit_grid(freq, FREQ_FIT_RANGE, FIT_SMOOTH_NBINS)
    h_sm = (FIT_SMOOTH_NBINS - 1) // 2
    nu_sm = freq[fit_idx_pad][h_sm:len(fit_idx_pad) - h_sm]
    try:
        p_sm = boxcar_mean(pfit[fit_idx_pad], FIT_SMOOTH_NBINS)
        nu0, gamma, A, B = fit_MLE_boxcar(nu_sm, p_sm, FIT_SMOOTH_NBINS, dfreq,
                                          init=fit_start(nu_sm, p_sm), ftol=FIT_TOL)
    except Exception as e:
        raise RuntimeError('Lorentzian fit failed. Change FREQ_FIT_RANGE or FIT_SMOOTH_NBINS, or set '
                           'DO_FIT = False and give NU0 and GAMMA.') from e
    sigma_nu0, sigma_gamma, sigma_A, sigma_B = np.nan, nan2, nan2, nan2   # Hessian invalid: MC only
    L_fit_values = [nu0, gamma, A, B]
    print(f'fit on the spectrum smoothed over {FIT_SMOOTH_NBINS} bins ({FIT_SMOOTH_NBINS * dfreq:.1f} nHz)')
    if gamma < FIT_SMOOTH_NBINS * dfreq:
        print('WARNING: gamma is narrower than the boxcar and poorly constrained: lower FIT_SMOOTH_NBINS')
elif DO_FIT:
    try:
        nu0, gamma, A, B, sigma_nu0, sigma_gamma, sigma_A, sigma_B = fit_MLE_params(
            freq[freq_fit], pfit[freq_fit], estimate_errors=True,
            init=fit_start(freq[freq_fit], pfit[freq_fit]))
    except Exception as e:
        raise RuntimeError('Lorentzian fit failed. Change FREQ_FIT_RANGE, or set DO_FIT = False '
                           'and give NU0 and GAMMA.') from e
    L_fit_values = [nu0, gamma, A, B]
else:
    nu0, gamma = float(NU0), float(GAMMA)
    A = np.max(pfit[freq_fit])
    B = np.median(pfit[freq_fit])
    sigma_nu0, sigma_gamma, sigma_A, sigma_B = np.nan, nan2, nan2, nan2
    L_fit_values = [np.nan] * 4

filtr = gamma
freq_filt = list(FREQ_FILT) if FREQ_FILT is not None else [nu0 - filtr, nu0 + filtr]
freq_filt_idx = freq_filter(freq, freq_filt)
crit_lat = latMesh[np.argmin(np.abs(m * (om[r_index] - 456) - nu0))]
crit_lat_surf = latMesh[np.argmin(np.abs(m * (om[r_index_surf] - 456) - nu0))]
print(f'nu0 = {nu0:.2f} nHz, gamma = {gamma:.2f} nHz, filter = [{freq_filt[0]:.1f}, {freq_filt[1]:.1f}] nHz, '
      f'{freq_filt_idx.sum()} bins, crit. lat = {crit_lat:.1f} deg')

# %%
#   check the spectra
if SHOW_SPECTRUM or SAVE_SPECTRUM:
    fs = np.fft.fftshift(freq)
    pad = 0.25 * (FREQ_FIT_RANGE[1] - FREQ_FIT_RANGE[0])
    xlim = (FREQ_FIT_RANGE[0] - pad, FREQ_FIT_RANGE[1] + pad)
    in_x = (fs >= xlim[0]) & (fs <= xlim[1])

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5, 5), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 2]})
    for a in (ax, ax2):
        a.axvspan(*FREQ_FIT_RANGE, color='0.92', zorder=0)
        a.axvspan(*freq_filt, color='C0', alpha=0.15, zorder=0)

    # top: target spectrum with the fit / input nu0
    ps = np.fft.fftshift(pfit)
    ax.plot(fs[in_x], ps[in_x], c='0.3', lw=1, label='target spectrum')
    if DO_FIT and FIT_SMOOTH_NBINS > 1:
        ax.plot(fs[in_x], np.convolve(ps, np.ones(FIT_SMOOTH_NBINS) / FIT_SMOOTH_NBINS, mode='same')[in_x],
                c='C0', lw=1.2, label=f'smoothed, {FIT_SMOOTH_NBINS} bins (fitted)')
    ax.fill_between([], [], color='0.92', label='fit / search range')
    ax.fill_between([], [], color='C0', alpha=0.15, label='extraction filter')
    if DO_FIT:
        ff = np.linspace(*FREQ_FIT_RANGE, 1000)
        pars = (nu0, np.log(gamma), np.log(A), np.log(B))
        model = (compute_lorentz_boxcar_ln(ff, *pars, FIT_SMOOTH_NBINS, dfreq) if FIT_SMOOTH_NBINS > 1
                 else compute_lorentz_ln(ff, *pars))
        ax.plot(ff, model, c='C3',
                label=fr'Lorentzian: $\nu_0$={nu0:.1f}, $\gamma$={gamma:.1f} nHz')
        ax.axvline(nu0, c='C3', ls='--', lw=1)
    else:
        nu_peak = freq[freq_fit][np.argmax(pfit[freq_fit])]
        ax.axvline(nu0, c='C3', ls='--', label=fr'input $\nu_0$ = {nu0:.1f} nHz')
        ax.axvline(nu_peak, c='k', ls=':', label=f'max. in fit range = {nu_peak:.1f} nHz')
    ax.set_ylim(0, 1.1 * ps[in_x].max())
    ax.set_ylabel(y_1d)
    ax.legend(fontsize=8, loc='upper left')

    # bottom: the SVD pair, same band, each normalised to its max
    for key, s, p, c in ((A_KEY, sym_p, pA, 'C2'), (B_KEY, sym_t, pB, 'C1')):
        pp = np.fft.fftshift(p)[in_x]
        ax2.plot(fs[in_x], pp / pp.max(), c=c, lw=1, label=p_label(FIELD_TEX[key], s))
    ax2.axvline(nu0, c='C3', ls='--', lw=1)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel(f'SVD fields\n(norm., {band_name} band)')
    ax2.legend(fontsize=8, loc='upper left')
    ax2.set_xlim(xlim)
    ax2.set_xlabel('frequency [nHz]')

    fields_name = {'vel': r'$u_\phi, u_\theta$', 'vortdiv': r'$\delta, \zeta$'}[SVD_FIELDS]
    ax.set_title(f'm = {m}, {comp} ({modetype}), SVD on {fields_name}'
                 f'{"" if SYMMETRIZE else ", unsymmetrised"}\n{dataset}, r = {r_sel:.4f}, {t[0]:.2f}-{t[-1]:.2f}', fontsize=11)
    fig.tight_layout()
    if SAVE_SPECTRUM:
        fig.savefig(f'{ensure_dir(f"{FIG_DIR}/eigenfunction_extraction")}/'
                    f'spec_{dataset}_r{r_sel:.5f}_{SVD_FIELDS}{sym_tag}_{m}_{comp}_{nu0:.1f}_{t_tag}.png')
    if SHOW_SPECTRUM:
        plt.show()
    else:
        plt.close(fig)

# %%
#   extraction
lat_svd = data_mask(gen_lat_mask(lat, 'range', lat_lims=lat_lims), 'SVD range')
lat_impt = np.tile(lat_svd, 2)     # the SVD pair is concatenated along latitude

def extract(fA_s, fB_s):
    """SVD time dependence in the filter band and projection of the field pair onto it."""
    filt_idx = freq_filter(calculate_frequency(fA_s.shape[0], dtt), freq_filt)
    td, s = find_time_dependence(concatenate_fourier_transforms([fA_s, fB_s]), filt_idx, lat_impt, m, R_IDX)
    a_e, efa = project_time_dependence(fA_s, filt_idx, td, m)
    b_e, efb = project_time_dependence(fB_s, filt_idx, td, m)
    return a_e, b_e, efa, efb, td, s

def cross(a_e, b_e):
    """<a b> averaged over longitude, = Re(a)Re(b)/2 + Im(a)Im(b)/2."""
    return 0.5 * (a_e.real * b_e.real + a_e.imag * b_e.imag)

# SVD pair
A_ef, B_ef, efA_arr, efB_arr, time_dep, singular_values = extract(fA, fB)
del fA, fB
ef = {A_KEY: A_ef, B_KEY: B_ef}
ef_arr = {A_KEY: efA_arr, B_KEY: efB_arr}

# the other pair, projected onto the same time dependence (one FFT at a time to save memory)
for key in OTHER_KEYS:
    f_key = calculate_fft_custom_window(fields[key], PARITY[key], ac_type)
    ef[key], ef_arr[key] = project_time_dependence(f_key, freq_filt_idx, time_dep, m)
    del f_key
for key in ef:                     # eigenfunctions on the full grid, NaN where there is no data
    ef[key][..., ~lat_data] = np.nan
    ef_arr[key][..., ~lat_data] = np.nan

rs_raw = cross(ef['up'][R_IDX], ef['ut'][R_IDX])     # <u_phi u_theta>
dz_raw = cross(ef['ud'][R_IDX], ef['uv'][R_IDX])     # <delta zeta>
print('extracted up, ut, ud, uv')

# %%
#   smoothing
lat_val = abs(lat) <= LAT_VALID

def smooth(a, b, prod):
    """
    Legendre smoothing of the (nlat,) eigenfunction pair (ef[a], ef[b]), zeroed
    beyond LAT_VALID. Keys follow modes_smoothing_and_errors.py with the
    field prefixes a, b and the product prefix prod ('rs' or 'dz').
    """
    a_e, b_e = ef[a][R_IDX], ef[b][R_IDX]
    (a_s, b_s, a_er, a_ei, b_er, b_ei, rs_s, rs_e,
     l_arr, fl_a, fl_b, fl_rs, mask) = project_onto_legendre_rs(
        a_e, b_e, lat, symmetryuphi=sym_p, num_samples=N_SAMPLES, l_cutoff=L_CUTOFF)
    a_s, b_s = a_s[None], b_s[None]
    for x in (a_s, b_s):
        x[:, ~lat_val] = np.nan
    for x in (rs_s, a_er, a_ei, b_er, b_ei, rs_e):
        x[~lat_val] = np.nan
    a_2d = get_eigenfunction_2d(a_s, m, lon)
    b_2d = get_eigenfunction_2d(b_s, m, lon)
    return {f'{a}_sm': a_s, f'{b}_sm': b_s, f'{a}_sm2d': a_2d, f'{b}_sm2d': b_2d,
            f'{a}_err_r': a_er, f'{a}_err_i': a_ei, f'{b}_err_r': b_er, f'{b}_err_i': b_ei,
            f'{prod}_sm': rs_s, f'{prod}_sm2d': a_2d * b_2d, f'{prod}_err': rs_e,
            'l_arr': l_arr, f'fl_{a}': fl_a, f'fl_{b}': fl_b, f'fl_{prod}': fl_rs, 'mask': mask}

# l_arr and mask depend only on the parity and L_CUTOFF, so they are the same for both pairs
smoothed = {**smooth('up', 'ut', 'rs'), **smooth('ud', 'uv', 'dz')}

# MC errors on the Lorentzian parameters (only meaningful for a fit)
if DO_FIT and N_MC_FIT > 0:   # each realisation (smoothed if FIT_SMOOTH_NBINS > 1) refitted
    _, _, err_dn, err_up = estimate_errors_mc_boxcar(
        freq[boxcar_fit_grid(freq, FREQ_FIT_RANGE, FIT_SMOOTH_NBINS)], FIT_SMOOTH_NBINS, nu0, gamma, A, B,
        n_mc=N_MC_FIT, seed=0, dof=7, ftol=FIT_TOL)
    nu_err, gamma_err = np.array([err_dn[0], err_up[0]]), np.array([err_dn[1], err_up[1]])
else:
    nu_err, gamma_err = np.array(nan2), np.array(nan2)

# %%
#   save
raw = {**{f'{k}_ef': ef[k] for k in ef}, **{f'ef{k[1]}_arr': ef_arr[k] for k in ef_arr}}
ffname = f'{OUT_DIR}/{dataset}_{m}_{comp}_{nu0:.1f}_{t_tag}.npz'
np.savez(ffname,
    # settings / mode parameters
    dataset=dataset, r=r_sel, ac_type=ac_type, m=m, comp=comp, svd_fields=SVD_FIELDS, symmetrize=SYMMETRIZE,
    mode_name=comp, component={'p': 'phi', 't': 'theta', 'v': 'vorticity', 'd': 'divergence'}[qty],
    mode_symmetry={'+': 'symmetric', '-': 'antisymmetric'}[sym], y_1d=y_1d,
    lat=lat, lon=lon, colat_rad=np.deg2rad(90 - lat),
    lat_data=lat_data, lat_band=lat_filt, lat_svd=lat_svd,
    lat_band_range=(band_lo, band_hi), lat_svd_range=lat_lims,
    nu0=nu0, gamma=gamma, A=A, B=B, filtr=filtr, freq_filt=freq_filt, freq_bins=freq_filt_idx,
    fit_range=FREQ_FIT_RANGE, do_fit=DO_FIT, L_fit_values=L_fit_values, fit_smooth_nbins=FIT_SMOOTH_NBINS,
    fit_init=np.array(FIT_INIT, float), fit_tol=FIT_TOL,
    sigma_nu0=sigma_nu0, sigma_gamma=sigma_gamma, sigma_A=sigma_A, sigma_B=sigma_B,
    nu_err=nu_err, gamma_err=gamma_err, crit_lat=crit_lat, crit_lat_surf=crit_lat_surf,
    freq=freq, pfit=pfit, freq_fit=freq_fit, t=t, t_range=(t[0], t[-1]), l_cutoff=L_CUTOFF, lmmax=lmmax_eff,
    vortdiv_source=vortdiv_source,
    # raw eigenfunctions
    rs=rs_raw, dz=dz_raw, time_dep=time_dep, s=singular_values,
    **raw,
    # smoothed eigenfunctions
    **smoothed)
print(ffname)
