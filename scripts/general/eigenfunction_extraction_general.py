# %%
"""
Extract and smooth the eigenfunction of ONE mode, chosen by (m, comp, frequency).

Combines `eigenfunction_extraction_v0.py` (SVD extraction) and
`Eigenfunction_smoothing_smoothtest.py` (Legendre smoothing) for a single mode
and writes both the raw and the smoothed eigenfunctions to one .npz file:

    OUT_DIR/<dataset>_<m>_<comp>_<nu0>.npz
    OUT_DIR = OUTPUT_ROOT/eigenfunctions_general/<dataset>_r<radius>_<EF_FIELDS>[_unsym]

Workflow
--------
1. Pick m, comp and FREQ_FIT_RANGE in the settings cell, and which fields the
   eigenfunction is extracted from (EF_FIELDS) and whether to symmetrise
   (SYMMETRIZE).
2. Either fit a Lorentzian to the 1D target spectrum (DO_FIT = True), or give
   the peak frequency NU0 and linewidth GAMMA by hand (DO_FIT = False).
3. With SHOW_SPECTRUM = True the spectra are plotted before the (slow)
   extraction starts. Top panel: the 1D target spectrum, with the Lorentzian
   fit if DO_FIT, otherwise with the input NU0 marked. Bottom panel: the
   spectra of the two fields the eigenfunction is extracted from, in the same
   latitude band. Check them, then run the rest.

comp keyword
------------
Three characters, e.g. 'hp-', 'lt+':
  [0] latitude band of the 1D target spectrum: 'h' 60-75, 'm' 30-60, 'l' 0-15 deg
  [1] quantity: 'p' u_phi, 't' u_theta, 'v' radial vorticity, 'd' divergence
  [2] parity of that quantity's field symmetrisation: '+' or '-'
The mode symmetry follows from it: u_theta/vorticity even (or u_phi/divergence
odd) <=> equatorially symmetric mode (sym = '+'). comp sets the target
spectrum, the latitude range used in the SVD, and the mode symmetry; it does
not choose the fields the eigenfunction is extracted from (EF_FIELDS does).

EF_FIELDS
---------
'vel'     (default) u_phi and u_theta.
'vortdiv' horizontal divergence and radial vorticity.
The two fields form a pair (A, B) in which A takes the parity of u_phi and B
that of u_theta: (up, ut) for 'vel', (ud, uv) for 'vortdiv' (divergence has
u_phi's parity, vorticity has u_theta's). Output keys are built from these
prefixes, so a 'vortdiv' file has ud_ef, uv_ef, ud_sm, uva_sm, ... where a
'vel' file has up_ef, ut_ef, up_sm, uta_sm, .... The `rs*` keys always hold
the longitude average of A*B: the Reynolds stress <u_phi u_theta> for 'vel',
<delta zeta> for 'vortdiv'.

SYMMETRIZE
----------
True  (default) fields are (anti)symmetrised about the equator before the
      Fourier transform, and the Legendre smoothing keeps only the l of the
      matching parity.
False unsymmetrised data throughout (FFTs with sym 'none', smoothing with
      symmetryuphi='none'). comp[2] then only sets the nominal mode label
      (modetype); the stored sym_p, sym_t are 'none'.

Output keys (A, B = up, ut or ud, uv)
-------------------------------------
Raw (names as in eigenfunction_extraction_v0 / SFF_DIR files for 'vel'):
  A_ef, B_ef, efA_arr, efB_arr (efp_arr, eft_arr / efd_arr, efv_arr), time_dep, s, rs,
  A_all_ind, B_all_ind, rs_all_ind, t_cm_ind,            (independent chunks)
  A_all_mavg, B_all_mavg, rs_all_mavg, t_cm_mavg,        (overlapping chunks)
  A_efa, B_efa, rs_efa, t_efa / A_efq, B_efq, rs_efq, t_efq  (active / quiet)
  freq, pfit, freq_fit, fit_range, freq_filt, freq_bins, nu0, gamma, A, B, ...
Smoothed (names as in Eigenfunction_smoothing_smoothtest for 'vel', except rs*):
  A_sm, B_sm, A_sm2d, B_sm2d, rs_sm, rs_sm2d, rs_err, A_err_r/i, B_err_r/i,
  l_arr, fl_A, fl_B, fl_rs, mask,
  Aa_sm, Ba_sm, ..., rsa_sm, rsa_sm2d, rsa_err (active; 'q' for quiet),
  A_sm_mavg, B_sm_mavg, rs_sm_mavg, rs_err_mavg (+ *_ind for the independent chunks),
  modetype, sym, sym_p, sym_t, y_1d, ef_fields, symmetrize, crit_lat_surf, nu_err, gamma_err
"""
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

from inertial_mode.config import (ensure_dir, FIG_DIR, GLOBAL_HS_FITS,
                                  OUTPUT_ROOT)
from inertial_mode.pipeline_v2 import (apply_rotation_factor,
                                       calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       compute_lorentz_ln,
                                       concatenate_fourier_transforms,
                                       estimate_errors_mc,
                                       expand_grid_all_lats,
                                       find_rotation_factor,
                                       find_time_dependence, fit_MLE_params,
                                       freq_filter, gen_lat_mask,
                                       get_eigenfunction_2d,
                                       project_time_dependence, read_flowmaps)
from inertial_mode.legendre_projection import project_onto_legendre_rs

# %%
# ----------------------------------------------------------------- settings
dataset   = 'hmi_rda_05_new_300'
DEPTH_IDX = -1                 # index into the dataset's radius grid
lmmax     = 30                 # SH truncation for vorticity / divergence
ac_type   = 'old2'             # amplitude correction

m              = 1
comp           = 'hp-'
FREQ_FIT_RANGE = [-250, 50]    # nHz, range of the 1D spectrum used for the fit / peak search

EF_FIELDS  = 'vel'             # 'vel' (u_phi, u_theta) or 'vortdiv' (divergence, vorticity)
SYMMETRIZE = True              # False -> use the unsymmetrised data throughout

DO_FIT = True
# Only used if DO_FIT = False:
NU0   = -100.                  # nHz, input peak frequency
GAMMA = 7.5                    # nHz, input linewidth (filter half-width = 2*GAMMA)
# Optional explicit frequency filter [lo, hi] in nHz; None -> [nu0-2*gamma, nu0+2*gamma]
FREQ_FILT = None

APPLY_PHASE_ROTATION = False   # v0 rotated the full-series eigenfunction to a fixed phase at LAT_ANCHOR
LAT_ANCHOR = 0

# time chunks (in samples of the flow maps)
N_CHUNKS = 4                   # independent chunks
DT, dt   = 3840, 960           # overlapping chunks: window length, step
ACTIVE   = (2012, 2015)        # years
QUIET    = (2018, 2021)

# smoothing
L_CUTOFF   = 25
N_SAMPLES  = 1000              # MC samples for the smoothing error bars
LAT_VALID  = 85.               # |lat| beyond which the smoothed eigenfunction is set to 0
N_MC_FIT   = 1000              # MC realisations for the Lorentzian parameter errors (DO_FIT only)

SHOW_SPECTRUM = True           # plot the target spectrum (with fit / input nu0) and the extraction fields' spectra
SAVE_SPECTRUM = False          # also save that figure to FIG_DIR/eigenfunction_extraction

# %%
# ----------------------------------------------------------------- comp keyword, fields, symmetry
assert len(comp) == 3 and comp[0] in 'hml' and comp[1] in 'ptvd' and comp[2] in '+-', \
    f"comp must look like 'hp-' / 'lt+', got {comp!r}"
assert EF_FIELDS in ('vel', 'vortdiv'), f"EF_FIELDS must be 'vel' or 'vortdiv', got {EF_FIELDS!r}"
band, qty, fsym = comp[0], comp[1], comp[2]

# latitude band of the target spectrum, latitude range used in the SVD
BANDS = {'h': ((60, 75), [-80, 80],     r'$60\degree\leq|90\degree-\theta|\leq 75\degree$', 'HL'),
         'm': ((30, 60), [-72.5, 72.5], r'$30\degree\leq|90\degree-\theta|\leq 60\degree$', 'ML'),
         'l': ((0, 15),  [-60, 60],     r'$|90\degree-\theta|\leq 15\degree$',               'ER')}
(band_lo, band_hi), lat_lims, band_label, band_name = BANDS[band]

# mode symmetry: u_theta, vorticity even / u_phi, divergence odd  <=>  sym = '+'
even_for_sym_plus = {'t': '+', 'v': '+', 'p': '-', 'd': '-'}[qty]
sym = '+' if fsym == even_for_sym_plus else '-'
flip = {'+': '-', '-': '+'}
modetype = f'{band_name}${sym}$'
if SYMMETRIZE:
    sym_p, sym_t = flip[sym], sym      # parities of the A (u_phi-like) and B (u_theta-like) fields
    fsym_used = fsym
else:
    sym_p = sym_t = fsym_used = 'none'

# extraction field pair: A has u_phi's parity, B has u_theta's
A_KEY, B_KEY = {'vel': ('up', 'ut'), 'vortdiv': ('ud', 'uv')}[EF_FIELDS]
TEX = {'p': r'\phi', 't': r'\theta', 'v': r'\zeta', 'd': r'\delta'}
FIELD_TEX = {'up': TEX['p'], 'ut': TEX['t'], 'uv': TEX['v'], 'ud': TEX['d']}

def p_label(tex, s):
    return f'$P_{{{tex}}}^{s}$' if s != 'none' else f'$P_{{{tex}}}$'

y_1d = f'{p_label(TEX[qty], fsym_used)} {band_label}'
sym_tag = '' if SYMMETRIZE else '_unsym'
print(f'm={m}  comp={comp}  ->  mode symmetry {sym} ({modetype}); extracting from {A_KEY} [{sym_p}], '
      f'{B_KEY} [{sym_t}]' + ('' if SYMMETRIZE else '  (unsymmetrised)'))

# %%
# ----------------------------------------------------------------- load data
up, ut, lat, lon, r_grid, t, dtt = read_flowmaps(dataset)
r_sel = float(r_grid[DEPTH_IDX])
# Collapse to the chosen depth; from here on the depth axis has length 1, index it with R_IDX.
up, ut = up[:, DEPTH_IDX][:, None], ut[:, DEPTH_IDX][:, None]
R_IDX = 0
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
nt, nr, nlat, nlon = up.shape
u_factor = 2e-9 * dtt / (nt * nlon * nlon)
freq = calculate_frequency(nt, dtt)

fields = {'up': up, 'ut': ut}
if EF_FIELDS == 'vortdiv' or qty in 'vd':
    fields['uv'], fields['ud'] = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
QTY_KEY = {'p': 'up', 't': 'ut', 'v': 'uv', 'd': 'ud'}[qty]
uA, uB = fields[A_KEY], fields[B_KEY]

OUT_DIR = ensure_dir(f'{OUTPUT_ROOT}/eigenfunctions_general/{dataset}_r{r_sel:.5f}_{EF_FIELDS}{sym_tag}')

# high-res differential rotation for the critical latitude
hdus = fits.open(GLOBAL_HS_FITS)
om = np.nanmean(hdus['rot_nHz'].data, axis=0)   # [r, lat], one hemisphere, nHz
latMesh = hdus['latitude'].data['lat']
r_dr = hdus['rmesh'].data['r']
r_index = np.argmin(np.abs(r_dr - r_sel))
r_index_surf = np.argmin(np.abs(r_dr - 1))

# %%
# ----------------------------------------------------------------- target 1D spectrum
lat_filt = (abs(lat) >= band_lo) & (abs(lat) <= band_hi)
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
if DO_FIT:
    try:
        nu0, gamma, A, B, sigma_nu0, sigma_gamma, sigma_A, sigma_B = fit_MLE_params(
            freq[freq_fit], pfit[freq_fit], estimate_errors=True)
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

filtr = 2 * gamma
freq_filt = list(FREQ_FILT) if FREQ_FILT is not None else [nu0 - filtr, nu0 + filtr]
freq_filt_idx = freq_filter(freq, freq_filt)
crit_lat = latMesh[np.argmin(np.abs(m * (om[r_index] - 456.1) - nu0))]
crit_lat_surf = latMesh[np.argmin(np.abs(m * (om[r_index_surf] - 456.1) - nu0))]
print(f'nu0 = {nu0:.2f} nHz, gamma = {gamma:.2f} nHz, filter = [{freq_filt[0]:.1f}, {freq_filt[1]:.1f}] nHz, '
      f'{freq_filt_idx.sum()} bins, crit. lat = {crit_lat:.1f} deg')

# %%
# ----------------------------------------------------------------- check the spectra
if SHOW_SPECTRUM or SAVE_SPECTRUM:
    fs = np.fft.fftshift(freq)
    pad = 0.25 * (FREQ_FIT_RANGE[1] - FREQ_FIT_RANGE[0])
    xlim = (FREQ_FIT_RANGE[0] - pad, FREQ_FIT_RANGE[1] + pad)
    in_x = (fs >= xlim[0]) & (fs <= xlim[1])

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 2]})
    for a in (ax, ax2):
        a.axvspan(*FREQ_FIT_RANGE, color='0.92', zorder=0)
        a.axvspan(*freq_filt, color='C0', alpha=0.15, zorder=0)

    # top: target spectrum with the fit / input nu0
    ps = np.fft.fftshift(pfit)
    ax.plot(fs[in_x], ps[in_x], c='0.3', lw=1, label='target spectrum')
    ax.fill_between([], [], color='0.92', label='fit / search range')
    ax.fill_between([], [], color='C0', alpha=0.15, label='extraction filter')
    if DO_FIT:
        ff = np.linspace(*FREQ_FIT_RANGE, 1000)
        ax.plot(ff, compute_lorentz_ln(ff, nu0, np.log(gamma), np.log(A), np.log(B)), c='C3',
                label=fr'Lorentzian: $\nu_0$={nu0:.1f}, $\gamma$={gamma:.1f} nHz')
        ax.axvline(nu0, c='C3', ls='--', lw=1)
    else:
        nu_peak = freq[freq_fit][np.argmax(pfit[freq_fit])]
        ax.axvline(nu0, c='C3', ls='--', label=fr'input $\nu_0$ = {nu0:.1f} nHz')
        ax.axvline(nu_peak, c='k', ls=':', label=f'max. in fit range = {nu_peak:.1f} nHz')
    ax.set_ylim(0, 1.1 * ps[in_x].max())
    ax.set_ylabel(y_1d)
    ax.legend(fontsize=8, loc='upper left')

    # bottom: the two fields the eigenfunction is extracted from, same band, each normalised to its max
    for key, s, p, c in ((A_KEY, sym_p, pA, 'C2'), (B_KEY, sym_t, pB, 'C1')):
        pp = np.fft.fftshift(p)[in_x]
        ax2.plot(fs[in_x], pp / pp.max(), c=c, lw=1, label=p_label(FIELD_TEX[key], s))
    ax2.axvline(nu0, c='C3', ls='--', lw=1)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel(f'extraction fields\n(norm., {band_name} band)')
    ax2.legend(fontsize=8, loc='upper left')
    ax2.set_xlim(xlim)
    ax2.set_xlabel('frequency [nHz]')

    fields_name = {'vel': r'$u_\phi, u_\theta$', 'vortdiv': r'$\delta, \zeta$'}[EF_FIELDS]
    ax.set_title(f'm = {m}, {comp} ({modetype}), from {fields_name}'
                 f'{"" if SYMMETRIZE else ", unsymmetrised"}\n{dataset}, r = {r_sel:.4f}', fontsize=11)
    fig.tight_layout()
    if SAVE_SPECTRUM:
        fig.savefig(f'{ensure_dir(f"{FIG_DIR}/eigenfunction_extraction")}/'
                    f'spec_{dataset}_r{r_sel:.5f}_{EF_FIELDS}{sym_tag}_{m}_{comp}_{nu0:.1f}.png')
    if SHOW_SPECTRUM:
        plt.show()
    else:
        plt.close(fig)

# %%
# ----------------------------------------------------------------- extraction
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=2)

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

# full time series
A_ef, B_ef, efA_arr, efB_arr, time_dep, singular_values = extract(fA, fB)
del fA, fB
if APPLY_PHASE_ROTATION:
    rotation_factor = find_rotation_factor(B_ef, lat, LAT_ANCHOR)
    A_ef = apply_rotation_factor(A_ef, rotation_factor)
    B_ef = apply_rotation_factor(B_ef, rotation_factor)
rs_raw = cross(A_ef[R_IDX], B_ef[R_IDX])

# independent chunks
A_all, B_all, rs_all, t_cm = [], [], [], []
for a_c, b_c, t_c in zip(np.array_split(uA, N_CHUNKS, axis=0),
                         np.array_split(uB, N_CHUNKS, axis=0),
                         np.array_split(t, N_CHUNKS, axis=0)):
    a_e, b_e = extract(*fts(a_c, b_c))[:2]
    A_all.append(a_e); B_all.append(b_e)
    rs_all.append(cross(a_e[R_IDX], b_e[R_IDX]))
    t_cm.append((t_c[0] + t_c[-1]) / 2.)
A_all_ind, B_all_ind, rs_all_ind, t_cm_ind = map(np.array, (A_all, B_all, rs_all, t_cm))

# overlapping chunks
A_all, B_all, rs_all, t_cm = [], [], [], []
j = 0
while j * dt + DT <= nt:
    sl = slice(j * dt, j * dt + DT)
    a_e, b_e = extract(*fts(uA[sl], uB[sl]))[:2]
    A_all.append(a_e); B_all.append(b_e)
    rs_all.append(cross(a_e[R_IDX], b_e[R_IDX]))
    t_cm.append((t[sl][0] + t[sl][-1]) / 2.)
    j += 1
A_all_mavg, B_all_mavg, rs_all_mavg, t_cm_mavg = map(np.array, (A_all, B_all, rs_all, t_cm))

# active and quiet Sun
def extract_period(years):
    tm = (t >= years[0]) & (t <= years[1])
    a_e, b_e = extract(*fts(uA[tm], uB[tm]))[:2]
    return a_e, b_e, cross(a_e, b_e), t[tm]

A_efa, B_efa, rs_a, t_act = extract_period(ACTIVE)
A_efq, B_efq, rs_q, t_qui = extract_period(QUIET)
print(f'extracted: full, {len(t_cm_ind)} independent chunks, {len(t_cm_mavg)} overlapping chunks, active, quiet')

# %%
# ----------------------------------------------------------------- smoothing
lat_val = abs(lat) <= LAT_VALID

def smooth(a_e, b_e, a=A_KEY, b=B_KEY, sfx=''):
    """
    Legendre smoothing of one (nlat,) eigenfunction pair, zeroed beyond LAT_VALID.
    Keys follow Eigenfunction_smoothing_smoothtest.py with the field prefixes a, b
    and the period suffix sfx ('' full, 'a' active, 'q' quiet).
    """
    (a_s, b_s, a_er, a_ei, b_er, b_ei, rs_s, rs_e,
     l_arr, fl_a, fl_b, fl_rs, mask) = project_onto_legendre_rs(
        a_e, b_e, lat, symmetryuphi=sym_p, num_samples=N_SAMPLES, l_cutoff=L_CUTOFF)
    a_s, b_s = a_s[None], b_s[None]
    for x in (a_s, b_s):
        x[:, ~lat_val] = 0
    for x in (rs_s, a_er, a_ei, b_er, b_ei, rs_e):
        x[~lat_val] = 0
    a_2d = get_eigenfunction_2d(a_s, m, lon)
    b_2d = get_eigenfunction_2d(b_s, m, lon)
    a_, b_ = a + sfx, b + sfx
    return {f'{a_}_sm': a_s, f'{b_}_sm': b_s, f'{a_}_sm2d': a_2d, f'{b_}_sm2d': b_2d,
            f'{a_}_err_r': a_er, f'{a_}_err_i': a_ei, f'{b_}_err_r': b_er, f'{b_}_err_i': b_ei,
            f'rs{sfx}_sm': rs_s, f'rs{sfx}_sm2d': a_2d * b_2d, f'rs{sfx}_err': rs_e,
            f'l{sfx}_arr': l_arr, f'fl{sfx}_{a}': fl_a, f'fl{sfx}_{b}': fl_b, f'fl{sfx}_rs': fl_rs,
            f'mask{sfx}': mask}

smoothed = {}
smoothed.update(smooth(A_ef[R_IDX], B_ef[R_IDX]))
smoothed.update(smooth(A_efa[R_IDX], B_efa[R_IDX], sfx='a'))
smoothed.update(smooth(A_efq[R_IDX], B_efq[R_IDX], sfx='q'))
for tag, As, Bs in (('mavg', A_all_mavg, B_all_mavg), ('ind', A_all_ind, B_all_ind)):
    sms = [smooth(a_e[R_IDX], b_e[R_IDX]) for a_e, b_e in zip(As, Bs)]
    smoothed[f'{A_KEY}_sm_{tag}'] = np.array([s[f'{A_KEY}_sm'][0] for s in sms])
    smoothed[f'{B_KEY}_sm_{tag}'] = np.array([s[f'{B_KEY}_sm'][0] for s in sms])
    smoothed[f'rs_sm_{tag}'] = np.array([s['rs_sm'] for s in sms])
    smoothed[f'rs_err_{tag}'] = np.array([s['rs_err'] for s in sms])

# MC errors on the Lorentzian parameters (only meaningful for a fit)
if DO_FIT and N_MC_FIT > 0:
    _, _, err_dn, err_up = estimate_errors_mc(freq[freq_fit], nu0, gamma, A, B, n_mc=N_MC_FIT, seed=0, dof=7)
    nu_err, gamma_err = np.array([err_dn[0], err_up[0]]), np.array([err_dn[1], err_up[1]])
else:
    nu_err, gamma_err = np.array(nan2), np.array(nan2)

# %%
# ----------------------------------------------------------------- save
a, b = A_KEY, B_KEY
raw = {
    f'{a}_ef': A_ef, f'{b}_ef': B_ef, f'ef{a[1]}_arr': efA_arr, f'ef{b[1]}_arr': efB_arr,
    f'{a}_all_ind': A_all_ind, f'{b}_all_ind': B_all_ind,
    f'{a}_all_mavg': A_all_mavg, f'{b}_all_mavg': B_all_mavg,
    f'{a}_efa': A_efa, f'{b}_efa': B_efa, f'{a}_efq': A_efq, f'{b}_efq': B_efq,
}
ffname = f'{OUT_DIR}/{dataset}_{m}_{comp}_{nu0:.1f}.npz'
np.savez(ffname,
    # settings / mode parameters
    dataset=dataset, r=r_sel, ac_type=ac_type, m=m, comp=comp, ef_fields=EF_FIELDS, symmetrize=SYMMETRIZE,
    sym=sym, sym_p=sym_p, sym_t=sym_t, modetype=modetype, y_1d=y_1d,
    lat=lat, lon=lon, colat_rad=np.deg2rad(90 - lat), lat_lims=lat_lims,
    nu0=nu0, gamma=gamma, A=A, B=B, filtr=filtr, freq_filt=freq_filt, freq_bins=freq_filt_idx,
    fit_range=FREQ_FIT_RANGE, do_fit=DO_FIT, L_fit_values=L_fit_values,
    sigma_nu0=sigma_nu0, sigma_gamma=sigma_gamma, sigma_A=sigma_A, sigma_B=sigma_B,
    nu_err=nu_err, gamma_err=gamma_err, crit_lat=crit_lat, crit_lat_surf=crit_lat_surf,
    freq=freq, pfit=pfit, freq_fit=freq_fit, t=t, l_cutoff=L_CUTOFF,
    phase_rotated=APPLY_PHASE_ROTATION,
    # raw eigenfunctions
    rs=rs_raw, time_dep=time_dep, s=singular_values,
    rs_all_ind=rs_all_ind, t_cm_ind=t_cm_ind, rs_all_mavg=rs_all_mavg, t_cm_mavg=t_cm_mavg,
    rs_efa=rs_a, t_efa=t_act, rs_efq=rs_q, t_efq=t_qui,
    **raw,
    # smoothed eigenfunctions
    **smoothed)
print(ffname)
