"""
Extract and smooth the eigenfunctions of many modes in one time span, with all
settings read from a TOML file.

    python scripts/general/multi_mode_extraction.py config.toml
    python scripts/general/multi_mode_extraction.py config.toml --check            # spectra and frequencies only
    python scripts/general/multi_mode_extraction.py config.toml --only highlat_sym.m1  # one mode
    python scripts/general/multi_mode_extraction.py config.toml --only critlat_sym rossby.m3  # a family and a mode
    python scripts/general/multi_mode_extraction.py config.toml --check --warnings  # also show numpy RuntimeWarnings

The extraction itself is the one of `single_mode_extraction.py` (SVD time
dependence of a field pair, projection of u_phi, u_theta, divergence and
vorticity onto it, Legendre smoothing). What the TOML adds is the choice of
modes and of the time span (the maps with time_start <= t < time_end). Only the
maps of the time span are used, for everything (mode frequencies change with time). For every mode:

1. Fit. A Lorentzian is fitted to the 1D target spectrum of the time span in
   `fit_range_nhz` -> mode frequency nu0, linewidth gamma (FWHM), A, B.
   gamma >= 2 frequency bins, and the fit starts at the maximum of the
   smoothed spectrum, so that a one-bin spike does not capture it.
   Optionally (fit_smooth_nbins = N > 1) the spectrum is first smoothed by a
   running mean over N bins and fitted with the Lorentzian smoothed the same
   way (so gamma is not broadened); the errors then come only from the Monte
   Carlo, in which each realisation is smoothed and refitted. Only the fits
   use the smoothed spectrum; the filter, nu_max and the extraction use the raw one.
   fit_init and fit_tol set the starting point and the tolerance of the target
   fit (fit_tol also of the other fits and of the MC refits).
2. The SVD filter (the frequency bins the SVD and the projections use) is
   `filter_range_nhz` if the mode sets it, else
       nu0 +- filter_halfwidth_linewidths * gamma.
   nu_max is the frequency of the highest bin of the target spectrum inside the
   filter. With a hand-set filter the fit is not used, so nu_max (not nu0) is the
   mode frequency: it is marked in the figure and gives the critical latitude.
3. Extraction and smoothing as in single_mode_extraction.py; one .npz per mode.

`--check` runs steps 1-2 and writes the figure, so the ranges can be checked
before the slow extraction. numpy RuntimeWarnings (division by sin(theta) at the
poles, all-NaN rows of the padded grid) are expected and hidden during the run;
`--warnings` shows them. The filter is scoped to the run, so it does not stay on
in an IPython session after `%run`.

TOML layout
-----------
[dataset]                       # required
id         = "hmi_rda_05_new_300"   # a map_ID known to read_flowmaps
output_dir = "/folder"              # relative paths are relative to the TOML file
figure_dir = "/folder"
frame      = "Carrington"           # the only frame read_flowmaps provides
carrington_rotation_nhz = 456       # optional (456), frame rate in nHz, for the critical latitude
depth_index = -1                    # optional (-1), index into the radius grid
vortdiv    = "auto"                 # optional ("auto"): vorticity, divergence "computed" from the flow
                                    #   maps (lmmax of [extraction]) or "stored" (LCT maps only, lmmax 35);
                                    #   auto = stored for hmi_lct_*, computed otherwise

[time]                          # optional; without it, the whole series
time_start = 2012.0                 # optional (start of the data), decimal years
time_end   = 2017.0                 # optional (end of the data); maps with time_start <= t < time_end

[extraction]                    # optional, defaults shown
svd_fields = "vel"                  # "vel" (u_phi, u_theta) or "vortdiv" (divergence, vorticity); default
                                    #   for all modes, may be set per family or mode
symmetrize = true                   # (anti)symmetrise about the equator before the FFT
ac_type = "old2"                    # amplitude correction for data gaps: new | old | old2 | none
lmmax = 30                          # l, m limit of the SHT for vorticity, divergence; m <= lmmax
filter_halfwidth_linewidths = 1.0   # SVD filter half-width in units of gamma (modes without filter_range_nhz)
l_cutoff = 25                       # highest l of the Legendre smoothing
n_samples = 1000                    # MC samples for the smoothing error bars
lat_valid_deg = 85.0                # smoothed eigenfunctions are NaN beyond this |lat|
n_mc_fit = 1000                     # MC realisations for the fit errors (0 = off)
fit_smooth_nbins = 1                # odd; running mean over this many frequency bins before the
                                    #   Lorentzian fits (1 = off); may be set per family or mode
fit_init = [nan, nan, nan, nan]     # starting [nu0 nHz, gamma nHz, A, B] of the target fit (linear
                                    #   units, as in the log); nan = automatic, as before: maximum of the
                                    #   smoothed spectrum, 20 nHz, max - median, median; may be set per mode
fit_tol = 1e-14                     # ftol of L-BFGS-B for all fits and MC refits (the value used before;
                                    #   gtol stays 1e-10); may be set per mode
normalize_range_nhz = [300, 500]    # optional (none): band of the per-latitude median in the third
                                    #   row of the figure; may be set per family or mode. Without it:
                                    #   the plotted frequency window minus fit range and filter,
                                    #   at least 50 nHz on each side

[<family>]                      # any other table: a mode family, e.g. highlat_sym, rossby
symmetry = "symmetric"              # equatorial symmetry of the mode (of its radial vorticity):
                                    # symmetric = u_theta^+, u_phi^-; antisymmetric = u_theta^-, u_phi^+
component = "phi"                   # phi | theta | vorticity | divergence (target spectrum)
latitude_band_deg = [37.5, 67.5]    # signed, inclusive; grid latitudes averaged for the 1D spectrum
svd_latitude_range_deg = [-80, 80]  # signed, inclusive; latitudes the SVD is done on

[<family>.m<m>]                 # one table per mode, e.g. highlat_sym.m1; further modes of the
                                # same m take a letter suffix: m4b, m4c (label in file names)
component = "theta"                 # component, latitude_band_deg and svd_latitude_range_deg
latitude_band_deg = [67.5, 67.5]    #   may be set here instead of (or overriding) the family
fit_range_nhz = [-190, 110]         # required: range of the Lorentzian fit -> nu0, gamma, A, B
filter_range_nhz = [-100, -70]      # optional: SVD filter set by hand, used as given;
                                    #   default nu0 +- filter_halfwidth_linewidths * gamma
svd_fields = "vortdiv"              # optional (also in the family): overrides [extraction] svd_fields
normalize_range_nhz = [-500, -400]  # optional (also in the family): overrides [extraction]
fit_smooth_nbins = 5                # optional (also in the family): overrides [extraction]
fit_init = [-60, 40, nan, nan]      # optional (mode only, not in the family): overrides [extraction]
fit_tol = 1e-12                     # optional (mode only, not in the family): overrides [extraction]

symmetry is set per family. component, latitude_band_deg and svd_latitude_range_deg are set in
the family, in the mode table (which wins), or both; every mode needs all three. The parity of the
target spectrum follows from symmetry and component (u_phi^- for a symmetric mode, u_theta^-
for an antisymmetric one, ...). All frequencies are in the Carrington frame. A family without
m-tables is skipped. The output folder name contains the mode's svd_fields, so modes with
"vel" and "vortdiv" in one TOML write to two folders.

Output
------
<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/
    <id>_<family>_<label>_t<start>-<end>.npz   label = table name, e.g. m4b; <start>-<end> = the
                                      first and last map used. Keys below
<figure_dir>/<id>_<family>_<label>_spectra.png     time span, 3x4: 1D spectra with the fits
                                      (top), latitude-frequency power at this m with the
                                      averaging latitudes and the SVD filter (middle, colour scale
                                      set by |lat| <= 75 deg), the same power divided at each
                                      latitude by its median in the normalisation band (bottom,
                                      green in the top row); target | other velocity component |
                                      the remaining two fields (vorticity, divergence for a
                                      velocity target; fitted for the figure only)

Other velocity component: next to the target component, the other velocity component of the same
mode symmetry (u_theta for a phi or divergence target, u_phi for a theta or vorticity target) is
fitted the same way, for comparison only: the fit is in the log and the figure, not in the .npz,
and does not change the filter. Its fit may fail without stopping the run. To use it instead,
set `component` in the mode table.

.npz keys
  settings      config_toml (the text before the first table, [dataset], [time], [extraction] and
                the mode's family and mode tables, with comments: a valid TOML for this one mode),
                git_commit, dataset, r, frame, family, m, label, mode_name (family.label),
                component, mode_symmetry,
                svd_fields, symmetrize, ac_type, y_1d, lat, lon, colat_rad, l_cutoff, lmmax,
                vortdiv_source (computed | stored).
                mode_symmetry refers to the
                radial vorticity about the equator; the parities follow from it
                (symmetric: u_theta+, u_phi-, vorticity+, divergence-; antisymmetric:
                the opposite) and are applied only if symmetrize
  time span     time_span (as in the TOML), t, t_range (first and last map), freq, and the 1D
                spectra of all four fields, spec_up, spec_ut, spec_uv, spec_ud (parities of
                the mode symmetry, averaged over latitude_band_deg; the target is `component`)
  binned        the target spectrum binned in frequency to about 8 nHz (binned_nbins raw bins,
                one bin starting at 0 nHz; raw, not the fit's smoothing): binned_freq (bin
                centres, increasing), binned_spectrum_1d (the latitude-band average the fit
                starts from). The full spectra (every latitude and m) are saved by
                power_spectra.py (SAVE_SPECTRA) over the whole series (same bin edges if
                this time span is the whole series); older files also
                have binned_spectrum_2d (n_bins, nlat)
  fit           nu0, gamma (FWHM), A, B, fit_range, fit_smooth_nbins, fit_init, fit_tol, sigma_nu0, sigma_gamma
                (Hessian; NaN if fit_smooth_nbins > 1), nu_err, gamma_err (MC), on the time
                span (names as in single_mode_extraction.py); crit_lat, crit_lat_surf
  filter        freq_filt ([lo, hi] used), freq_bins, filter_from_toml, nu_max (highest
                bin of the target spectrum in the filter); crit_lat uses nu_max if
                filter_from_toml, else nu0
  latitudes     boolean masks over lat: lat_data (latitudes with data in the time span),
                lat_band (averaged into the 1D spectra), lat_svd (used in the SVD); both bands
                are the TOML ranges (lat_band_range, lat_svd_range) restricted to lat_data
  eigenfunctions as in single_mode_extraction.py: raw (up_ef, ut_ef, uv_ef, ud_ef, ef*_arr,
                rs, dz, time_dep, s; on the full grid lat, NaN where there is no data) and
                smoothed (*_sm, *_sm2d, *_err_r, *_err_i, rs_sm, dz_sm, rs_err, dz_err, l_arr,
                fl_*, mask)
"""
import argparse
import re
import subprocess
import time
import tomllib
import warnings
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import minimize

from inertial_mode.config import ensure_dir, GLOBAL_HS_FITS
from inertial_mode.pipeline_v2 import (boxcar_fit_grid, boxcar_mean,
                                       calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       compute_lorentz_boxcar_ln,
                                       compute_lorentz_ln, compute_MLE_boxcar_ln,
                                       concatenate_fourier_transforms,
                                       estimate_errors_mc_boxcar,
                                       expand_grid_all_lats,
                                       find_time_dependence,
                                       freq_filter, gen_lat_mask,
                                       get_eigenfunction_2d,
                                       LCT_TAGS, project_time_dependence,
                                       read_flowmaps, read_stored_vortdiv,
                                       trim_empty_lats)
from inertial_mode.legendre_projection import project_onto_legendre_rs
from inertial_mode.binning import bin_spectrum

# --------------------------------------------------------------------------
#   configuration
# --------------------------------------------------------------------------
DATASET_KEYS = {'id': None, 'output_dir': None, 'figure_dir': None, 'frame': None,
                'carrington_rotation_nhz': 456., 'depth_index': -1, 'vortdiv': 'auto'}
TIME_KEYS = {'time_start': None, 'time_end': None}
EXTRACTION_KEYS = {'svd_fields': 'vel', 'symmetrize': True, 'ac_type': 'old2', 'lmmax': 30,
                   'filter_halfwidth_linewidths': 1.0, 'l_cutoff': 25, 'n_samples': 1000,
                   'lat_valid_deg': 85.0, 'n_mc_fit': 1000, 'normalize_range_nhz': None,
                   'fit_smooth_nbins': 1, 'fit_init': [np.nan] * 4, 'fit_tol': 1e-14}
MODE_NAME = re.compile(r'm(\d+)([a-z]*)')   # m4, m4b, ...
SHARED_KEYS = {'component', 'latitude_band_deg', 'svd_latitude_range_deg'}   # family default, mode override
OPTIONAL_SHARED = {'svd_fields', 'normalize_range_nhz', 'fit_smooth_nbins'}   # same, falling back to [extraction]
FAMILY_KEYS = {'symmetry'} | SHARED_KEYS | OPTIONAL_SHARED
MODE_KEYS = {'fit_range_nhz': None, 'filter_range_nhz': None, 'fit_init': None, 'fit_tol': None}   # mode only

COMPONENTS = {'phi': 'p', 'theta': 't', 'vorticity': 'v', 'divergence': 'd'}
SYMMETRIES = {'symmetric': '+', 'antisymmetric': '-'}
# parity of each component for an equatorially symmetric mode
EVEN_FOR_SYM_PLUS = {'t': '+', 'v': '+', 'p': '-', 'd': '-'}
QTY_KEY = {'p': 'up', 't': 'ut', 'v': 'uv', 'd': 'ud'}
PAIRS = {'vel': ('up', 'ut'), 'vortdiv': ('ud', 'uv')}
TEX = {'up': r'\phi', 'ut': r'\theta', 'uv': r'\zeta', 'ud': r'\delta'}
FLIP = {'+': '-', '-': '+'}
# the other velocity component, shown next to the target one: u_phi-parity quantities (up, ud)
# -> u_theta, u_theta-parity quantities (ut, uv) -> u_phi
ALT_VEL = {'up': 'ut', 'ud': 'ut', 'ut': 'up', 'uv': 'up'}
# Lorentzian fit: gamma >= GAMMA_MIN_BINS frequency bins, so that the fit cannot lock onto a
# one-bin spike; the starting nu is the maximum of the spectrum smoothed over START_SMOOTH_BINS bins
GAMMA_MIN_BINS = 2
START_SMOOTH_BINS = 5
VMAX_LAT = 75.   # colour scale of the latitude-frequency power: set by |lat| <= VMAX_LAT
NORM_VMAX = 8.   # colour scale of the normalised power: 0 to NORM_VMAX times the median
BIN_TARGET_NHZ = 8.   # frequency resolution of the binned target spectra saved in the .npz
NORM_SIDE_NHZ = 50.   # default normalisation band: at least this wide on each side of fit range + filter


def _section(cfg, name, spec, where):
    """Check one table against spec and fill in the defaults."""
    tab = cfg.get(name, {})
    unknown = set(tab) - set(spec)
    if unknown:
        raise ValueError(f'{where}[{name}]: unknown keys {sorted(unknown)}; allowed {sorted(spec)}')
    missing = sorted(REQUIRED[name] - set(tab))
    if missing:
        raise ValueError(f'{where}[{name}]: missing keys {missing}')
    return {**spec, **tab}


# required keys of the fixed tables; every other top-level table is a mode family
REQUIRED = {'dataset': {'id', 'output_dir', 'figure_dir', 'frame'},
            'time': set(),
            'extraction': set()}


TABLE_HEADER = re.compile(r'\s*\[([^\[\]]+)\]\s*(#.*)?')   # [name] or [a.b], not [[array]]


def _same(a, b):
    """a == b for parsed TOML, with nan == nan (fit_init may hold nan)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


def mode_toml_text(text, cfg, family, label, where):
    """The part of the TOML text that concerns one mode, with its comments.

    The text is split at the table headers; the text before the first table,
    the fixed tables, [family] and [family.label] are kept (comment lines
    between tables go with the table above). The excerpt is parsed again and
    must give the same settings as the full file.
    """
    keep = set(REQUIRED) | {family, f'{family}.{label}'}
    blocks, name = [[None, []]], None
    for line in text.splitlines(keepends=True):
        mh = TABLE_HEADER.fullmatch(line.rstrip('\r\n'))
        if mh:
            name = '.'.join(p.strip() for p in mh[1].split('.'))
            blocks.append([name, []])
        blocks[-1][1].append(line)
    excerpt = ''.join(''.join(lines) for name, lines in blocks if name is None or name in keep)
    expected = {k: cfg[k] for k in REQUIRED if k in cfg}
    expected[family] = {k: v for k, v in cfg[family].items() if not isinstance(v, dict)}
    expected[family][label] = cfg[family][label]
    if not _same(tomllib.loads(excerpt), expected):
        raise ValueError(f'{where}[{family}.{label}]: could not cut the TOML text of this mode out of '
                         'the file; write every table with its own [header] (no inline tables or '
                         'dotted keys for tables)')
    return excerpt


def _range(x, name, where):
    if not (isinstance(x, list) and len(x) == 2 and x[0] <= x[1]):
        raise ValueError(f'{where}: {name} must be [lo, hi] with lo <= hi, got {x!r}')
    return [float(x[0]), float(x[1])]


def _fit_init(x, fit_range, where):
    """fit_init -> 4 floats [nu0, gamma, A, B]; nan = automatic."""
    if not (isinstance(x, list) and len(x) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)):
        raise ValueError(f'{where}: fit_init must be [nu0, gamma, A, B] (numbers, nan = automatic), got {x!r}')
    x = [float(v) for v in x]
    if np.isfinite(x[0]) and not (fit_range[0] <= x[0] <= fit_range[1]):
        raise ValueError(f'{where}: fit_init nu0 = {x[0]:g} is outside fit_range_nhz {fit_range}')
    if any(np.isfinite(v) and v <= 0 for v in x[1:]):
        raise ValueError(f'{where}: fit_init gamma, A and B must be > 0 (or nan), got {x[1:]}')
    return x


def _fit_tol(x, where):
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x < 1):
        raise ValueError(f'{where}: fit_tol must be a number in (0, 1), got {x!r}')
    return float(x)


def load_config(path):
    path = Path(path).resolve()
    text = path.read_text()
    cfg = tomllib.loads(text)
    where = path.name
    ds = _section(cfg, 'dataset', DATASET_KEYS, where)
    if 'windows' in cfg:
        raise ValueError(f'{where}: [windows] is no longer supported (sliding windows were removed); '
                         'rename it to [time] and keep only time_start and time_end')
    tspan = _section(cfg, 'time', TIME_KEYS, where)
    ext = _section(cfg, 'extraction', EXTRACTION_KEYS, where)

    if ds['vortdiv'] not in ('auto', 'computed', 'stored'):
        raise ValueError(f'{where}[dataset]: vortdiv must be "auto", "computed" or "stored", got {ds["vortdiv"]!r}')
    if ds['vortdiv'] == 'auto':
        ds['vortdiv'] = 'stored' if ds['id'] in LCT_TAGS else 'computed'
    if ds['vortdiv'] == 'stored' and ds['id'] not in LCT_TAGS:
        raise ValueError(f'{where}[dataset]: vortdiv = "stored" exists only for {sorted(LCT_TAGS)}')
    if ds['frame'].lower() != 'carrington':
        raise ValueError(f'{where}: frame {ds["frame"]!r} is not supported; '
                         'read_flowmaps provides Carrington-frame maps only')
    for k in ('output_dir', 'figure_dir'):
        p = Path(ds[k])
        ds[k] = p if p.is_absolute() else path.parent / p
    if ext['svd_fields'] not in PAIRS:
        raise ValueError(f'{where}: svd_fields must be one of {list(PAIRS)}')
    if None not in (tspan['time_start'], tspan['time_end']) and tspan['time_end'] <= tspan['time_start']:
        raise ValueError(f'{where}: time_end must be > time_start')

    modes = []
    for fam, ftab in cfg.items():
        if fam in REQUIRED:
            continue
        fw = f'{where}[{fam}]'
        mtabs = {k: v for k, v in ftab.items() if isinstance(v, dict)}
        fkeys = {k: v for k, v in ftab.items() if not isinstance(v, dict)}
        unknown = set(fkeys) - FAMILY_KEYS
        if unknown:
            raise ValueError(f'{fw}: unknown keys {sorted(unknown)}; allowed {sorted(FAMILY_KEYS)}')
        if 'symmetry' not in fkeys:
            raise ValueError(f'{fw}: missing key symmetry')
        if fkeys['symmetry'] not in SYMMETRIES:
            raise ValueError(f'{fw}: symmetry must be one of {list(SYMMETRIES)}')
        if not mtabs:
            print(f'{fw}: no m-tables (e.g. [{fam}.m1]), skipped')
        for mname, mtab in mtabs.items():
            mw = f'{where}[{fam}.{mname}]'
            mm = MODE_NAME.fullmatch(mname)
            if not (mm and int(mm[1]) > 0):
                raise ValueError(f'{mw}: sub-tables must be named m<m> with m >= 1, optionally '
                                 'followed by lowercase letters for further modes of that m (m4b)')
            for old in ('measurement_range_nhz', 'window_measurement_range_nhz'):
                if old in mtab:
                    raise ValueError(f'{mw}: {old} was removed; the mode frequency is the fitted nu '
                                     '(fit_range_nhz), so delete this key')
            if 'reference_linewidth_nhz' in mtab:
                raise ValueError(f'{mw}: reference_linewidth_nhz was removed; give the SVD filter '
                                 'by hand with filter_range_nhz = [lo, hi] instead')
            unknown = set(mtab) - set(MODE_KEYS) - SHARED_KEYS - OPTIONAL_SHARED
            if unknown:
                raise ValueError(f'{mw}: unknown keys {sorted(unknown)}; '
                                 f'allowed {sorted(set(MODE_KEYS) | SHARED_KEYS | OPTIONAL_SHARED)}')
            sh = {k: mtab.get(k, fkeys.get(k)) for k in SHARED_KEYS}
            missing = sorted(k for k, v in sh.items() if v is None)
            if missing:
                raise ValueError(f'{mw}: {missing} set neither here nor in [{fam}]')
            if sh['component'] not in COMPONENTS:
                raise ValueError(f'{mw}: component must be one of {list(COMPONENTS)}')
            qty, sym = COMPONENTS[sh['component']], SYMMETRIES[fkeys['symmetry']]
            fsym = EVEN_FOR_SYM_PLUS[qty] if sym == '+' else FLIP[EVEN_FOR_SYM_PLUS[qty]]
            if 'fit_range_nhz' not in mtab:
                raise ValueError(f'{mw}: missing key fit_range_nhz')
            fr = mtab.get('filter_range_nhz')
            svd_fields = mtab.get('svd_fields', fkeys.get('svd_fields', ext['svd_fields']))
            if svd_fields not in PAIRS:
                raise ValueError(f'{mw}: svd_fields must be one of {list(PAIRS)}')
            nr = mtab.get('normalize_range_nhz', fkeys.get('normalize_range_nhz', ext['normalize_range_nhz']))
            nsm = mtab.get('fit_smooth_nbins', fkeys.get('fit_smooth_nbins', ext['fit_smooth_nbins']))
            if not (isinstance(nsm, int) and not isinstance(nsm, bool) and nsm >= 1 and nsm % 2 == 1):
                raise ValueError(f'{mw}: fit_smooth_nbins must be an odd integer >= 1, got {nsm!r}')
            modes.append(dict(
                family=fam, m=int(mm[1]), label=mname, name=f'{fam}.{mname}',
                qty=qty, fsym=fsym, symmetry=fkeys['symmetry'],
                component=sh['component'], svd_fields=svd_fields,
                band=_range(sh['latitude_band_deg'], 'latitude_band_deg', mw),
                svd_lat=_range(sh['svd_latitude_range_deg'], 'svd_latitude_range_deg', mw),
                fit_range=_range(mtab['fit_range_nhz'], 'fit_range_nhz', mw),
                filter_range=None if fr is None else _range(fr, 'filter_range_nhz', mw),
                norm_range=None if nr is None else _range(nr, 'normalize_range_nhz', mw),
                fit_smooth=nsm,
                fit_init=_fit_init(mtab.get('fit_init', ext['fit_init']), mtab['fit_range_nhz'], mw),
                fit_tol=_fit_tol(mtab.get('fit_tol', ext['fit_tol']), mw),
                text=mode_toml_text(text, cfg, fam, mname, where)))
    if not modes:
        raise ValueError(f'{where}: no modes to extract')
    return dict(dataset=ds, time=tspan, extraction=ext, modes=modes, text=text)


def _elapsed(t_start):
    """Seconds since t_start, as '12.3 s' or '4 min 05 s'."""
    dt = time.perf_counter() - t_start
    return f'{dt:.1f} s' if dt < 60 else f'{int(dt // 60)} min {dt % 60:04.1f} s'


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def span_label(tspan):
    a, b = tspan['time_start'], tspan['time_end']
    return f'{"start" if a is None else f"{a:.2f}"}-{"end" if b is None else f"{b:.2f}"}'


# --------------------------------------------------------------------------
#   mode symmetry (same rules as single_mode_extraction.py)
# --------------------------------------------------------------------------
def symmetry(mode, symmetrize):
    """u_theta/vorticity even (or u_phi/divergence odd) <=> equatorially symmetric mode (sym '+')."""
    sym = '+' if mode['fsym'] == EVEN_FOR_SYM_PLUS[mode['qty']] else '-'
    if symmetrize:
        return sym, FLIP[sym], sym, mode['fsym']     # sym, sym_p, sym_t, parity of the target spectrum
    return sym, 'none', 'none', 'none'


def p_label(key, s):
    return f'$P_{{{TEX[key]}}}^{s}$' if s != 'none' else f'$P_{{{TEX[key]}}}$'


# --------------------------------------------------------------------------
#   data
# --------------------------------------------------------------------------
def load_data(ds, ext, tspan):
    """Flow maps of the time span [time_start, time_end), with vorticity and divergence."""
    up, ut, lat, lon, r_grid, t, dtt = read_flowmaps(ds['id'])
    t0 = -np.inf if tspan['time_start'] is None else tspan['time_start']
    t1 = np.inf if tspan['time_end'] is None else tspan['time_end']
    sel = (t >= t0) & (t < t1)
    if sel.sum() < 2:
        raise ValueError(f'no maps in the time span {span_label(tspan)} (data: {t[0]:.2f}-{t[-1]:.2f})')
    dt_yr = dtt / (365.25 * 86400)
    if (np.isfinite(t0) and t[sel][0] - t0 > dt_yr) or (np.isfinite(t1) and t1 - t[sel][-1] > dt_yr):
        print(f'NOTE: the data cover only {t[sel][0]:.2f}-{t[sel][-1]:.2f} of the time span {span_label(tspan)}')
    di = ds['depth_index']
    r_sel = float(r_grid[di])
    up, ut, t = up[sel, di][:, None], ut[sel, di][:, None], t[sel]
    lat_in = lat
    up = expand_grid_all_lats(up, lat)[0]
    ut, lat, colat = expand_grid_all_lats(ut, lat)
    nlat, nlon = up.shape[2:]
    # latitudes with data in the time span; rows without data are left out of every average and of the SVD
    lat_data = np.zeros(nlat, bool)
    lat_data[trim_empty_lats(up, 0)] = True
    if ds['vortdiv'] == 'stored':
        uv, ud, lmmax = read_stored_vortdiv(ds['id'], sel)
        uv = expand_grid_all_lats(uv, lat_in)[0]
        ud = expand_grid_all_lats(ud, lat_in)[0]
        print(f'stored vorticity and divergence (lmmax = {lmmax}; [extraction] lmmax is not used)')
    else:
        lmmax = min(ext['lmmax'], (nlat - 1) // 2, (nlon - 1) // 2)
        if lmmax < ext['lmmax']:
            print(f'lmmax {ext["lmmax"]} -> {lmmax} (limited by the {nlat}x{nlon} grid)')
        uv, ud = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
    print(f'{ds["id"]}: r = {r_sel:.5f}, time span {t[0]:.2f}-{t[-1]:.2f} ({len(t)} maps), {nlat}x{nlon} grid')
    return dict(fields={'up': up, 'ut': ut, 'uv': uv, 'ud': ud}, lat=lat, lat_data=lat_data, lon=lon, t=t,
                dtt=dtt, r=r_sel, lmmax=lmmax, time_span=(t0, t1))


def critical_latitude_tables(r_sel):
    hdus = fits.open(GLOBAL_HS_FITS)
    om = np.nanmean(hdus['rot_nHz'].data, axis=0)   # [r, lat], one hemisphere, nHz
    lat_mesh = hdus['latitude'].data['lat']
    r_dr = hdus['rmesh'].data['r']
    return om[np.argmin(np.abs(r_dr - r_sel))], om[np.argmin(np.abs(r_dr - 1))], lat_mesh


def series_power(data, key, par, ac_type):
    """Power |f|^2 of the time span at every latitude and m <= lmmax, shape (nt, nlat, lmmax + 1).

    Cached in data['power_cache'] by (field, parity), so modes with the same parity share it.
    """
    cache = data.setdefault('power_cache', {})
    if (key, par, ac_type) not in cache:
        f = calculate_fft_custom_window(data['fields'][key], par, ac_type)
        nt, nlon = len(data['t']), len(data['lon'])
        u_factor = 2e-9 * data['dtt'] / (nt * nlon * nlon)
        cache[(key, par, ac_type)] = abs(f[:, 0, :, :data['lmmax'] + 1]) ** 2 * u_factor
        del f
    return cache[(key, par, ac_type)]


def _warn_narrow(gamma, nbins, df):
    """Log a warning if a fit on a smoothed spectrum gave gamma narrower than the boxcar."""
    if nbins > 1 and gamma < nbins * df:
        print(f'    WARNING: gamma is narrower than the boxcar ({nbins * df:.1f} nHz) and poorly '
              'constrained by the smoothed spectrum: lower fit_smooth_nbins')


def fit_lorentzian(freq, p, fit_range, nbins=1, init=None, ftol=1e-14):
    """MLE Lorentzian in fit_range -> nu, gamma, A, B, sigma_nu, (sigma_gamma_dn, sigma_gamma_up).

    Same likelihood as pipeline_v2.fit_MLE_params, but gamma is bounded below by GAMMA_MIN_BINS
    frequency bins (L-BFGS-B) and the starting nu is the maximum of the spectrum smoothed over
    START_SMOOTH_BINS bins, so that a one-bin spike neither starts nor captures the fit.
    The errors come from the L-BFGS-B inverse-Hessian approximation.
    With nbins > 1 the spectrum is first smoothed by a running mean over nbins bins (padded by
    (nbins-1)/2 bins beyond fit_range, so without edge effects) and the model is the Lorentzian
    smoothed the same way (pipeline_v2.compute_lorentz_boxcar_ln). The smoothed bins are
    correlated, so the Hessian errors are too small and are returned as NaN: use the MC errors.
    init: [nu0, gamma, A, B] (linear) replacing the automatic starting values where finite; a
    gamma below the lower bound is raised to it. ftol: tolerance of L-BFGS-B (gtol = 1e-10).
    """
    idx = boxcar_fit_grid(freq, fit_range, nbins)
    h = (nbins - 1) // 2
    nu = freq[idx][h:len(idx) - h]
    pw = boxcar_mean(p[idx], nbins)
    df = np.abs(np.diff(nu)).min()
    p_smooth = np.convolve(pw, np.ones(START_SMOOTH_BINS) / START_SMOOTH_BINS, mode='same')
    B = np.median(pw)
    start = [nu[np.argmax(p_smooth)], np.log(20), np.log(max(p_smooth.max() - B, 1e-3 * B)), np.log(B)]
    if init is not None:
        for k, v in enumerate(init):
            if np.isfinite(v):
                start[k] = v if k == 0 else np.log(v)
        if np.isfinite(init[1]) and init[1] < GAMMA_MIN_BINS * df:
            print(f'  NOTE: fit_init gamma = {init[1]:g} nHz raised to the lower bound '
                  f'{GAMMA_MIN_BINS * df:.2f} nHz ({GAMMA_MIN_BINS} bins)')
            start[1] = np.log(GAMMA_MIN_BINS * df)
    bounds = [(None, None), (np.log(GAMMA_MIN_BINS * df), None), (None, None), (None, None)]
    res = minimize(compute_MLE_boxcar_ln, start, args=(nu, pw, nbins, df), method='L-BFGS-B',
                   bounds=bounds, options=dict(ftol=ftol, gtol=1e-10, maxiter=10000))
    nu0, (gamma, A, B) = res.x[0], np.exp(res.x[1:])
    if nbins > 1:
        return nu0, gamma, A, B, np.nan, (np.nan, np.nan)
    err = np.sqrt(np.abs(np.diag(res.hess_inv.todense())))
    s_gamma = (gamma * (1 - np.exp(-err[1])), gamma * (np.exp(err[1]) - 1))
    return nu0, gamma, A, B, err[0], s_gamma


# --------------------------------------------------------------------------
#   one mode
# --------------------------------------------------------------------------
def run_mode(mode, cfg, data, out_root, fig_dir, check_only, commit):
    ds, tspan, ext = cfg['dataset'], cfg['time'], cfg['extraction']
    m, fam, label = mode['m'], mode['family'], mode['label']
    lat, lon, t, dtt, fields = data['lat'], data['lon'], data['t'], data['dtt'], data['fields']
    t_mode = t_step = time.perf_counter()
    if m > data['lmmax']:
        raise ValueError(f'{mode["name"]}: m = {m} > lmmax = {data["lmmax"]}')

    sym, sym_p, sym_t, fsym_used = symmetry(mode, ext['symmetrize'])
    parity = {'up': sym_p, 'ud': sym_p, 'ut': sym_t, 'uv': sym_t}
    a_key, b_key = PAIRS[mode['svd_fields']]
    other_keys = PAIRS['vortdiv' if mode['svd_fields'] == 'vel' else 'vel']
    qty_key = QTY_KEY[mode['qty']]
    tag = f'{ds["id"]}_{fam}_{label}'
    print(f'\n=== {mode["name"]}: m={m}, target {p_label(qty_key, fsym_used)}, mode symmetry {sym}; '
          f'SVD on {a_key} [{sym_p}], {b_key} [{sym_t}]')

    lat_data = data['lat_data']
    lat_band = (lat >= mode['band'][0]) & (lat <= mode['band'][1])
    if not lat_band.any():
        raise ValueError(f'{mode["name"]}: latitude_band_deg {mode["band"]} contains no grid latitude; '
                         f'grid: {np.unique(lat).tolist()}')
    lat_band = data_mask(lat_band, lat, lat_data, f'{mode["name"]}: latitude_band_deg')
    lat_svd = gen_lat_mask(lat, 'range', lat_lims=mode['svd_lat'])
    if not lat_svd.any():
        raise ValueError(f'{mode["name"]}: svd_latitude_range_deg contains no grid latitude')
    lat_svd = data_mask(lat_svd, lat, lat_data, f'{mode["name"]}: svd_latitude_range_deg')
    print(f'1D spectrum averaged over latitudes {lat[lat_band].tolist()}')
    band_lats = lat[lat_band]
    band_txt = (f'averaged over latitudes {band_lats.min():g}° to {band_lats.max():g}° '
                f'({lat_band.sum()} grid latitudes)')

    # ---- spectra and fits of the time span: target, other velocity component, remaining fields
    alt_key = ALT_VEL[qty_key]
    alt_par = parity[alt_key]
    nt = len(t)
    ta, tb = t[0], t[-1]
    freq = calculate_frequency(nt, dtt)
    P_tgt = series_power(data, qty_key, fsym_used, ext['ac_type'])[:, :, m]       # (nt, nlat)
    P_alt = series_power(data, alt_key, alt_par, ext['ac_type'])[:, :, m]
    p, p_alt = P_tgt[:, lat_band].mean(-1), P_alt[:, lat_band].mean(-1)
    nsm, dfreq = mode['fit_smooth'], abs(freq[1] - freq[0])
    if np.isfinite(mode['fit_init']).any() or mode['fit_tol'] != EXTRACTION_KEYS['fit_tol']:
        print(f'fit_init [nu0, gamma, A, B] = {mode["fit_init"]} (nan = automatic), fit_tol = {mode["fit_tol"]:g}')
    if nsm > 1:
        print(f'fits on the spectra smoothed over {nsm} bins ({nsm * dfreq:.1f} nHz); errors from the MC only')
    try:
        nu0, gamma, A, B, s_nu, s_gamma = fit_lorentzian(freq, p, mode['fit_range'], nsm,
                                                         init=mode['fit_init'], ftol=mode['fit_tol'])
    except Exception as e:
        raise RuntimeError(f'{mode["name"]}: Lorentzian fit failed; change fit_range_nhz') from e
    if ext['n_mc_fit'] > 0:   # each realisation (smoothed if nsm > 1) refitted like the data
        _, _, e_dn, e_up = estimate_errors_mc_boxcar(
            freq[boxcar_fit_grid(freq, mode['fit_range'], nsm)], nsm, nu0, gamma, A, B,
            n_mc=ext['n_mc_fit'], seed=0, dof=7, gamma_min=GAMMA_MIN_BINS * dfreq, ftol=mode['fit_tol'])
        nu_err, gamma_err = np.array([e_dn[0], e_up[0]]), np.array([e_dn[1], e_up[1]])
    else:
        nu_err = gamma_err = np.array([np.nan, np.nan])
    try:    # for comparison only: a failure here is not fatal
        nu_alt, gamma_alt, A_alt, B_alt, _, _ = fit_lorentzian(freq, p_alt, mode['fit_range'], nsm, ftol=mode['fit_tol'])
    except Exception as e:
        print(f'  WARNING: fit of {p_label(alt_key, alt_par)} failed ({e})')
        nu_alt = gamma_alt = A_alt = B_alt = np.nan
    # the remaining two fields (vorticity/divergence for a velocity target), for the figure only
    extra = []
    for key in [k for k in ('up', 'ut', 'uv', 'ud') if k not in (qty_key, alt_key)]:
        P_x = series_power(data, key, parity[key], ext['ac_type'])[:, :, m]
        p_x = P_x[:, lat_band].mean(-1)
        try:
            fit_x = fit_lorentzian(freq, p_x, mode['fit_range'], nsm, ftol=mode['fit_tol'])[:4]
        except Exception as e:
            print(f'  WARNING: fit of {p_label(key, parity[key])} failed ({e})')
            fit_x = (np.nan,) * 4
        extra.append(dict(key=key, par=parity[key], P=P_x, p=p_x, fit=fit_x, role='figure only'))

    filter_from_toml = mode['filter_range'] is not None
    if filter_from_toml:
        filt = list(mode['filter_range'])
    else:
        halfw = ext['filter_halfwidth_linewidths'] * gamma
        filt = [nu0 - halfw, nu0 + halfw]
    filt_idx = freq_filter(freq, filt)
    nu_max = freq[filt_idx][np.argmax(p[filt_idx])] if filt_idx.any() else np.nan
    nu_mode = nu_max if filter_from_toml else nu0     # frequency used for the critical latitude
    print(f'fit ({ta:.2f}-{tb:.2f}, {nt} maps): nu = {nu0:.2f} nHz, gamma = {gamma:.2f} nHz, '
          f'A = {A:.3g}, B = {B:.3g}')
    if ext['n_mc_fit'] > 0:
        print(f'  MC errors ({ext["n_mc_fit"]} realisations): nu = {nu0:.2f} -{nu_err[0]:.2f} +{nu_err[1]:.2f} nHz, '
              f'gamma = {gamma:.2f} -{gamma_err[0]:.2f} +{gamma_err[1]:.2f} nHz')
    _warn_narrow(gamma, nsm, dfreq)
    print(f'  filter [{filt[0]:.1f}, {filt[1]:.1f}] nHz '
          + ('(from the TOML)' if filter_from_toml else
             f'(nu +- {ext["filter_halfwidth_linewidths"]:g} gamma)') + f', {filt_idx.sum()} bins'
          + (f', nu_max = {nu_max:.2f} nHz' if filter_from_toml else ''))
    print(f'  other component {alt_key} [{alt_par}]: nu = {nu_alt:.2f} nHz, gamma = {gamma_alt:.2f} nHz, '
          f'A = {A_alt:.3g}, B = {B_alt:.3g}')
    _warn_narrow(gamma_alt, nsm, dfreq)
    for c in extra:
        print(f'  {c["key"]} [{c["par"]}] (figure only): nu = {c["fit"][0]:.2f} nHz, gamma = {c["fit"][1]:.2f} nHz')
        _warn_narrow(c['fit'][1], nsm, dfreq)
    lo, hi = mode['fit_range']
    if not (lo + gamma <= nu0 <= hi - gamma):
        print(f'  WARNING: the fitted nu lies within one linewidth of the edge of fit_range_nhz [{lo:g}, {hi:g}]; '
              'it may be fitting a neighbour or the background slope')
    if nsm > 1 and ext['n_mc_fit'] == 0:
        print('  WARNING: fit_smooth_nbins > 1 and n_mc_fit = 0: the fit has no errors')
    if gamma <= GAMMA_MIN_BINS * dfreq * 1.01:
        print(f'  WARNING: gamma is at its lower bound ({GAMMA_MIN_BINS} frequency bins); '
              'the fit is probably on a narrow spike, not the mode: change fit_range_nhz or set filter_range_nhz')
    if filter_from_toml and not (filt[0] <= nu0 <= filt[1]):
        print(f'  WARNING: the fitted nu0 lies outside filter_range_nhz {filt} (nu_max is used)')
    print(f'  [time] spectra and fits: {_elapsed(t_step)}')
    t_step = time.perf_counter()

    # ---- figure
    comps = [dict(key=qty_key, par=fsym_used, P=P_tgt, p=p, fit=(nu0, gamma, A, B), role='target',
                  err=(nu_err, gamma_err) if ext['n_mc_fit'] > 0 else None),
             dict(key=alt_key, par=alt_par, P=P_alt, p=p_alt, fit=(nu_alt, gamma_alt, A_alt, B_alt),
                  role='other component')]
    plot_spectra(freq, comps + extra, mode, lat, lat_band, filt, nu_max if filter_from_toml else None,
                 f'{tag}, r = {data["r"]:.4f}, {ta:.2f}-{tb:.2f}, m = {m}\n{band_txt}',
                 f'{fig_dir}/{tag}_spectra.png')
    print(f'  [time] figure: {_elapsed(t_step)}')
    t_step = time.perf_counter()
    if filt_idx.sum() == 0:
        print('  WARNING: no frequency bin inside the filter, extraction skipped')
        print(f'  [time] {mode["name"]} total: {_elapsed(t_mode)}')
        return
    if check_only:
        print(f'  [time] {mode["name"]} total: {_elapsed(t_mode)}')
        return

    fA = calculate_fft_custom_window(fields[a_key], parity[a_key], ext['ac_type'])
    fB = calculate_fft_custom_window(fields[b_key], parity[b_key], ext['ac_type'])
    # SVD on the pair, other pair projected onto the same time dependence
    # the SVD pair is concatenated along latitude
    td, s = find_time_dependence(concatenate_fourier_transforms([fA, fB]), filt_idx, np.tile(lat_svd, 2), m, 0)
    ef, ef_arr = {}, {}
    ef[a_key], ef_arr[a_key] = project_time_dependence(fA, filt_idx, td, m)
    ef[b_key], ef_arr[b_key] = project_time_dependence(fB, filt_idx, td, m)
    del fA, fB
    for key in other_keys:
        f_key = calculate_fft_custom_window(fields[key], parity[key], ext['ac_type'])
        ef[key], ef_arr[key] = project_time_dependence(f_key, filt_idx, td, m)
        del f_key
    for key in ef:                 # eigenfunctions on the full grid, NaN where there is no data
        ef[key][..., ~lat_data] = np.nan
        ef_arr[key][..., ~lat_data] = np.nan
    print(f'  [time] SVD and projections: {_elapsed(t_step)}')
    t_step = time.perf_counter()

    smoothed = {**smooth(ef, 'up', 'ut', 'rs', lat, lon, m, sym_p, ext),
                **smooth(ef, 'ud', 'uv', 'dz', lat, lon, m, sym_p, ext)}
    om_r, om_surf, lat_mesh = critical_latitude_tables(data['r'])
    rot = ds['carrington_rotation_nhz']
    crit_lat = lat_mesh[np.argmin(np.abs(m * (om_r - rot) - nu_mode))]
    crit_lat_surf = lat_mesh[np.argmin(np.abs(m * (om_surf - rot) - nu_mode))]
    print(f'  [time] Legendre smoothing ({ext["n_samples"]} MC samples): {_elapsed(t_step)}')

    # target spectra binned to about BIN_TARGET_NHZ (raw, not the fit's boxcar smoothing)
    nb_bin = max(1, int(round(BIN_TARGET_NHZ / dfreq)))
    binned_freq, binned_1d = bin_spectrum(freq, p, nb_bin)

    fname = f'{out_root}/{tag}_t{ta:.2f}-{tb:.2f}.npz'
    np.savez(fname,
        # settings / provenance
        config_toml=mode['text'], git_commit=commit, dataset=ds['id'], r=data['r'], frame=ds['frame'],
        vortdiv_source=ds['vortdiv'],
        family=fam, m=m, label=label, mode_name=mode['name'], component=mode['component'], mode_symmetry=mode['symmetry'],
        svd_fields=mode['svd_fields'], symmetrize=ext['symmetrize'], ac_type=ext['ac_type'],
        y_1d=p_label(qty_key, fsym_used),
        lat=lat, lon=lon, colat_rad=np.deg2rad(90 - lat),
        lat_data=lat_data, lat_band=lat_band, lat_svd=lat_svd,
        lat_band_range=mode['band'], lat_svd_range=mode['svd_lat'],
        l_cutoff=ext['l_cutoff'], lmmax=data['lmmax'],
        # time span: spectrum, fit and frequency
        time_span=data['time_span'], t=t, t_range=(ta, tb),
        freq=freq, **{f'spec_{c["key"]}': c['p'] for c in comps + extra},
        binned_freq=binned_freq, binned_spectrum_1d=binned_1d,
        binned_nbins=nb_bin,
        freq_filt=filt, freq_bins=filt_idx, filter_from_toml=filter_from_toml, nu_max=nu_max,
        crit_lat=crit_lat, crit_lat_surf=crit_lat_surf,
        nu0=nu0, gamma=gamma, A=A, B=B, fit_range=mode['fit_range'], fit_smooth_nbins=nsm,
        fit_init=np.array(mode['fit_init']), fit_tol=mode['fit_tol'],
        sigma_nu0=s_nu, sigma_gamma=s_gamma, nu_err=nu_err, gamma_err=gamma_err,
        # raw eigenfunctions
        rs=cross(ef['up'][0], ef['ut'][0]), dz=cross(ef['ud'][0], ef['uv'][0]), time_dep=td, s=s,
        **{f'{k}_ef': ef[k] for k in ef}, **{f'ef{k[1]}_arr': ef_arr[k] for k in ef_arr},
        # smoothed eigenfunctions
        **smoothed)
    print(f'  -> {fname}')
    print(f'  [time] {mode["name"]} total: {_elapsed(t_mode)}')


def data_mask(requested, lat, lat_data, what):
    """requested & lat_data; report the requested latitudes without data, fail if none is left."""
    dropped = lat[requested & ~lat_data]
    if dropped.size:
        print(f'{what}: latitudes without data left out: {dropped.tolist()}')
    if not (requested & lat_data).any():
        raise ValueError(f'{what}: no latitude with data; data cover '
                         f'{lat[lat_data].min():g} to {lat[lat_data].max():g} deg')
    return requested & lat_data


def cross(a_e, b_e):
    """<a b> averaged over longitude, = Re(a)Re(b)/2 + Im(a)Im(b)/2."""
    return 0.5 * (a_e.real * b_e.real + a_e.imag * b_e.imag)


def smooth(ef, a, b, prod, lat, lon, m, sym_p, ext):
    """Legendre smoothing of (ef[a], ef[b]), NaN beyond lat_valid_deg (as single_mode_extraction.py)."""
    lat_val = abs(lat) <= ext['lat_valid_deg']
    (a_s, b_s, a_er, a_ei, b_er, b_ei, rs_s, rs_e,
     l_arr, fl_a, fl_b, fl_rs, mask) = project_onto_legendre_rs(
        ef[a][0], ef[b][0], lat, symmetryuphi=sym_p, num_samples=ext['n_samples'], l_cutoff=ext['l_cutoff'])
    a_s, b_s = a_s[None], b_s[None]
    for x in (a_s, b_s):
        x[:, ~lat_val] = np.nan
    for x in (rs_s, a_er, a_ei, b_er, b_ei, rs_e):
        x[~lat_val] = np.nan
    a_2d, b_2d = get_eigenfunction_2d(a_s, m, lon), get_eigenfunction_2d(b_s, m, lon)
    return {f'{a}_sm': a_s, f'{b}_sm': b_s, f'{a}_sm2d': a_2d, f'{b}_sm2d': b_2d,
            f'{a}_err_r': a_er, f'{a}_err_i': a_ei, f'{b}_err_r': b_er, f'{b}_err_i': b_ei,
            f'{prod}_sm': rs_s, f'{prod}_sm2d': a_2d * b_2d, f'{prod}_err': rs_e,
            'l_arr': l_arr, f'fl_{a}': fl_a, f'fl_{b}': fl_b, f'fl_{prod}': fl_rs, 'mask': mask}


# --------------------------------------------------------------------------
#   figures
# --------------------------------------------------------------------------
def _xlim(mode, filt=None, frac=0.15):
    """Frequency limits: fit range (and the SVD filter), plus frac of the width on each side."""
    rngs = [mode['fit_range']] + ([filt] if filt is not None else [])
    lo, hi = min(r[0] for r in rngs), max(r[1] for r in rngs)
    pad = frac * (hi - lo)
    return lo - pad, hi + pad


def _band_edges(lat, lat_band):
    """Edges of the averaging band, half a grid step outside the outermost grid latitudes."""
    bl = lat[lat_band]
    step = np.min(np.diff(np.unique(lat)))
    return bl.min() - step / 2, bl.max() + step / 2


@matplotlib.rc_context({'font.size': 13})   # large figure; scoped, so an IPython session keeps its settings
def plot_spectra(freq, comps, mode, lat, lat_band, filt, nu_max, title, fname):
    """One column per field (target, other velocity component, then the remaining two fields).
    Top: 1D spectra of the time span with the fits; middle: latitude-frequency power at this m;
    bottom: the same power divided at each latitude by its median in the normalisation band
    (normalize_range_nhz, else the plotted window minus the fit range and the filter; the window
    is widened so that each side is at least NORM_SIDE_NHZ wide).
    nu_max (hand-set filter only, else None) is marked in the target panel."""
    fs = np.fft.fftshift(freq)
    nsm, dfreq = mode['fit_smooth'], abs(freq[1] - freq[0])
    xlim = _xlim(mode, filt, frac=0.2)
    if mode['norm_range'] is not None:
        norm_bands = [mode['norm_range']]
    else:   # the two sides of the window outside fit range + filter, each >= NORM_SIDE_NHZ wide
        lo, hi = min(mode['fit_range'][0], filt[0]), max(mode['fit_range'][1], filt[1])
        xlim = (min(xlim[0], lo - NORM_SIDE_NHZ), max(xlim[1], hi + NORM_SIDE_NHZ))
        norm_bands = [[xlim[0], lo], [hi, xlim[1]]]
    inx = (fs >= xlim[0]) & (fs <= xlim[1])
    blo, bhi = _band_edges(lat, lat_band)
    in_norm = np.zeros(fs.shape, bool)
    for a, b in norm_bands:
        in_norm |= (fs >= a) & (fs <= b)
    print(f'  normalisation band {" + ".join(f"[{a:.1f}, {b:.1f}]" for a, b in norm_bands)} nHz, '
          f'{in_norm.sum()} bins' + ('' if mode['norm_range'] is not None else ' (default)'))
    if in_norm.sum() < 20:
        print('  WARNING: fewer than 20 bins for the normalisation median; '
              'it is noisy: set normalize_range_nhz')
    # fixed grid: a colorbar column after each panel column, so top and bottom panels have the same width
    nc = len(comps)
    cols = [3 * j for j in range(nc)]                      # panel columns; colorbar at col + 1, gap at col + 2
    fig = plt.figure(figsize=(6 * nc, 11))
    gs = fig.add_gridspec(3, 3 * nc - 1, width_ratios=[1, 0.035, 0.42] * (nc - 1) + [1, 0.035],
                          height_ratios=[1, 1.3, 1.3], left=0.035 * 2 / nc + 0.015, right=0.97 - 0.03 * 2 / nc,
                          bottom=0.05, top=0.9, wspace=0.05, hspace=0.3)
    axs = np.empty((3, nc), dtype=object)
    for j, col in enumerate(cols):
        axs[0, j] = fig.add_subplot(gs[0, col])
        axs[1, j] = fig.add_subplot(gs[1, col], sharex=axs[0, j])
        axs[2, j] = fig.add_subplot(gs[2, col], sharex=axs[0, j])
    for j, c in enumerate(comps):
        ax = axs[0, j]
        ps = np.fft.fftshift(c['p'])
        nu, gamma, A, B = c['fit']
        ax.axvspan(*mode['fit_range'], color='0.92', zorder=0, label='fit range')
        for k, (a, b) in enumerate(norm_bands):
            ax.axvspan(a, b, color='C2', alpha=0.15, zorder=0, label='normalisation band' if k == 0 else None)
        for x in filt:
            ax.axvline(x, c='C1', lw=1)
        ax.plot(fs[inx], ps[inx], c='0.3', lw=1)
        if nsm > 1:
            ax.plot(fs[inx], np.convolve(ps, np.ones(nsm) / nsm, mode='same')[inx], c='C0', lw=1.2,
                    label=f'smoothed, {nsm} bins (fitted)')
        if np.isfinite(nu):
            ff = np.linspace(*mode['fit_range'], 1000)
            pars = (nu, np.log(gamma), np.log(A), np.log(B))
            model = compute_lorentz_boxcar_ln(ff, *pars, nsm, dfreq) if nsm > 1 else compute_lorentz_ln(ff, *pars)
            if c.get('err') is not None:   # MC errors (target only)
                (n_dn, n_up), (g_dn, g_up) = c['err']
                lab = (fr'fit: $\nu_0$ = ${nu:.1f}_{{-{n_dn:.1f}}}^{{+{n_up:.1f}}}$, '
                       fr'$\Gamma$ = ${gamma:.1f}_{{-{g_dn:.1f}}}^{{+{g_up:.1f}}}$ nHz' + f'\nA = {A:.2g}, B = {B:.2g}')
            else:
                lab = fr'fit: [$\nu_0$, $\Gamma$, A, B] = [{nu:.1f}, {gamma:.1f}, {A:.2g}, {B:.2g}]'
            ax.plot(ff, model, c='C3', label=lab)
            ax.axvline(nu, c='C3', ls='--', lw=1)
        if j == 0 and nu_max is not None and np.isfinite(nu_max):
            ax.axvline(nu_max, c='C1', ls='--', lw=1.2,
                       label=fr'$\nu_\mathrm{{max}}$ = {nu_max:.1f} nHz (peak in the filter)')
        ax.set_ylim(0, 1.1 * np.nanmax(ps[inx]))
        ax.set_ylabel(f'{p_label(c["key"], c["par"])}')
        ax.set_title(f'{p_label(c["key"], c["par"])} ({c["role"]})', fontsize=13)
        ax.set_xlabel('frequency [nHz]')
        ax.legend(fontsize=9, loc='upper left')

        ax = axs[1, j]
        P = np.fft.fftshift(c['P'], axes=0)[inx]
        vmax = np.nanpercentile(P[:, np.abs(lat) <= VMAX_LAT], 99.5)   # polar noise would set the scale
        im = ax.pcolormesh(fs[inx], lat, P.T, shading='nearest', cmap='Greys', vmin=0, vmax=vmax,
                           rasterized=True)
        for y in (blo, bhi):
            ax.axhline(y, c='C0', ls='--', lw=1)
        for x in filt:
            ax.axvline(x, c='C1', lw=1.2)
        ax.set_ylim(-90, 90)
        ax.set_ylabel('latitude [deg]')
        ax.set_xlabel('frequency [nHz]')
        fig.colorbar(im, cax=fig.add_subplot(gs[1, cols[j] + 1]), label=p_label(c['key'], c['par']))

        ax = axs[2, j]
        Ps = np.fft.fftshift(c['P'], axes=0)
        med = np.nanmedian(Ps[in_norm], axis=0)                      # (nlat,)
        with np.errstate(divide='ignore', invalid='ignore'):
            Pn = Ps[inx] / np.where(med > 0, med, np.nan)
        im = ax.pcolormesh(fs[inx], lat, Pn.T, shading='nearest', cmap='Greys', vmin=0, vmax=NORM_VMAX,
                           rasterized=True)
        for y in (blo, bhi):
            ax.axhline(y, c='C0', ls='--', lw=1)
        for x in filt:
            ax.axvline(x, c='C1', lw=1.2)
        ax.set_ylim(-90, 90)
        ax.set_ylabel('latitude [deg]')
        ax.set_xlabel('frequency [nHz]')
        fig.colorbar(im, cax=fig.add_subplot(gs[2, cols[j] + 1]), extend='max',
                     label=p_label(c['key'], c['par']) + ' / median in band')
    for ax in axs[0]:
        ax.set_xlim(xlim)
    fig.suptitle(title + '\norange = SVD filter, blue dashed = averaging latitudes; darker = more power; '
                 'bottom row: power / its median at each latitude in the green band',
                 fontsize=12)
    for ax in axs.flat:
        ax.minorticks_on()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'  figure -> {fname}')


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('config', help='TOML file')
    ap.add_argument('--only', nargs='+', metavar='FAMILY[.mM]',
                    help='modes (highlat_sym.m1) or whole families (critlat_sym) to run '
                         '(default: all in the TOML)')
    ap.add_argument('--check', action='store_true',
                    help='spectra, fits, frequencies and the figure only; no extraction')
    ap.add_argument('--warnings', action='store_true',
                    help='show numpy RuntimeWarnings (expected at the poles and NaN-padded rows; hidden by default)')
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    modes = cfg['modes']
    if args.only:
        names = {md['name'] for md in modes}
        families = {md['family'] for md in modes}
        bad = set(args.only) - names - families
        if bad:
            ap.error(f'--only: {sorted(bad)} not in the TOML; available families '
                     f'{sorted(families)} and modes {sorted(names)}')
        keep = set(args.only)
        modes = [md for md in modes if md['name'] in keep or md['family'] in keep]

    matplotlib.use('Agg')
    ds, ext = cfg['dataset'], cfg['extraction']
    print(f'modes: {[md["name"] for md in modes]}; time span: {span_label(cfg["time"])}')
    with warnings.catch_warnings():   # scoped: the filter does not outlive the run (%run in IPython)
        if not args.warnings:
            warnings.simplefilter('ignore', RuntimeWarning)
        t_run = time.perf_counter()
        data = load_data(ds, ext, cfg['time'])
        print(f'[time] loading the flow maps, vorticity and divergence: {_elapsed(t_run)}')
        sym_tag = '' if ext['symmetrize'] else '_unsym'
        fig_dir = ensure_dir(str(ds['figure_dir']))
        commit = git_commit()
        for mode in modes:
            if mode['m'] > data['lmmax']:
                print(f'\nWARNING: {mode["name"]} skipped: m = {mode["m"]} > lmmax = {data["lmmax"]}')
                continue
            out_root = f'{ds["output_dir"]}/{ds["id"]}_r{data["r"]:.5f}_{mode["svd_fields"]}{sym_tag}'
            if not args.check:
                ensure_dir(out_root)
            run_mode(mode, cfg, data, out_root, fig_dir, args.check, commit)
    print(f'\n[time] all {len(modes)} mode(s): {_elapsed(t_run)}')


if __name__ == '__main__':
    main()
