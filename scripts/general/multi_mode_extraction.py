"""
Extract and smooth the eigenfunctions of many modes in one time span, with all
settings read from a TOML file.

    python scripts/general/multi_mode_extraction.py config.toml
    python scripts/general/multi_mode_extraction.py config.toml --check            # spectra and frequencies only
    python scripts/general/multi_mode_extraction.py config.toml --only highlat_sym.m1  # one mode
    python scripts/general/multi_mode_extraction.py config.toml --only critlat_sym rossby.m3  # a family and a mode

The extraction itself is the one of `single_mode_extraction.py` (SVD time
dependence of a field pair, projection of u_phi, u_theta, divergence and
vorticity onto it, Legendre smoothing). What the TOML adds is the choice of
modes and of the time span [time_start, time_end]. For every mode:

1. Reference fit. A Lorentzian is fitted to the 1D target spectrum of the
   whole time series in `fit_range_nhz` -> nu_ref, gamma_ref (FWHM), A, B.
2. The 1D target spectrum of the time span is computed and the mode frequency
   is measured as the power-weighted frequency inside
   `window_measurement_range_nhz` (as `pwcf_calc` of Lekshmi et al. 2026):
       nu_w = sum(P nu) / sum(P),   E_w = max(sum(P - B) dnu, 0)
   with B the reference background.
3. The SVD filter (the frequency bins the SVD and the projections use) is
   `filter_range_nhz` if the mode sets it, else
       nu_w +- filter_halfwidth_linewidths * gamma_ref.
4. Extraction and smoothing as in single_mode_extraction.py; one .npz per mode.

`--check` runs steps 1-2 and writes the figures, so the ranges can be checked
before the slow extraction.

TOML layout
-----------
[dataset]                       # required
id         = "hmi_rda_05_new_300"   # a map_ID known to read_flowmaps
output_dir = "/folder"              # relative paths are relative to the TOML file
figure_dir = "/folder"
frame      = "Carrington"           # the only frame read_flowmaps provides
carrington_rotation_nhz = 456.1     # optional (456.1), for the critical latitude
depth_index = -1                    # optional (-1), index into the radius grid

[time]                          # optional; without it, the whole series
time_start = 2012.0                 # optional (start of the data), decimal years
time_end   = 2017.0                 # optional (end of the data); maps with time_start <= t < time_end

[extraction]                    # optional, defaults shown
svd_fields = "vel"                  # "vel" (u_phi, u_theta) or "vortdiv" (divergence, vorticity)
symmetrize = true                   # (anti)symmetrise about the equator before the FFT
ac_type = "old2"                    # amplitude correction for data gaps: new | old | old2 | none
lmmax = 30                          # l, m limit of the SHT for vorticity, divergence; m <= lmmax
filter_halfwidth_linewidths = 2.0   # SVD filter half-width in units of gamma_ref (modes without filter_range_nhz)
l_cutoff = 25                       # highest l of the Legendre smoothing
n_samples = 1000                    # MC samples for the smoothing error bars
lat_valid_deg = 85.0                # smoothed eigenfunctions are zeroed beyond this |lat|
n_mc_fit = 1000                     # MC realisations for the reference-fit errors (0 = off)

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
fit_range_nhz = [-190, 110]         # required: range of the Lorentzian fit to the whole series
window_measurement_range_nhz = [-118, -56]   # required: range of nu_w (power-weighted, time span)
filter_range_nhz = [-100, -70]      # optional: SVD filter set by hand, used as given;
                                    #   default nu_w +- filter_halfwidth_linewidths * gamma_ref

symmetry is set per family. component, latitude_band_deg and svd_latitude_range_deg are set in
the family, in the mode table (which wins), or both; every mode needs all three. The parity of the
target spectrum follows from symmetry and component (u_phi^- for a symmetric mode, u_theta^-
for an antisymmetric one, ...). All frequencies are in the Carrington frame. A family without
m-tables is skipped.

Output
------
<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/
    <id>_<family>_<label>_t<start>-<end>.npz   label = table name, e.g. m4b; <start>-<end> = the
                                      first and last map used. Keys as in single_mode_extraction.py
                                      plus nu_w, power_w, spec_w, freq_w, time_span, label, the
                                      reference fit (nu_ref, gamma_ref, ..., freq_ref, spec_ref),
                                      the SVD filter (freq_filt, freq_bins, filter_from_toml) and
                                      the other velocity component (*_alt, see below). nu0 = nu_w,
                                      gamma = gamma_ref
<figure_dir>/<id>_<family>_<label>_reference.png   whole series, 2x4: 1D spectra and fits (top),
                                      latitude-frequency power at this m with the averaging
                                      latitudes and the SVD filter (bottom, colour scale set by
                                      |lat| <= 75 deg); target | other velocity component |
                                      the remaining two fields (vorticity, divergence for a
                                      velocity target; fitted for the figure only)
<figure_dir>/<id>_<family>_<label>_span.png        time span: 1D spectra, nu_w and the SVD filter,
                                      target | other component

Other velocity component: next to the target component, the other velocity component of the same
mode symmetry (u_theta for a phi or divergence target, u_phi for a theta or vorticity target) is
fitted and measured the same way, for comparison only: it does not change the filter. Its fit may
fail without stopping the run. To use it instead, set `component` in the mode table. Keys:
component_alt, y_1d_alt, spec_ref_alt, nu_ref_alt, gamma_ref_alt, A_ref_alt, B_ref_alt, spec_w_alt,
nu_w_alt, power_w_alt.
The .npz stores the git commit (git_commit) and the part of the TOML text that concerns its
mode (config_toml): the text before the first table, [dataset], [time], [extraction] and the
mode's family and mode tables, with their comments. It is a valid TOML for that one mode.
"""
import argparse
import re
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from astropy.io import fits

from inertial_mode.config import ensure_dir, GLOBAL_HS_FITS
from inertial_mode.pipeline_v2 import (calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       compute_lorentz_ln,
                                       concatenate_fourier_transforms,
                                       estimate_errors_mc,
                                       expand_grid_all_lats,
                                       find_time_dependence, fit_MLE_params,
                                       freq_filter, gen_lat_mask,
                                       get_eigenfunction_2d,
                                       project_time_dependence, read_flowmaps)
from inertial_mode.legendre_projection import project_onto_legendre_rs

# --------------------------------------------------------------------------
#   configuration
# --------------------------------------------------------------------------
DATASET_KEYS = {'id': None, 'output_dir': None, 'figure_dir': None, 'frame': None,
                'carrington_rotation_nhz': 456.1, 'depth_index': -1}
TIME_KEYS = {'time_start': None, 'time_end': None}
EXTRACTION_KEYS = {'svd_fields': 'vel', 'symmetrize': True, 'ac_type': 'old2', 'lmmax': 30,
                   'filter_halfwidth_linewidths': 2.0, 'l_cutoff': 25, 'n_samples': 1000,
                   'lat_valid_deg': 85.0, 'n_mc_fit': 1000}
MODE_NAME = re.compile(r'm(\d+)([a-z]*)')   # m4, m4b, ...
SHARED_KEYS = {'component', 'latitude_band_deg', 'svd_latitude_range_deg'}   # family default, mode override
FAMILY_KEYS = {'symmetry'} | SHARED_KEYS
MODE_KEYS = {'fit_range_nhz': None, 'window_measurement_range_nhz': None,
             'filter_range_nhz': None}

COMPONENTS = {'phi': 'p', 'theta': 't', 'vorticity': 'v', 'divergence': 'd'}
SYMMETRIES = {'symmetric': '+', 'antisymmetric': '-'}
PARITY_NAME = {'+': 'symmetric', '-': 'antisymmetric'}
# parity of each component for an equatorially symmetric mode
EVEN_FOR_SYM_PLUS = {'t': '+', 'v': '+', 'p': '-', 'd': '-'}
QTY_KEY = {'p': 'up', 't': 'ut', 'v': 'uv', 'd': 'ud'}
PAIRS = {'vel': ('up', 'ut'), 'vortdiv': ('ud', 'uv')}
TEX = {'up': r'\phi', 'ut': r'\theta', 'uv': r'\zeta', 'ud': r'\delta'}
FLIP = {'+': '-', '-': '+'}
# the other velocity component, shown next to the target one: u_phi-parity quantities (up, ud)
# -> u_theta, u_theta-parity quantities (ut, uv) -> u_phi
ALT_VEL = {'up': 'ut', 'ud': 'ut', 'ut': 'up', 'uv': 'up'}
VMAX_LAT = 75.   # colour scale of the latitude-frequency power: set by |lat| <= VMAX_LAT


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
    if tomllib.loads(excerpt) != expected:
        raise ValueError(f'{where}[{family}.{label}]: could not cut the TOML text of this mode out of '
                         'the file; write every table with its own [header] (no inline tables or '
                         'dotted keys for tables)')
    return excerpt


def _range(x, name, where):
    if not (isinstance(x, list) and len(x) == 2 and x[0] <= x[1]):
        raise ValueError(f'{where}: {name} must be [lo, hi] with lo <= hi, got {x!r}')
    return [float(x[0]), float(x[1])]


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
            if 'reference_linewidth_nhz' in mtab:
                raise ValueError(f'{mw}: reference_linewidth_nhz was removed; give the SVD filter '
                                 'by hand with filter_range_nhz = [lo, hi] instead')
            unknown = set(mtab) - set(MODE_KEYS) - SHARED_KEYS
            if unknown:
                raise ValueError(f'{mw}: unknown keys {sorted(unknown)}; '
                                 f'allowed {sorted(set(MODE_KEYS) | SHARED_KEYS)}')
            sh = {k: mtab.get(k, fkeys.get(k)) for k in SHARED_KEYS}
            missing = sorted(k for k, v in sh.items() if v is None)
            if missing:
                raise ValueError(f'{mw}: {missing} set neither here nor in [{fam}]')
            if sh['component'] not in COMPONENTS:
                raise ValueError(f'{mw}: component must be one of {list(COMPONENTS)}')
            qty, sym = COMPONENTS[sh['component']], SYMMETRIES[fkeys['symmetry']]
            fsym = EVEN_FOR_SYM_PLUS[qty] if sym == '+' else FLIP[EVEN_FOR_SYM_PLUS[qty]]
            for k in ('fit_range_nhz', 'window_measurement_range_nhz'):
                if k not in mtab:
                    raise ValueError(f'{mw}: missing key {k}')
            fr = mtab.get('filter_range_nhz')
            modes.append(dict(
                family=fam, m=int(mm[1]), label=mname, name=f'{fam}.{mname}',
                qty=qty, fsym=fsym, symmetry=fkeys['symmetry'],
                component=sh['component'], parity=PARITY_NAME[fsym],
                band=_range(sh['latitude_band_deg'], 'latitude_band_deg', mw),
                svd_lat=_range(sh['svd_latitude_range_deg'], 'svd_latitude_range_deg', mw),
                fit_range=_range(mtab['fit_range_nhz'], 'fit_range_nhz', mw),
                meas_range=_range(mtab['window_measurement_range_nhz'], 'window_measurement_range_nhz', mw),
                filter_range=None if fr is None else _range(fr, 'filter_range_nhz', mw),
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
def load_data(ds, ext):
    up, ut, lat, lon, r_grid, t, dtt = read_flowmaps(ds['id'])
    di = ds['depth_index']
    r_sel = float(r_grid[di])
    up, ut = up[:, di][:, None], ut[:, di][:, None]
    up = expand_grid_all_lats(up, lat)[0]
    ut, lat, colat = expand_grid_all_lats(ut, lat)
    nlat, nlon = up.shape[2:]
    lmmax = min(ext['lmmax'], (nlat - 1) // 2, (nlon - 1) // 2)
    if lmmax < ext['lmmax']:
        print(f'lmmax {ext["lmmax"]} -> {lmmax} (limited by the {nlat}x{nlon} grid)')
    uv, ud = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
    print(f'{ds["id"]}: r = {r_sel:.5f}, {t[0]:.2f}-{t[-1]:.2f} ({len(t)} maps), {nlat}x{nlon} grid')
    return dict(fields={'up': up, 'ut': ut, 'uv': uv, 'ud': ud}, lat=lat, lon=lon, t=t,
                dtt=dtt, r=r_sel, lmmax=lmmax)


def critical_latitude_tables(r_sel):
    hdus = fits.open(GLOBAL_HS_FITS)
    om = np.nanmean(hdus['rot_nHz'].data, axis=0)   # [r, lat], one hemisphere, nHz
    lat_mesh = hdus['latitude'].data['lat']
    r_dr = hdus['rmesh'].data['r']
    return om[np.argmin(np.abs(r_dr - r_sel))], om[np.argmin(np.abs(r_dr - 1))], lat_mesh


def band_power(f, lat_mask, m, nt, nlon, dtt):
    """Power at this m, averaged over the latitudes in lat_mask (depth index 0)."""
    u_factor = 2e-9 * dtt / (nt * nlon * nlon)
    return np.mean(abs(f[:, 0, lat_mask, m]) ** 2 * u_factor, axis=-1)


def series_power(data, key, par, ac_type):
    """Whole-series power |f|^2 at every latitude and m <= lmmax, shape (nt, nlat, lmmax + 1).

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


def fit_lorentzian(freq, p, fit_range):
    """MLE Lorentzian in fit_range -> nu, gamma, A, B, sigma_nu, sigma_gamma."""
    idx = freq_filter(freq, fit_range)
    nu, gamma, A, B, s_nu, s_gamma, _, _ = fit_MLE_params(freq[idx], p[idx], estimate_errors=True)
    return nu, gamma, A, B, s_nu, s_gamma


def power_weighted(freq, p, rng, background):
    """Power-weighted frequency and background-subtracted power in rng (pwcf_calc)."""
    idx = freq_filter(freq, rng)
    if not idx.any():
        return np.nan, np.nan
    dnu = abs(freq[1] - freq[0])
    nu_w = np.sum(p[idx] * freq[idx]) / np.sum(p[idx])
    return nu_w, max(np.sum(p[idx] - background) * dnu, 0.)


# --------------------------------------------------------------------------
#   one mode
# --------------------------------------------------------------------------
def run_mode(mode, cfg, data, out_root, fig_dir, check_only, commit):
    ds, tspan, ext = cfg['dataset'], cfg['time'], cfg['extraction']
    m, fam, label = mode['m'], mode['family'], mode['label']
    lat, lon, t, dtt, fields = data['lat'], data['lon'], data['t'], data['dtt'], data['fields']
    nlon = len(lon)
    t_mode = t_step = time.perf_counter()
    if m > data['lmmax']:
        raise ValueError(f'{mode["name"]}: m = {m} > lmmax = {data["lmmax"]}')

    sym, sym_p, sym_t, fsym_used = symmetry(mode, ext['symmetrize'])
    parity = {'up': sym_p, 'ud': sym_p, 'ut': sym_t, 'uv': sym_t}
    a_key, b_key = PAIRS[ext['svd_fields']]
    other_keys = PAIRS['vortdiv' if ext['svd_fields'] == 'vel' else 'vel']
    qty_key = QTY_KEY[mode['qty']]
    tag = f'{ds["id"]}_{fam}_{label}'
    print(f'\n=== {mode["name"]}: m={m}, target {p_label(qty_key, fsym_used)}, mode symmetry {sym}; '
          f'SVD on {a_key} [{sym_p}], {b_key} [{sym_t}]')

    lat_band = (lat >= mode['band'][0]) & (lat <= mode['band'][1])
    if not lat_band.any():
        raise ValueError(f'{mode["name"]}: latitude_band_deg {mode["band"]} contains no grid latitude; '
                         f'grid: {np.unique(lat).tolist()}')
    lat_svd = gen_lat_mask(lat, 'range', lat_lims=mode['svd_lat'], number_concatenated=2)
    if not lat_svd.any():
        raise ValueError(f'{mode["name"]}: svd_latitude_range_deg contains no grid latitude')
    print(f'1D spectrum averaged over latitudes {lat[lat_band].tolist()}')
    band_lats = lat[lat_band]
    band_txt = (f'averaged over latitudes {band_lats.min():g}° to {band_lats.max():g}° '
                f'({lat_band.sum()} grid latitudes)')

    # ---- reference fit on the whole series, target and other velocity component
    alt_key = ALT_VEL[qty_key]
    alt_par = parity[alt_key]
    nt = len(t)
    freq = calculate_frequency(nt, dtt)
    P_ref = series_power(data, qty_key, fsym_used, ext['ac_type'])[:, :, m]       # (nt, nlat)
    P_ref_alt = series_power(data, alt_key, alt_par, ext['ac_type'])[:, :, m]
    p_ref, p_ref_alt = P_ref[:, lat_band].mean(-1), P_ref_alt[:, lat_band].mean(-1)
    try:
        nu_ref, gamma_ref, A_ref, B_ref, s_nu, s_gamma = fit_lorentzian(freq, p_ref, mode['fit_range'])
    except Exception as e:
        raise RuntimeError(f'{mode["name"]}: reference fit failed; change fit_range_nhz') from e
    if ext['n_mc_fit'] > 0:
        fit_idx = freq_filter(freq, mode['fit_range'])
        _, _, e_dn, e_up = estimate_errors_mc(freq[fit_idx], nu_ref, gamma_ref, A_ref, B_ref,
                                              n_mc=ext['n_mc_fit'], seed=0, dof=7)
        nu_ref_err, gamma_ref_err = np.array([e_dn[0], e_up[0]]), np.array([e_dn[1], e_up[1]])
    else:
        nu_ref_err = gamma_ref_err = np.array([np.nan, np.nan])
    try:    # for comparison only: a failure here is not fatal
        nu_alt, gamma_alt, A_alt, B_alt, _, _ = fit_lorentzian(freq, p_ref_alt, mode['fit_range'])
    except Exception as e:
        print(f'  WARNING: fit of {p_label(alt_key, alt_par)} failed ({e})')
        nu_alt = gamma_alt = A_alt = B_alt = np.nan
    # the remaining two fields (vorticity/divergence for a velocity target), for the figure only
    extra = []
    for key in [k for k in ('up', 'ut', 'uv', 'ud') if k not in (qty_key, alt_key)]:
        P_x = series_power(data, key, parity[key], ext['ac_type'])[:, :, m]
        p_x = P_x[:, lat_band].mean(-1)
        try:
            fit_x = fit_lorentzian(freq, p_x, mode['fit_range'])[:4]
        except Exception as e:
            print(f'  WARNING: fit of {p_label(key, parity[key])} failed ({e})')
            fit_x = (np.nan,) * 4
        extra.append(dict(key=key, par=parity[key], P=P_x, p=p_x, fit=fit_x, role='figure only'))
    print(f'reference ({t[0]:.2f}-{t[-1]:.2f}): nu = {nu_ref:.2f} nHz, gamma = {gamma_ref:.2f} nHz')
    print(f'  fit A = {A_ref:.3g}, B = {B_ref:.3g}; other component {alt_key} [{alt_par}]: '
          f'nu = {nu_alt:.2f} nHz, gamma = {gamma_alt:.2f} nHz, A = {A_alt:.3g}, B = {B_alt:.3g}')
    for c in extra:
        print(f'  {c["key"]} [{c["par"]}] (figure only): nu = {c["fit"][0]:.2f} nHz, gamma = {c["fit"][1]:.2f} nHz')
    if not (mode['meas_range'][0] <= nu_ref <= mode['meas_range'][1]):
        print(f'  WARNING: nu_ref lies outside window_measurement_range_nhz {mode["meas_range"]}')
    print(f'  [time] reference fits: {_elapsed(t_step)}')
    t_step = time.perf_counter()

    # ---- time span
    t0 = -np.inf if tspan['time_start'] is None else tspan['time_start']
    t1 = np.inf if tspan['time_end'] is None else tspan['time_end']
    sel = (t >= t0) & (t < t1)
    nt_w = int(sel.sum())
    if nt_w < 2:
        raise ValueError(f'{mode["name"]}: no maps in the time span {span_label(tspan)} '
                         f'(data: {t[0]:.2f}-{t[-1]:.2f})')
    ta, tb = t[sel][0], t[sel][-1]
    dt_yr = dtt / (365.25 * 86400)
    if (np.isfinite(t0) and ta - t0 > dt_yr) or (np.isfinite(t1) and t1 - tb > dt_yr):
        print(f'  NOTE: the data cover only {ta:.2f}-{tb:.2f} of the time span {span_label(tspan)}')
    freq_w = calculate_frequency(nt_w, dtt)
    sub = {k: v[sel] for k, v in fields.items()}

    fA = calculate_fft_custom_window(sub[a_key], parity[a_key], ext['ac_type'])
    fB = calculate_fft_custom_window(sub[b_key], parity[b_key], ext['ac_type'])

    def span_power(key, par):
        if (key, par) == (a_key, parity[a_key]):
            f = fA
        elif (key, par) == (b_key, parity[b_key]):
            f = fB
        else:
            f = calculate_fft_custom_window(sub[key], par, ext['ac_type'])
        return band_power(f, lat_band, m, nt_w, nlon, dtt)

    p_w, p_w_alt = span_power(qty_key, fsym_used), span_power(alt_key, alt_par)
    nu_w, power_w = power_weighted(freq_w, p_w, mode['meas_range'], B_ref)
    nu_w_alt, power_w_alt = power_weighted(freq_w, p_w_alt, mode['meas_range'], B_alt)
    filter_from_toml = mode['filter_range'] is not None
    if filter_from_toml:
        filt = list(mode['filter_range'])
    else:
        halfw = ext['filter_halfwidth_linewidths'] * gamma_ref
        filt = [nu_w - halfw, nu_w + halfw]
    filt_idx = freq_filter(freq_w, filt)
    print(f'time span {ta:.2f}-{tb:.2f} ({nt_w} maps): nu_w = {nu_w:.2f} nHz, E = {power_w:.3g}, '
          f'filter [{filt[0]:.1f}, {filt[1]:.1f}] nHz ' + ('(from the TOML)' if filter_from_toml else
          f'(nu_w +- {ext["filter_halfwidth_linewidths"]:g} gamma_ref)') + f', {filt_idx.sum()} bins')
    if filter_from_toml and not (filt[0] <= nu_w <= filt[1]):
        print(f'  WARNING: nu_w lies outside filter_range_nhz {filt}')
    print(f'  other component {alt_key} [{alt_par}]: nu_w = {nu_w_alt:.2f} nHz, E = {power_w_alt:.3g}')
    print(f'  [time] time-span spectra: {_elapsed(t_step)}')
    t_step = time.perf_counter()

    # ---- figures
    comps = [dict(key=qty_key, par=fsym_used, P=P_ref, p=p_ref, fit=(nu_ref, gamma_ref, A_ref, B_ref),
                  p_w=p_w, nu_w=nu_w, role='target'),
             dict(key=alt_key, par=alt_par, P=P_ref_alt, p=p_ref_alt, fit=(nu_alt, gamma_alt, A_alt, B_alt),
                  p_w=p_w_alt, nu_w=nu_w_alt, role='other component')]
    plot_reference(freq, comps + extra, mode, lat, lat_band, filt,
                   f'{tag}, r = {data["r"]:.4f}, {t[0]:.2f}-{t[-1]:.2f}, m = {m}\n{band_txt}',
                   f'{fig_dir}/{tag}_reference.png')
    plot_span(freq_w, comps, mode, filt, f'{tag}, {ta:.2f}-{tb:.2f}, m = {m}\n{band_txt}',
              f'{fig_dir}/{tag}_span.png')
    print(f'  [time] figures: {_elapsed(t_step)}')
    t_step = time.perf_counter()
    if filt_idx.sum() == 0:
        print('  WARNING: no frequency bin inside the filter, extraction skipped')
        print(f'  [time] {mode["name"]} total: {_elapsed(t_mode)}')
        return
    if check_only:
        print(f'  [time] {mode["name"]} total: {_elapsed(t_mode)}')
        return

    # SVD on the pair, other pair projected onto the same time dependence
    td, s = find_time_dependence(concatenate_fourier_transforms([fA, fB]), filt_idx, lat_svd, m, 0)
    ef, ef_arr = {}, {}
    ef[a_key], ef_arr[a_key] = project_time_dependence(fA, filt_idx, td, m)
    ef[b_key], ef_arr[b_key] = project_time_dependence(fB, filt_idx, td, m)
    del fA, fB
    for key in other_keys:
        f_key = calculate_fft_custom_window(sub[key], parity[key], ext['ac_type'])
        ef[key], ef_arr[key] = project_time_dependence(f_key, filt_idx, td, m)
        del f_key
    print(f'  [time] SVD and projections: {_elapsed(t_step)}')
    t_step = time.perf_counter()

    smoothed = {**smooth(ef, 'up', 'ut', 'rs', lat, lon, m, sym_p, ext),
                **smooth(ef, 'ud', 'uv', 'dz', lat, lon, m, sym_p, ext)}
    om_r, om_surf, lat_mesh = critical_latitude_tables(data['r'])
    rot = ds['carrington_rotation_nhz']
    crit_lat = lat_mesh[np.argmin(np.abs(m * (om_r - rot) - nu_w))]
    crit_lat_surf = lat_mesh[np.argmin(np.abs(m * (om_surf - rot) - nu_w))]
    print(f'  [time] Legendre smoothing ({ext["n_samples"]} MC samples): {_elapsed(t_step)}')

    fname = f'{out_root}/{tag}_t{ta:.2f}-{tb:.2f}.npz'
    np.savez(fname,
        # settings / provenance
        config_toml=mode['text'], git_commit=commit, dataset=ds['id'], r=data['r'], frame=ds['frame'],
        family=fam, m=m, label=label, component=mode['component'], parity=mode['parity'], mode_symmetry=mode['symmetry'],
        svd_fields=ext['svd_fields'], symmetrize=ext['symmetrize'], ac_type=ext['ac_type'],
        sym=sym, sym_p=sym_p, sym_t=sym_t, y_1d=p_label(qty_key, fsym_used),
        lat=lat, lon=lon, colat_rad=np.deg2rad(90 - lat), lat_band=mode['band'], lat_lims=mode['svd_lat'],
        l_cutoff=ext['l_cutoff'], lmmax=data['lmmax'],
        # time span and its frequency
        time_span=(t0, t1), t=t[sel], t_range=(ta, tb),
        freq_w=freq_w, spec_w=p_w, meas_range=mode['meas_range'], nu_w=nu_w, power_w=power_w,
        nu0=nu_w, gamma=gamma_ref, freq_filt=filt, freq_bins=filt_idx, filter_from_toml=filter_from_toml,
        crit_lat=crit_lat, crit_lat_surf=crit_lat_surf,
        # reference fit (whole series)
        nu_ref=nu_ref, gamma_ref=gamma_ref, A_ref=A_ref, B_ref=B_ref, fit_range=mode['fit_range'],
        sigma_nu_ref=s_nu, sigma_gamma_ref=s_gamma, nu_ref_err=nu_ref_err, gamma_ref_err=gamma_ref_err,
        freq_ref=freq, spec_ref=p_ref,
        # other velocity component (for comparison; not used in the extraction)
        component_alt=alt_key, y_1d_alt=p_label(alt_key, alt_par), spec_ref_alt=p_ref_alt,
        nu_ref_alt=nu_alt, gamma_ref_alt=gamma_alt, A_ref_alt=A_alt, B_ref_alt=B_alt,
        spec_w_alt=p_w_alt, nu_w_alt=nu_w_alt, power_w_alt=power_w_alt,
        # raw eigenfunctions
        rs=cross(ef['up'][0], ef['ut'][0]), dz=cross(ef['ud'][0], ef['uv'][0]), time_dep=td, s=s,
        **{f'{k}_ef': ef[k] for k in ef}, **{f'ef{k[1]}_arr': ef_arr[k] for k in ef_arr},
        # smoothed eigenfunctions
        **smoothed)
    print(f'  -> {fname}')
    print(f'  [time] {mode["name"]} total: {_elapsed(t_mode)}')


def cross(a_e, b_e):
    """<a b> averaged over longitude, = Re(a)Re(b)/2 + Im(a)Im(b)/2."""
    return 0.5 * (a_e.real * b_e.real + a_e.imag * b_e.imag)


def smooth(ef, a, b, prod, lat, lon, m, sym_p, ext):
    """Legendre smoothing of (ef[a], ef[b]), zeroed beyond lat_valid_deg (as single_mode_extraction.py)."""
    lat_val = abs(lat) <= ext['lat_valid_deg']
    (a_s, b_s, a_er, a_ei, b_er, b_ei, rs_s, rs_e,
     l_arr, fl_a, fl_b, fl_rs, mask) = project_onto_legendre_rs(
        ef[a][0], ef[b][0], lat, symmetryuphi=sym_p, num_samples=ext['n_samples'], l_cutoff=ext['l_cutoff'])
    a_s, b_s = a_s[None], b_s[None]
    for x in (a_s, b_s):
        x[:, ~lat_val] = 0
    for x in (rs_s, a_er, a_ei, b_er, b_ei, rs_e):
        x[~lat_val] = 0
    a_2d, b_2d = get_eigenfunction_2d(a_s, m, lon), get_eigenfunction_2d(b_s, m, lon)
    return {f'{a}_sm': a_s, f'{b}_sm': b_s, f'{a}_sm2d': a_2d, f'{b}_sm2d': b_2d,
            f'{a}_err_r': a_er, f'{a}_err_i': a_ei, f'{b}_err_r': b_er, f'{b}_err_i': b_ei,
            f'{prod}_sm': rs_s, f'{prod}_sm2d': a_2d * b_2d, f'{prod}_err': rs_e,
            'l_arr': l_arr, f'fl_{a}': fl_a, f'fl_{b}': fl_b, f'fl_{prod}': fl_rs, 'mask': mask}


# --------------------------------------------------------------------------
#   figures
# --------------------------------------------------------------------------
def _xlim(mode, filt=None, frac=0.15):
    """Frequency limits: fit and measurement ranges (and the SVD filter), plus frac of the width on each side."""
    rngs = [mode['fit_range'], mode['meas_range']] + ([filt] if filt is not None else [])
    lo, hi = min(r[0] for r in rngs), max(r[1] for r in rngs)
    pad = frac * (hi - lo)
    return lo - pad, hi + pad


def _band_edges(lat, lat_band):
    """Edges of the averaging band, half a grid step outside the outermost grid latitudes."""
    bl = lat[lat_band]
    step = np.min(np.diff(np.unique(lat)))
    return bl.min() - step / 2, bl.max() + step / 2


def plot_reference(freq, comps, mode, lat, lat_band, filt, title, fname):
    """One column per field (target, other velocity component, then the remaining two fields).
    Top: 1D whole-series spectra with the fits; bottom: latitude-frequency power at this m."""
    fs = np.fft.fftshift(freq)
    xlim = _xlim(mode, filt, frac=0.2)
    inx = (fs >= xlim[0]) & (fs <= xlim[1])
    blo, bhi = _band_edges(lat, lat_band)
    # fixed grid: a colorbar column after each panel column, so top and bottom panels have the same width
    nc = len(comps)
    cols = [3 * j for j in range(nc)]                      # panel columns; colorbar at col + 1, gap at col + 2
    fig = plt.figure(figsize=(6 * nc, 7.5))
    gs = fig.add_gridspec(2, 3 * nc - 1, width_ratios=[1, 0.035, 0.42] * (nc - 1) + [1, 0.035],
                          height_ratios=[1, 1.3], left=0.035 * 2 / nc + 0.015, right=0.97 - 0.03 * 2 / nc,
                          bottom=0.07, top=0.86, wspace=0.05, hspace=0.3)
    axs = np.empty((2, nc), dtype=object)
    for j, col in enumerate(cols):
        axs[0, j] = fig.add_subplot(gs[0, col])
        axs[1, j] = fig.add_subplot(gs[1, col], sharex=axs[0, j])
    for j, c in enumerate(comps):
        ax = axs[0, j]
        ps = np.fft.fftshift(c['p'])
        nu, gamma, A, B = c['fit']
        ax.axvspan(*mode['fit_range'], color='0.92', zorder=0, label='fit range')
        ax.axvspan(*mode['meas_range'], color='C0', alpha=0.15, zorder=0, label='measurement range')
        for x in filt:
            ax.axvline(x, c='C1', lw=1)
        ax.plot(fs[inx], ps[inx], c='0.3', lw=1)
        if np.isfinite(nu):
            ff = np.linspace(*mode['fit_range'], 1000)
            ax.plot(ff, compute_lorentz_ln(ff, nu, np.log(gamma), np.log(A), np.log(B)), c='C3',
                    label=fr'$\nu$ = {nu:.1f}, $\Gamma$ = {gamma:.1f} nHz, A = {A:.3g}, B = {B:.2g}')
        ax.set_ylim(0, 1.1 * np.nanmax(ps[inx]))
        ax.set_ylabel(f'{p_label(c["key"], c["par"])}')
        ax.set_title(f'{p_label(c["key"], c["par"])} ({c["role"]})', fontsize=9)
        ax.set_xlabel('frequency [nHz]')
        ax.legend(fontsize=7, loc='upper left')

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
    for ax in axs[0]:
        ax.set_xlim(xlim)
    fig.suptitle(title + '\norange = SVD filter, blue dashed = averaging latitudes; darker = more power',
                 fontsize=9)
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'  figure -> {fname}')


def plot_span(freq, comps, mode, filt, title, fname):
    """Time-span 1D spectra of both components, with nu_w, the measurement range and the SVD filter."""
    fs = np.fft.fftshift(freq)
    xlim = _xlim(mode, filt, frac=0.2)   # whole filter plus background on both sides
    inx = (fs >= xlim[0]) & (fs <= xlim[1])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, c in zip(axs, comps):
        ps = np.fft.fftshift(c['p_w'])
        nu_ref, _, _, B = c['fit']
        ax.axvspan(*mode['meas_range'], color='C0', alpha=0.15, zorder=0, label='measurement range')
        ax.axvspan(*filt, color='C1', alpha=0.25, zorder=0, label='SVD filter')
        ax.plot(fs[inx], ps[inx], c='0.3', lw=1, drawstyle='steps-mid')
        if np.isfinite(B):
            ax.axhline(B, c='0.6', ls=':', lw=0.8, label='reference background')
        if np.isfinite(nu_ref):
            ax.axvline(nu_ref, c='k', ls='--', lw=0.8, label=fr'$\nu_{{ref}}$ = {nu_ref:.1f} nHz')
        ax.axvline(c['nu_w'], c='C3', lw=1, label=fr'$\nu_w$ = {c["nu_w"]:.1f} nHz')
        ax.set_ylim(0, 1.1 * np.nanmax(ps[inx]))
        ax.set_xlabel('frequency [nHz]')
        ax.set_ylabel(p_label(c['key'], c['par']))
        ax.set_title(f'{p_label(c["key"], c["par"])} ({c["role"]})', fontsize=9)
        ax.legend(fontsize=7, loc='upper left')
    axs[0].set_xlim(xlim)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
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
                    help='reference fits, time-span frequencies and figures only; no extraction')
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
    t_run = time.perf_counter()
    data = load_data(ds, ext)
    print(f'[time] loading the flow maps, vorticity and divergence: {_elapsed(t_run)}')
    sym_tag = '' if ext['symmetrize'] else '_unsym'
    out_root = ensure_dir(f'{ds["output_dir"]}/{ds["id"]}_r{data["r"]:.5f}_{ext["svd_fields"]}{sym_tag}')
    fig_dir = ensure_dir(str(ds['figure_dir']))
    commit = git_commit()
    for mode in modes:
        run_mode(mode, cfg, data, out_root, fig_dir, args.check, commit)
    print(f'\n[time] all {len(modes)} mode(s): {_elapsed(t_run)}')


if __name__ == '__main__':
    main()
