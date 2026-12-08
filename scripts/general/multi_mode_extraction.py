"""
Extract and smooth mode eigenfunctions in sliding time windows, with all
settings read from a TOML file.

    python scripts/general/multi_mode_extraction.py config.toml
    python scripts/general/multi_mode_extraction.py config.toml --check            # spectra and frequencies only
    python scripts/general/multi_mode_extraction.py config.toml --only highlat_sym.m1  # one mode
    python scripts/general/multi_mode_extraction.py config.toml --only critlat_sym rossby.m3  # a family and a mode

The extraction itself is the one of `single_mode_extraction.py` (SVD time
dependence of a field pair, projection of u_phi, u_theta, divergence and
vorticity onto it, Legendre smoothing). What the TOML adds is the choice of
modes and the time windows. For every mode:

1. Reference fit. A Lorentzian is fitted to the 1D target spectrum of the
   whole time series in `fit_range_nhz` -> nu_ref, gamma_ref (FWHM), A, B.
2. For each window the 1D target spectrum is computed and the mode
   frequency is measured as the power-weighted frequency inside
   `window_measurement_range_nhz` (as `pwcf_calc` of Lekshmi et al. 2026):
       nu_w = sum(P nu) / sum(P),   E_w = max(sum(P - B) dnu, 0)
   with B the reference background.
3. The SVD filter of that window is nu_w +- filter_halfwidth_linewidths * Gamma,
   Gamma = `reference_linewidth_nhz` if given, else the fitted gamma_ref.
4. Extraction and smoothing as in single_mode_extraction.py; one .npz per window.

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

[windows]                       # required
time_start = 2012.0                 # decimal years
time_end   = 2017.0
window_length_years = 4.0           # optional: without it, one window [time_start, time_end]
step_years = 0.5                    # required with window_length_years
allow_partial = false               # optional (false): skip windows the data do not cover
# Windows are [time_start + k*step_years, + window_length_years], for every k
# whose window ends at or before time_end; here 2012-2016 and 2012.5-2016.5, 2013-2017.

[extraction]                    # optional, defaults shown
svd_fields = "vel"                  # "vel" (u_phi, u_theta) or "vortdiv" (divergence, vorticity)
symmetrize = true
ac_type = "old2"
lmmax = 30
filter_halfwidth_linewidths = 2.0
l_cutoff = 25
n_samples = 1000                    # MC samples for the smoothing error bars
lat_valid_deg = 85.0
n_mc_fit = 1000                     # MC realisations for the reference-fit errors (0 = off)

[<family>]                      # any other table: a mode family, e.g. highlat_sym, rossby
symmetry = "symmetric"              # equatorial symmetry of the mode (of its radial vorticity):
                                    # symmetric = u_theta^+, u_phi^-; antisymmetric = u_theta^-, u_phi^+
component = "phi"                   # phi | theta | vorticity | divergence (target spectrum)
latitude_band_deg = [37.5, 67.5]    # signed, inclusive; grid latitudes averaged for the 1D spectrum
svd_latitude_range_deg = [-80, 80]  # signed, inclusive; latitudes the SVD is done on

[<family>.m<m>]                 # one table per mode, e.g. highlat_sym.m1; further modes of the
                                # same m take a letter suffix: m4b, m4c (label in file names)
fit_range_nhz = [-190, 110]
window_measurement_range_nhz = [-118, -56]
reference_linewidth_nhz = 4.8       # optional, FWHM
component = "theta"                 # optional: component, latitude_band_deg and
latitude_band_deg = [67.5, 67.5]    #   svd_latitude_range_deg may be set per mode instead

symmetry is set per family. component, latitude_band_deg and svd_latitude_range_deg are set in
the family, in the mode table (which wins), or both; every mode needs all three. The parity of the
target spectrum follows from symmetry and component (u_phi^- for a symmetric mode, u_theta^-
for an antisymmetric one, ...). All frequencies are in the Carrington frame. A family without
m-tables is skipped.

Output
------
<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/<family>_<label>/      label = table name, e.g. m4b
    <id>_<family>_<label>_t<start>-<end>.npz  one per window, keys as in single_mode_extraction.py
                                      plus nu_w, power_w, window, spec_w, freq_w, label
    <id>_<family>_<label>_summary.npz  reference fit and nu_w, power_w for all windows
<figure_dir>/<id>_<family>_<label>_reference.png, _windows.png, _nu_vs_t.png
Every .npz stores the git commit (git_commit) and the part of the TOML text that concerns its
mode (config_toml): the text before the first table, [dataset], [windows], [extraction] and the
mode's family and mode tables, with their comments. It is a valid TOML for that one mode.
"""
import argparse
import re
import subprocess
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
WINDOW_KEYS = {'time_start': None, 'time_end': None, 'window_length_years': None,
               'step_years': None, 'allow_partial': False}
EXTRACTION_KEYS = {'svd_fields': 'vel', 'symmetrize': True, 'ac_type': 'old2', 'lmmax': 30,
                   'filter_halfwidth_linewidths': 2.0, 'l_cutoff': 25, 'n_samples': 1000,
                   'lat_valid_deg': 85.0, 'n_mc_fit': 1000}
MODE_NAME = re.compile(r'm(\d+)([a-z]*)')   # m4, m4b, ...
SHARED_KEYS = {'component', 'latitude_band_deg', 'svd_latitude_range_deg'}   # family default, mode override
FAMILY_KEYS = {'symmetry'} | SHARED_KEYS
MODE_KEYS = {'fit_range_nhz': None, 'window_measurement_range_nhz': None,
             'reference_linewidth_nhz': None}

COMPONENTS = {'phi': 'p', 'theta': 't', 'vorticity': 'v', 'divergence': 'd'}
SYMMETRIES = {'symmetric': '+', 'antisymmetric': '-'}
PARITY_NAME = {'+': 'symmetric', '-': 'antisymmetric'}
# parity of each component for an equatorially symmetric mode
EVEN_FOR_SYM_PLUS = {'t': '+', 'v': '+', 'p': '-', 'd': '-'}
QTY_KEY = {'p': 'up', 't': 'ut', 'v': 'uv', 'd': 'ud'}
PAIRS = {'vel': ('up', 'ut'), 'vortdiv': ('ud', 'uv')}
TEX = {'up': r'\phi', 'ut': r'\theta', 'uv': r'\zeta', 'ud': r'\delta'}
FLIP = {'+': '-', '-': '+'}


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
            'windows': {'time_start', 'time_end'},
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
    win = _section(cfg, 'windows', WINDOW_KEYS, where)
    ext = _section(cfg, 'extraction', EXTRACTION_KEYS, where)

    if ds['frame'].lower() != 'carrington':
        raise ValueError(f'{where}: frame {ds["frame"]!r} is not supported; '
                         'read_flowmaps provides Carrington-frame maps only')
    for k in ('output_dir', 'figure_dir'):
        p = Path(ds[k])
        ds[k] = p if p.is_absolute() else path.parent / p
    if ext['svd_fields'] not in PAIRS:
        raise ValueError(f'{where}: svd_fields must be one of {list(PAIRS)}')
    if win['time_end'] <= win['time_start']:
        raise ValueError(f'{where}: time_end must be > time_start')
    if win['window_length_years'] is None:
        if win['step_years'] is not None:
            raise ValueError(f'{where}: step_years needs window_length_years')
    else:
        if win['step_years'] is None:
            raise ValueError(f'{where}: window_length_years needs step_years')
        if win['step_years'] <= 0 or win['window_length_years'] <= 0:
            raise ValueError(f'{where}: step_years and window_length_years must be > 0')
        if win['window_length_years'] > win['time_end'] - win['time_start'] + 1e-9:
            raise ValueError(f'{where}: window_length_years = {win["window_length_years"]} is longer than '
                             f'time_end - time_start = {win["time_end"] - win["time_start"]}')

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
            lw = mtab.get('reference_linewidth_nhz')
            if lw is not None and lw <= 0:
                raise ValueError(f'{mw}: reference_linewidth_nhz must be > 0')
            modes.append(dict(
                family=fam, m=int(mm[1]), label=mname, name=f'{fam}.{mname}',
                qty=qty, fsym=fsym, symmetry=fkeys['symmetry'],
                component=sh['component'], parity=PARITY_NAME[fsym],
                band=_range(sh['latitude_band_deg'], 'latitude_band_deg', mw),
                svd_lat=_range(sh['svd_latitude_range_deg'], 'svd_latitude_range_deg', mw),
                fit_range=_range(mtab['fit_range_nhz'], 'fit_range_nhz', mw),
                meas_range=_range(mtab['window_measurement_range_nhz'], 'window_measurement_range_nhz', mw),
                ref_linewidth=None if lw is None else float(lw),
                text=mode_toml_text(text, cfg, fam, mname, where)))
    if not modes:
        raise ValueError(f'{where}: no modes to extract')
    return dict(dataset=ds, windows=win, extraction=ext, modes=modes, text=text)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def window_edges(win):
    """(start, end) of every window, in decimal years."""
    t_a, t_b, L = win['time_start'], win['time_end'], win['window_length_years']
    if L is None:
        return [(t_a, t_b)]
    n = int(np.floor((t_b - t_a - L) / win['step_years'] + 1e-9)) + 1
    starts = t_a + win['step_years'] * np.arange(n)
    return [(s, s + L) for s in starts]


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
    ds, win, ext = cfg['dataset'], cfg['windows'], cfg['extraction']
    m, fam, label = mode['m'], mode['family'], mode['label']
    lat, lon, t, dtt, fields = data['lat'], data['lon'], data['t'], data['dtt'], data['fields']
    nlon = len(lon)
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

    # ---- reference fit on the whole series
    nt = len(t)
    freq = calculate_frequency(nt, dtt)
    p_ref = band_power(calculate_fft_custom_window(fields[qty_key], fsym_used, ext['ac_type']),
                       lat_band, m, nt, nlon, dtt)
    fit_idx = freq_filter(freq, mode['fit_range'])
    try:
        nu_ref, gamma_ref, A_ref, B_ref, s_nu, s_gamma, s_A, s_B = fit_MLE_params(
            freq[fit_idx], p_ref[fit_idx], estimate_errors=True)
    except Exception as e:
        raise RuntimeError(f'{mode["name"]}: reference fit failed; change fit_range_nhz') from e
    if ext['n_mc_fit'] > 0:
        _, _, e_dn, e_up = estimate_errors_mc(freq[fit_idx], nu_ref, gamma_ref, A_ref, B_ref,
                                              n_mc=ext['n_mc_fit'], seed=0, dof=7)
        nu_ref_err, gamma_ref_err = np.array([e_dn[0], e_up[0]]), np.array([e_dn[1], e_up[1]])
    else:
        nu_ref_err = gamma_ref_err = np.array([np.nan, np.nan])
    gamma_filt = mode['ref_linewidth'] if mode['ref_linewidth'] is not None else gamma_ref
    halfw = ext['filter_halfwidth_linewidths'] * gamma_filt
    print(f'reference ({t[0]:.2f}-{t[-1]:.2f}): nu = {nu_ref:.2f} nHz, gamma = {gamma_ref:.2f} nHz'
          + (f' (filter uses {gamma_filt:.2f} nHz from the TOML)' if mode['ref_linewidth'] is not None else ''))
    if not (mode['meas_range'][0] <= nu_ref <= mode['meas_range'][1]):
        print(f'  WARNING: nu_ref lies outside window_measurement_range_nhz {mode["meas_range"]}')
    plot_reference(freq, p_ref, mode, nu_ref, gamma_ref, A_ref, B_ref, qty_key, fsym_used,
                   f'{tag}, r = {data["r"]:.4f}, {t[0]:.2f}-{t[-1]:.2f}',
                   f'{fig_dir}/{tag}_reference.png')

    # ---- windows
    om_r, om_surf, lat_mesh = critical_latitude_tables(data['r'])
    rot = ds['carrington_rotation_nhz']
    dt_yr = dtt / (365.25 * 86400)
    out_dir = ensure_dir(f'{out_root}/{fam}_{label}')
    rows = []
    for t0, t1 in window_edges(win):
        c = 0.5 * (t0 + t1)
        sel = (t >= t0) & (t < t1)
        row = dict(centre=c, t0=t0, t1=t1, n_maps=int(sel.sum()), nu_w=np.nan, power_w=np.nan,
                   filt=(np.nan, np.nan), status='', freq=None, p=None, file='')
        rows.append(row)
        if sel.sum() < 2:
            row['status'] = 'no data'
            print(f'  window {t0:.2f}-{t1:.2f}: no data, skipped')
            continue
        partial = (t[sel][0] - t0 > dt_yr) or (t1 - t[sel][-1] > dt_yr)
        if partial and not win['allow_partial']:
            row['status'] = 'partial, skipped'
            print(f'  window {t0:.2f}-{t1:.2f}: data cover only {t[sel][0]:.2f}-{t[sel][-1]:.2f}, '
                  'skipped (set allow_partial = true to keep it)')
            continue
        row['status'] = 'partial' if partial else 'ok'
        nt_w = int(sel.sum())
        freq_w = calculate_frequency(nt_w, dtt)
        sub = {k: v[sel] for k, v in fields.items()}

        fA = calculate_fft_custom_window(sub[a_key], parity[a_key], ext['ac_type'])
        fB = calculate_fft_custom_window(sub[b_key], parity[b_key], ext['ac_type'])
        if (qty_key, fsym_used) == (a_key, sym_p):
            p_w = band_power(fA, lat_band, m, nt_w, nlon, dtt)
        elif (qty_key, fsym_used) == (b_key, sym_t):
            p_w = band_power(fB, lat_band, m, nt_w, nlon, dtt)
        else:
            p_w = band_power(calculate_fft_custom_window(sub[qty_key], fsym_used, ext['ac_type']),
                             lat_band, m, nt_w, nlon, dtt)
        nu_w, power_w = power_weighted(freq_w, p_w, mode['meas_range'], B_ref)
        filt = [nu_w - halfw, nu_w + halfw]
        filt_idx = freq_filter(freq_w, filt)
        row.update(nu_w=nu_w, power_w=power_w, filt=tuple(filt), freq=freq_w, p=p_w)
        print(f'  window {t0:.2f}-{t1:.2f} ({nt_w} maps{", partial" if partial else ""}): '
              f'nu_w = {nu_w:.2f} nHz, E = {power_w:.3g}, filter [{filt[0]:.1f}, {filt[1]:.1f}] nHz, '
              f'{filt_idx.sum()} bins')
        if filt_idx.sum() == 0:
            row['status'] += ', empty filter'
            print('    WARNING: no frequency bin inside the filter, extraction skipped')
            continue
        if check_only:
            continue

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

        smoothed = {**smooth(ef, 'up', 'ut', 'rs', lat, lon, m, sym_p, ext),
                    **smooth(ef, 'ud', 'uv', 'dz', lat, lon, m, sym_p, ext)}
        crit_lat = lat_mesh[np.argmin(np.abs(m * (om_r - rot) - nu_w))]
        crit_lat_surf = lat_mesh[np.argmin(np.abs(m * (om_surf - rot) - nu_w))]

        fname = f'{out_dir}/{tag}_t{t0:.2f}-{t1:.2f}.npz'
        np.savez(fname,
            # settings / provenance
            config_toml=mode['text'], git_commit=commit, dataset=ds['id'], r=data['r'], frame=ds['frame'],
            family=fam, m=m, label=label, component=mode['component'], parity=mode['parity'], mode_symmetry=mode['symmetry'],
            svd_fields=ext['svd_fields'], symmetrize=ext['symmetrize'], ac_type=ext['ac_type'],
            sym=sym, sym_p=sym_p, sym_t=sym_t, y_1d=p_label(qty_key, fsym_used),
            lat=lat, lon=lon, colat_rad=np.deg2rad(90 - lat), lat_band=mode['band'], lat_lims=mode['svd_lat'],
            l_cutoff=ext['l_cutoff'], lmmax=data['lmmax'],
            # window and its frequency
            window=(t0, t1), t=t[sel], t_range=(t[sel][0], t[sel][-1]), partial=partial,
            freq_w=freq_w, spec_w=p_w, meas_range=mode['meas_range'], nu_w=nu_w, power_w=power_w,
            nu0=nu_w, gamma=gamma_filt, freq_filt=filt, freq_bins=filt_idx,
            crit_lat=crit_lat, crit_lat_surf=crit_lat_surf,
            # reference fit
            nu_ref=nu_ref, gamma_ref=gamma_ref, A_ref=A_ref, B_ref=B_ref, fit_range=mode['fit_range'],
            nu_ref_err=nu_ref_err, gamma_ref_err=gamma_ref_err,
            # raw eigenfunctions
            rs=cross(ef['up'][0], ef['ut'][0]), dz=cross(ef['ud'][0], ef['uv'][0]), time_dep=td, s=s,
            **{f'{k}_ef': ef[k] for k in ef}, **{f'ef{k[1]}_arr': ef_arr[k] for k in ef_arr},
            # smoothed eigenfunctions
            **smoothed)
        row['file'] = fname
        print(f'    -> {fname}')

    # ---- summary
    plot_windows(rows, mode, nu_ref, B_ref, qty_key, fsym_used, tag, f'{fig_dir}/{tag}_windows.png')
    plot_nu_vs_t(rows, nu_ref, nu_ref_err, tag, f'{fig_dir}/{tag}_nu_vs_t.png')
    if not check_only:
        col = lambda k: np.array([r[k] for r in rows])
        fname = f'{out_dir}/{tag}_summary.npz'
        np.savez(fname, config_toml=mode['text'], git_commit=commit, dataset=ds['id'], r=data['r'],
                 family=fam, m=m, label=label, centre=col('centre'), t0=col('t0'), t1=col('t1'), n_maps=col('n_maps'),
                 nu_w=col('nu_w'), power_w=col('power_w'), freq_filt=np.array([r['filt'] for r in rows]),
                 status=col('status'), files=col('file'), meas_range=mode['meas_range'],
                 nu_ref=nu_ref, gamma_ref=gamma_ref, A_ref=A_ref, B_ref=B_ref,
                 sigma_nu_ref=s_nu, sigma_gamma_ref=s_gamma, nu_ref_err=nu_ref_err,
                 gamma_ref_err=gamma_ref_err, gamma_filter=gamma_filt, fit_range=mode['fit_range'],
                 freq_ref=freq, spec_ref=p_ref)
        print(f'summary -> {fname}')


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
def _xlim(mode):
    lo = min(mode['fit_range'][0], mode['meas_range'][0])
    hi = max(mode['fit_range'][1], mode['meas_range'][1])
    pad = 0.15 * (hi - lo)
    return lo - pad, hi + pad


def plot_reference(freq, p, mode, nu, gamma, A, B, qty_key, fsym, title, fname):
    fs, ps = np.fft.fftshift(freq), np.fft.fftshift(p)
    xlim = _xlim(mode)
    inx = (fs >= xlim[0]) & (fs <= xlim[1])
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.axvspan(*mode['fit_range'], color='0.92', zorder=0, label='fit range')
    ax.axvspan(*mode['meas_range'], color='C0', alpha=0.15, zorder=0, label='window measurement range')
    ax.plot(fs[inx], ps[inx], c='0.3', lw=1)
    ff = np.linspace(*mode['fit_range'], 1000)
    ax.plot(ff, compute_lorentz_ln(ff, nu, np.log(gamma), np.log(A), np.log(B)), c='C3',
            label=fr'$\nu$ = {nu:.1f}, $\Gamma$ = {gamma:.1f} nHz')
    ax.set_xlim(xlim)
    ax.set_ylim(0, 1.1 * ps[inx].max())
    ax.set_xlabel('frequency [nHz]')
    ax.set_ylabel(f'{p_label(qty_key, fsym)}, m = {mode["m"]}')
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'  figure -> {fname}')


def plot_windows(rows, mode, nu_ref, B_ref, qty_key, fsym, tag, fname):
    good = [r for r in rows if r['p'] is not None]
    if not good:
        return
    ncol = min(4, len(good))
    nrow = int(np.ceil(len(good) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.2 * nrow), sharex=True, squeeze=False)
    xlim = _xlim(mode)
    for ax, r in zip(axs.flat, good):
        fs, ps = np.fft.fftshift(r['freq']), np.fft.fftshift(r['p'])
        inx = (fs >= xlim[0]) & (fs <= xlim[1])
        ax.axvspan(*mode['meas_range'], color='C0', alpha=0.15, zorder=0)
        ax.axvspan(*r['filt'], color='C1', alpha=0.25, zorder=0)
        ax.plot(fs[inx], ps[inx], c='0.3', lw=1, drawstyle='steps-mid')
        ax.axhline(B_ref, c='0.6', ls=':', lw=0.8)
        ax.axvline(nu_ref, c='k', ls='--', lw=0.8)
        ax.axvline(r['nu_w'], c='C3', lw=1)
        ax.set_title(f'{r["t0"]:.2f}-{r["t1"]:.2f} ({r["status"]})', fontsize=8)
        ax.set_xlim(xlim)
        ax.set_ylim(0, 1.1 * ps[inx].max())
        ax.tick_params(labelsize=7)
    for ax in axs.flat[len(good):]:
        ax.set_visible(False)
    fig.supxlabel('frequency [nHz]', fontsize=9)
    fig.supylabel(f'{p_label(qty_key, fsym)}, m = {mode["m"]}', fontsize=9)
    fig.suptitle(f'{tag}: blue = measurement range, orange = SVD filter, red = $\\nu_w$, '
                 f'dashed = $\\nu_{{ref}}$', fontsize=9)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f'  figure -> {fname}')


def plot_nu_vs_t(rows, nu_ref, nu_ref_err, tag, fname):
    c = np.array([r['centre'] for r in rows])
    nu = np.array([r['nu_w'] for r in rows])
    if np.all(np.isnan(nu)):
        return
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.axhspan(nu_ref - nu_ref_err[0], nu_ref + nu_ref_err[1], color='0.85')
    ax.axhline(nu_ref, c='k', ls='--', lw=0.8, label=r'$\nu_{ref}$')
    ax.plot(c, nu, 'o-', c='C3', ms=4, label=r'$\nu_w$ (power weighted)')
    ax.set_xlabel('window centre [yr]')
    ax.set_ylabel('frequency [nHz]')
    ax.set_title(tag, fontsize=9)
    ax.legend(fontsize=7)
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
                    help='reference fits, window frequencies and figures only; no extraction')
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
    print(f'modes: {[md["name"] for md in modes]}; windows: '
          + ', '.join(f'{a:.2f}-{b:.2f}' for a, b in window_edges(cfg['windows'])))
    data = load_data(ds, ext)
    sym_tag = '' if ext['symmetrize'] else '_unsym'
    out_root = ensure_dir(f'{ds["output_dir"]}/{ds["id"]}_r{data["r"]:.5f}_{ext["svd_fields"]}{sym_tag}')
    fig_dir = ensure_dir(str(ds['figure_dir']))
    commit = git_commit()
    for mode in modes:
        run_mode(mode, cfg, data, out_root, fig_dir, args.check, commit)


if __name__ == '__main__':
    main()
