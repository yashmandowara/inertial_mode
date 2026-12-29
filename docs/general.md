# General tools (`scripts/general/`)

The place to start if you want a mode that is not in the paper. These scripts
read the flow maps through `read_flowmaps(map_ID)` (datasets in
[data.md](data.md)) and take their paths from
[`config.py`](data.md#paths). Each script's docstring is the
full reference for its settings; this page shows how the scripts fit together.

| Script | What it does |
|---|---|
| [`power_spectra.py`](#power_spectrapy) | latitude–frequency and frequency–m power spectra, to choose a mode's band and frequency range |
| [`power_spectrum_freqm.py`](#power_spectrum_freqmpy) | simple frequency–m power spectrum averaged over one latitude range, one depth, one dataset |
| [`power_spectrum_slices.py`](#power_spectrum_slicespy) | waterfall of 1D spectra (one per m) along a tracked branch: smoothed power and signal-to-noise, to check that a series of peaks is a real branch |
| [`power_spectrum_sh.py`](#power_spectrum_shpy) | frequency–m power of one spherical-harmonic component (e.g. l = m) of u_φ, u_θ, ζ_r and δ_h |
| [`single_mode_extraction.py`](#single_mode_extractionpy) | Extract and smooth one mode over one time span |
| [`multi_mode_extraction.py`](#multi_mode_extractionpy) | **Start here.** the same extraction for many modes in one time span, driven by a TOML file |
| [`mode_eigenfunctions.py`](#mode_eigenfunctionspy) | eigenfunctions of one mode (single- or multi-mode `.npz`) against latitude (step 6 of the workflow) |
| [`single_mode_sphere_maps.py`](#single_mode_sphere_mapspy) | maps on the sphere of an eigenfunction from `single_mode_extraction.py` or `multi_mode_extraction.py` |

Typical order:

1. `power_spectra.py`: find the ridge of the mode, its latitudes and frequency
(can be skipped if using `multi_mode_extraction.py`).
2. `single_mode_extraction.py` for one mode, or `multi_mode_extraction.py` for a
   list of modes.
3. Look at the result: `mode_eigenfunctions.py` (eigenfunctions against
   latitude) and `single_mode_sphere_maps.py` (maps on the sphere); both read
   either kind of `.npz`.

---

## `power_spectra.py`

[`scripts/general/power_spectra.py`](../scripts/general/power_spectra.py)

Power spectra of u_φ, u_θ, radial vorticity and horizontal divergence that keep
the latitude or m dependence, which the 1D spectrum used for the fits averages
away.

- **Latitude–frequency** at a chosen m: one 2×2 figure per (m, symmetry). Shows
  which latitudes a ridge occupies.
- **Frequency–m** averaged over a latitude band (low |lat| < 30°, mid 30–60°,
  high 60–75°): one 2×2 figure per (band, symmetry). Shows a family's dispersion
  across m.

`SYM_CONVENTION` groups the figures by mode symmetry (default) or by field
parity; the docstring explains the difference. Output → `FIG_DIR/power_spectra`;
filenames carry the dataset, radius and `ac_type`.

`SAVE_SPECTRA = True` also saves the full power spectra of **every depth** of the
dataset (the figures still use `DEPTH_IDX`), for u_φ, u_θ, ζ_r and δ_h and each
field parity in `SAVE_PARITIES` (`plus`, `minus`, `none`), over the whole time
series: power only, float32, one `.npy` per array, so they can be read lazily
with `np.load(..., mmap_mode='r')`:

```
SPECTRA_DIR/<dataset>_<ac_type>/r<r>/
  <q>_<parity>.npy       (nfreq, nlat, nm), frequency increasing, m = 0 … nlon/2
  <q>_<parity>_bin.npy   the same averaged over about SAVE_BIN_NHZ (8 nHz), one bin starting at 0 nHz
  meta.npz               freq, freq_bin, binned_nbins, lat, m, coverage, r, depth_index,
                         dataset, ac_type, lmmax, t_range, nt, dt, u_factor, units, git_commit
```

`<q>` is `up`, `ut`, `vort` or `div`. The parity is that of the field, not of the
mode: a mode of symmetry S = + is in `up_minus`, `ut_plus`, `vort_plus`,
`div_minus`, and S = − in the opposite ones. The bins are those of the binned
spectra in the `multi_mode_extraction.py` `.npz` files (`binning.bin_spectrum`)
when those use the whole series; a shorter `[time]` span has a coarser frequency
grid and different bins.
Size for one depth of `hmi_rda_05_new_300` with all three parities: about 3.7 GB
raw and 0.9 GB binned.

---

## `power_spectrum_freqm.py`

[`scripts/general/power_spectrum_freqm.py`](../scripts/general/power_spectrum_freqm.py)

A simpler frequency–m spectrum: one 2×2 figure (u_φ, u_θ, ζ_r, δ_h) of power
averaged over one latitude range, with m on the x axis and frequency on the y
axis. Set `DATASET`, `DEPTH_IDX` and `LAT_RANGE` (signed degrees) in the top
cell; all three go into the title and the filename. `SYM` = `'+'`/`'-'`
optionally keeps one mode symmetry (default `'none'`). Power is averaged in
frequency so that about `N_FREQ_BINS` (40) bins span `FREQ_LIM`
(`FREQ_SMOOTH = 'running'` uses a running boxcar of the same width instead; `SMOOTH_NHZ` sets the width in nHz).
`NORM_PER_M` and `SHOW_MHD_ROSSBY` normalise each m and overlay the MHD Rossby
branches of Mandal & Kosovichev (2026), for comparison with their Fig. 1.
`NORM_BAND` instead normalises each m by the maximum inside a ±`NORM_BAND_HW`
band (edges drawn in red) that tracks a prograde branch from `NORM_BAND_C0` at
the first m, searching ±`NORM_BAND_SEARCH` around a rise of `NORM_BAND_SLOPE`
per m. By default (`NORM_BAND_REF = 'up'`) the band is tracked on u_φ and used
in all four panels; with `NORM_BAND_REF = None` each panel tracks its own
(filename suffix `_each`). Output →
`FIG_DIR/power_spectra/powspec_freqm_simple_*.png`, with suffixes for the
smoothing (`_run`), normalisation (`_norm`, `_normband<HW>`) and overlay (`_mhd`).

---

## `power_spectrum_slices.py`

[`scripts/general/power_spectrum_slices.py`](../scripts/general/power_spectrum_slices.py)

The same band-averaged power as `power_spectrum_freqm.py` (same settings for
dataset, depth, latitude range and symmetry), shown as one 1D spectrum per m,
stacked vertically, for u_φ, u_θ, ζ_r and δ_h. The raw spectrum is drawn light
behind the running mean over `SMOOTH_NHZ`, and the band tracked as with
`NORM_BAND` (`NORM_BAND_REF = None`: each component its own) is drawn in red.
A branch shows up as peaks that line up from one m to the next. Two figures:
`_power` divides each m by the smoothed maximum in the band; `_snr` divides by
a running median of the smoothed power over `BG_NHZ` (signal-to-noise) and
fills the smoothed S/N above an empirical noise guide for each m, 1 +
`NOISE_SIGMA` × the robust spread (1.4826 × MAD) of that m's smoothed S/N.
`track_band` is a copy of the one in `power_spectrum_freqm.py`: keep the two
in sync. Output →
`FIG_DIR/power_spectra/powspec_slices_*_{power,snr}.png`.

---

## `power_spectrum_sh.py`

[`scripts/general/power_spectrum_sh.py`](../scripts/general/power_spectrum_sh.py)

The spherical-harmonic version of `power_spectrum_freqm.py`, with the same 2×2
layout (u_φ, u_θ, ζ_r, δ_h). Each map is gap-corrected as in `ac_type = 'old2'`
and projected onto Y_l^m over the rows observed at least `MIN_COVERAGE` of the
time; the coefficients are then Fourier transformed in time. The figure shows
the power of one component, l = m + `L_MINUS_M` (default 0, the sectoral
harmonics), against m and frequency. The parity of Y_l^m is (−1)^(l−m), so no
symmetrisation is needed. For a sectoral Rossby mode, ζ_r and u_θ are at l = m,
but u_φ is at l = m + 1 (`L_MINUS_M = 1`). `SHOW_MHD_ROSSBY` overlays the
hydrodynamic Rossby relation for that l and, for l = m, the MHD branches and
Table 1 of Mandal & Kosovichev (2026). Leakage between degrees from the
unobserved polar caps is negligible for m ≥ 16 (see the docstring for lower m).
Output → `FIG_DIR/power_spectra/powspec_sh_*_lm<L_MINUS_M>*.png`.

---

## `multi_mode_extraction.py`

[`scripts/general/multi_mode_extraction.py`](../scripts/general/multi_mode_extraction.py)

The extraction of `single_mode_extraction.py` for many modes in one time span,
with every setting in a TOML file. Example, with
all 59 modes of Table A.1 of Gizon et al. (2021):
[`mode_list_example.toml`](../scripts/general/mode_list_example.toml).

```bash
# all modes
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml
# spectra and frequencies only
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --check
# the same, also showing numpy's RuntimeWarnings
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --check --warnings
# one mode
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --only critlat_sym.m3b
# a family and a mode
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --only critlat_sym rossby.m3
```

- `--only` takes mode names (`family.label`, as in the TOML table headers) and/or
  family names (all modes of that family). Modes run in TOML order. The whole
  TOML is still checked.
- `--check` does the fits and the frequencies and writes the figure, but no
  extraction, so the ranges can be checked first.
- `--warnings` shows numpy's RuntimeWarnings, which are hidden by default. They
  are expected (division by sin θ at the poles, all-NaN rows of the padded grid).
  The filter is switched off again at the end of the run, so after `%run` it does
  not hide warnings in the rest of an IPython session.

### Workflow

```
 1. declare        2. check                      3. refine            4. extract
 ───────────       ─────────────────────         ───────────          ────────────────
 mode table   ──►  --check --only <mode>   ──►   edit the     ──►     --only <mode>
 in the TOML       look at _spectra.png          mode table           (or all modes)
                                                     │                → .npz per mode
                          ▲                          │
                          └──────────────────────────┘
                            repeat until the figure looks right
```

The examples use the repository's
[`mode_list_example.toml`](../scripts/general/mode_list_example.toml) and its mode
`critlat_sym.m5c`. Run them from the repository root, in a terminal or, with
`%run`, in IPython / Jupyter. That file writes to
`/scratch/seismo/mandowara/imode_general`; for your own runs, copy it and change
`output_dir` and `figure_dir`.

**1. Declare** the mode in a TOML file. Use `power_spectra.py` to find the
latitudes and frequency of its ridge. A complete file for one mode:

```toml
[dataset]                         # required
id = "hmi_rda_05_new_300"         # a map_ID (docs/data.md)
output_dir = "/scratch/seismo/mandowara/imode_general/efs"
figure_dir = "/scratch/seismo/mandowara/imode_general/figure"
frame = "Carrington"

[time]                            # optional; without it, the whole series
time_start = 2010.0               # maps with time_start <= t < time_end
time_end = 2027.0

# [extraction]                    # optional; defaults in the script docstring
# filter_halfwidth_linewidths = 1.0

[critlat_sym]                     # a mode family
symmetry = "symmetric"
svd_latitude_range_deg = [-75.0, 75.0]

[critlat_sym.m5c]                 # one mode of the family
component = "phi"
latitude_band_deg = [37.5, 52.5]
fit_range_nhz = [-281, -205]
filter_range_nhz = [-269, -221]   # optional
```

The tables (the script docstring lists every key with its default):

| Table | Contents |
|---|---|
| `[dataset]` | `id` (a `map_ID`), `output_dir`, `figure_dir`, `frame` (`"Carrington"`); optional `carrington_rotation_nhz` (frame rate, default 456 nHz, used only for the critical latitude), `depth_index`, `vortdiv` (`"computed"` from the flow maps with `lmmax`, or `"stored"`: the [stored LCT maps](data.md#vorticity-and-divergence), lmmax 35; default `"auto"` = stored for `hmi_lct_*`). A mode with m > lmmax (12 on the GONG grid) is skipped with a warning; latitudes without data (beyond ±67.5° for GONG) are left out of the band average and the SVD |
| `[time]` | optional: `time_start`, `time_end` (decimal years); the maps with `time_start` ≤ t < `time_end`. A missing key (or table) means the start (end) of the data |
| `[extraction]` | optional: `svd_fields`, `symmetrize`, `ac_type`, `lmmax`, `filter_halfwidth_linewidths`, `l_cutoff`, `n_samples`, `lat_valid_deg`, `n_mc_fit`, `normalize_range_nhz`, `fit_smooth_nbins`, `fit_init`, `fit_tol` |
| `[<family>]` | any other table is a mode family: `symmetry` (`"symmetric"` / `"antisymmetric"`), and defaults for `component`, `latitude_band_deg`, `svd_latitude_range_deg`, `svd_fields`, `normalize_range_nhz`, `fit_smooth_nbins` |
| `[<family>.m<m>]` | one mode: `component`, `fit_range_nhz`, optional `filter_range_nhz`, `fit_init`, `fit_tol` (mode only, not in the family), and overrides of the family defaults. Further modes of the same m: `m4b`, `m4c`, ... |

A mode is given by `symmetry` (per family), `component` and the latitude band
(instead of `comp`). Relative paths are relative to the TOML file; a family
without mode tables is skipped; frequencies are in nHz, in the Carrington frame.

The keys of a mode table, in the order they are used:

| Key | | Use |
|---|---|---|
| `component` | required (here or in the family) | `phi`, `theta`, `vorticity` or `divergence`: the 1D target spectrum. Its parity follows from the family `symmetry` (a symmetric mode has u_θ⁺, u_φ⁻, ζ⁺, δ⁻) |
| `latitude_band_deg` | required (here or in the family) | `[lo, hi]`, signed: grid latitudes averaged into the 1D spectrum; latitudes without data are left out (the log lists them) |
| `fit_range_nhz` | required | **Fit.** A Lorentzian is fitted to the 1D spectrum in `[lo, hi]` → mode frequency ν₀, linewidth Γ (FWHM), amplitude A, background B. Include some background on both sides of the peak; the log warns if ν₀ lies within Γ of an edge. Γ is bounded below by 2 frequency bins and the fit starts at the maximum of the smoothed spectrum, so a one-bin spike does not capture it; the log warns if Γ ends at that bound |
| `fit_smooth_nbins` | optional (here, in the family or in `[extraction]`; default 1 = off) | **Fit.** Odd N: the 1D spectra are smoothed by a running mean over N frequency bins before the fits, and the model is the Lorentzian smoothed the same way, so Γ is not broadened. The spectrum is padded by (N−1)/2 bins beyond `fit_range_nhz`, so the ends of the fit range have no edge effect. The smoothed bins are correlated, so the Hessian errors are not used (`sigma_*` = NaN): the errors come from the Monte Carlo (`n_mc_fit`), in which each realisation is smoothed and refitted. The filter, ν_max and the extraction use the raw spectrum, but the default filter ν₀ ± Γ follows the fit. Keep N × bin width below Γ (the log warns otherwise); the figure shows the smoothed spectrum in blue |
| `fit_init` | optional (here or in `[extraction]`, not in the family; default `[nan, nan, nan, nan]`) | **Fit.** Starting `[ν₀, Γ, A, B]` of the target fit, in linear units as the log prints them (A, B in the power units of the target component). `nan` keeps the automatic value, which is the previous behaviour: maximum of the smoothed spectrum, 20 nHz, max − median, median. ν₀ must lie in `fit_range_nhz`; Γ, A, B > 0; a Γ below the 2-bin floor is raised to it. A start does not confine the fit: to keep it on one peak, narrow `fit_range_nhz` |
| `fit_tol` | optional (here or in `[extraction]`, not in the family; default `1e-14`, the previously used value) | **Fit.** `ftol` of L-BFGS-B (relative change of the likelihood at which it stops; `gtol` stays 1e-10) for all fits of the mode and the MC refits |
| `filter_range_nhz` | optional | **Filter.** The SVD filter `[lo, hi]`, used as given; without it, ν₀ ± `filter_halfwidth_linewidths` × Γ. Set it when Γ is poor or the default filter reaches a neighbouring mode. Short spans need it more: the resolution is 1/T, 2.1 nHz for 15 years but 6.3 nHz for 5. The script warns if ν₀ falls outside it. Since the fit is then not used, the mode frequency is ν_max, the highest bin of the target spectrum inside the filter: the figure marks it, the log prints it, and the critical latitude uses it. The example TOML sets it for `critlat_sym.m5b`, `critlat_sym.m5c` and `critlat_anti.m6b` |
| `svd_fields` | optional (here or in the family) | `"vel"` (SVD of u_φ, u_θ) or `"vortdiv"` (of divergence, vorticity); overrides the `[extraction]` default for this mode. The output folder name contains it, so `vel` and `vortdiv` modes of one TOML go to two folders |
| `normalize_range_nhz` | optional (here, in the family or in `[extraction]`) | `[lo, hi]`: band of the per-latitude median used for the bottom row of `_spectra.png`. Default: the plotted window minus the fit range and the filter, at least 50 nHz on each side. A mode-free band, e.g. `[300, 500]`, puts all modes on one scale, but at high latitudes the background there is lower than near the mode. Figure only |
| `svd_latitude_range_deg` | required (here or in the family) | **Extraction.** `[lo, hi]`, signed: latitudes of the SVD. Latitudes without data are left out. All four fields are projected onto its time dependence and smoothed as in `single_mode_extraction.py`; one `.npz` per mode |

**2. Check** the mode (about 1–2 min, no extraction):

In the command line:

```bash
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --check --only critlat_sym.m5c
```

In interactive Python (IPython / Jupyter):

```python
%run scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --check --only critlat_sym.m5c
```

A mistake in the TOML stops the run at once, before any data are read; the
message names the table and key (see step 1).
Otherwise the log prints the fit and the filter, and writes
`<figure_dir>/<id>_critlat_sym_m5c_spectra.png` (a file, not shown inline). One
column per field: target, other velocity component, vorticity/divergence.

- top: 1D spectrum, fit range (grey), Lorentzian fit ν₀ (red; in the target panel with the MC
  errors on ν₀ and Γ), smoothed spectrum if `fit_smooth_nbins` > 1 (blue), SVD filter (orange);
  with a hand-set filter, also ν_max (orange dashed, target panel)
- middle: latitude–frequency power at this m (darker = more power), averaging
  latitudes (blue dashed), SVD filter (orange)
- bottom: the same power divided, at each latitude, by its median in the
  normalisation band (green in the top row), on a fixed 0–8 scale. The band is
  `normalize_range_nhz` if set, else the plotted window minus the fit range and
  the filter, at least 50 nHz on each side (the window widens if needed); the log prints its number of bins and warns below 20

Checking several modes in one run (`--only critlat_sym`, or `--check` alone) is
faster than one run per mode: the maps are loaded only once.

**3. Refine** the mode table from the figure and the log, then repeat step 2:

| What you see | Change |
|---|---|
| the ridge in the latitude–frequency map lies outside the blue dashed lines | `latitude_band_deg` |
| the Lorentzian does not follow the peak, or B ≈ 0 | `fit_range_nhz` (narrower or wider, to include some background on both sides) |
| Γ is about one frequency bin (a single spike) or much wider than the peak | `filter_range_nhz` (the filter then no longer depends on Γ) |
| the orange filter lines reach a neighbouring mode | `filter_range_nhz` |
| the fitted ν sits at the edge of the fit range (the log warns) | `fit_range_nhz` |
| the other velocity component (or vorticity) has the clearer peak | `component` |
| "WARNING: no frequency bin inside the filter" | `filter_range_nhz` |

**4. Extract**: the same command without `--check`. Each mode writes one `.npz`,
which also stores the mode's part of the TOML (`config_toml`).

In the command line:

```bash
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --only critlat_sym.m5c     # one mode
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --only critlat_sym         # a family
python scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml                            # all modes
```

In interactive Python (IPython / Jupyter):

```python
%run scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --only critlat_sym.m5c     # one mode
%run scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml --only critlat_sym         # a family
%run scripts/general/multi_mode_extraction.py scripts/general/mode_list_example.toml                            # all modes
```

**5. Use the output.** Each mode gives one archive,
`<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/<id>_<family>_<label>_t<start>-<end>.npz`,
e.g. `hmi_rda_05_new_300_critlat_sym_m5c_t2010.33-2025.54.npz`. Open it with
`d = np.load(path)` and read a key with `d['nu0']` (`d.files` lists all keys;
strings and scalars come back as 0-d arrays, `d['label'].item()`). Its contents:

| Key | Content |
|---|---|
| **Settings** | |
| `config_toml` | the mode's part of the TOML (text before the first table, `[dataset]`, `[time]`, `[extraction]`, its family and mode tables, with comments); a valid TOML for this one mode, so the run can be repeated from it |
| `git_commit` | commit of the code that wrote the file |
| `dataset`, `r`, `frame` | `map_ID`, radius (R☉) and frame of the flow maps |
| `family`, `label`, `mode_name`, `m` | the mode: TOML family, table name (e.g. `m5c`), `family.label`, azimuthal order |
| `component`, `y_1d` | target component and the label of its spectrum (e.g. `$P_{\phi}^-$`) |
| `mode_symmetry` | `symmetric` or `antisymmetric`, of the radial vorticity about the equator; the parities follow from it (symmetric: u_θ⁺, u_φ⁻, ζ⁺, δ⁻; antisymmetric: the opposite), none applied if `symmetrize` is false |
| `svd_fields`, `symmetrize`, `ac_type`, `l_cutoff`, `lmmax`, `vortdiv_source` | extraction settings; `vortdiv_source`: `computed` or `stored` vorticity and divergence |
| `lat`, `lon`, `colat_rad` | grid (deg; colatitude in rad), pole to pole |
| `lat_data`, `lat_band`, `lat_svd` | boolean masks over `lat`: latitudes with data in the span; latitudes averaged into the 1D spectra; latitudes of the SVD. Both bands are the TOML ranges restricted to `lat_data` |
| `lat_band_range`, `lat_svd_range` | `latitude_band_deg`, `svd_latitude_range_deg` as requested |
| **Time span and spectrum** | |
| `time_span`, `t`, `t_range` | the span from the TOML, the map times used (decimal years), first and last map |
| `freq`, `spec_up`, `spec_ut`, `spec_uv`, `spec_ud` | frequencies (nHz) and the 1D power spectra of the span of all four fields (u_φ, u_θ, vorticity, divergence), at the parities of the mode symmetry, averaged over `latitude_band_deg`; `component` is the target. Only the target's fit is stored; the other fits are in the log and the figure |
| `binned_freq`, `binned_spectrum_1d`, `binned_nbins` | the target spectrum binned in frequency to about 8 nHz: `binned_nbins` raw bins per bin (4 = 8.4 nHz for 15 years; 1 for spans shorter than about 6 years), frequencies sorted and one bin starting at 0 nHz, incomplete end bins dropped. `binned_freq`: bin centres (nHz, increasing); `binned_spectrum_1d`: the raw latitude-band average the fit starts from (not the boxcar smoothing of `fit_smooth_nbins`). Missing in older files. The spectra at every latitude and m are saved by `power_spectra.py` (`SAVE_SPECTRA`) over the whole series, with the same bin edges when the time span is the whole series; older files also have `binned_spectrum_2d` (n_bins, nlat), power at this m against latitude |
| **Fit** (Lorentzian, on the span) | |
| `nu0`, `gamma`, `A`, `B` | peak frequency, linewidth (FWHM), amplitude, background (names as in `single_mode_extraction.py`) |
| `sigma_nu0`, `sigma_gamma` | errors from the fit's Hessian (NaN if `fit_smooth_nbins` > 1) |
| `nu_err`, `gamma_err` | Monte Carlo errors, [lower, upper] (NaN if `n_mc_fit` = 0). The refits use the optimiser, Γ floor and tolerance of the fit (before this change, N = 1 used BFGS without the floor, so N = 1 errors differ slightly from older files) |
| `fit_range`, `fit_smooth_nbins`, `fit_init`, `fit_tol` | `fit_range_nhz`; the boxcar width of the fit (1 = none); the starting `[ν₀, Γ, A, B]` (nan = automatic) and tolerance (the last three are missing in older files) |
| **Filter** | |
| `freq_filt`, `freq_bins`, `filter_from_toml`, `nu_max` | SVD filter [lo, hi] (nHz), the frequency bins inside it, whether it came from `filter_range_nhz`, and the highest bin of the target spectrum inside it (the mode frequency when `filter_from_toml`) |
| `crit_lat`, `crit_lat_surf` | critical latitude at the radius `r` and at the surface, of `nu_max` if `filter_from_toml`, else of `nu0` |
| **Raw eigenfunctions** (X = `up`, `ut`, `uv`, `ud`: u_φ, u_θ, radial vorticity ζ, horizontal divergence δ) | |
| `time_dep`, `s` | complex time dependence from the SVD and the singular values |
| `X_ef` | complex eigenfunction of X as a function of latitude (projection onto `time_dep`), on the full grid `lat`, NaN where there is no data |
| `efp_arr`, `eft_arr`, `efv_arr`, `efd_arr` | the same projection at every time step |
| `rs`, `dz` | longitude-averaged products ⟨u_φ u_θ⟩ (horizontal Reynolds stress) and ⟨δ ζ⟩ |
| **Smoothed eigenfunctions** (Legendre projection, l ≤ `l_cutoff`, matching parity; NaN beyond `lat_valid_deg`) | |
| `X_sm`, `X_sm2d` | smoothed eigenfunction (complex, vs latitude) and its real map on (lat, lon) |
| `X_err_r`, `X_err_i` | error of its real and imaginary part (Monte Carlo over the discarded l) |
| `rs_sm`, `rs_sm2d`, `rs_err`; `dz_sm`, `dz_sm2d`, `dz_err` | the same for the two products |
| `l_arr`, `fl_X`, `fl_rs`, `fl_dz`, `mask` | degrees l, Legendre coefficients, and the mask of the l kept |

**6. Plot the eigenfunctions** of one mode:

- [`mode_eigenfunctions.py`](../scripts/general/mode_eigenfunctions.py): u_φ, u_θ,
  vorticity and divergence against latitude, raw and smoothed →
  `FIG_DIR/eigenfunctions_1d/<file stem>.png`
- [`single_mode_sphere_maps.py`](#single_mode_sphere_mapspy): the same four on
  the sphere (north, equator, south views) →
  `FIG_DIR/eigenfunctions_sphere/<file stem>.png`

In the command line:

```bash
python scripts/general/mode_eigenfunctions.py /scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_critlat_sym_m2_t2010.33-2025.54.npz
python scripts/general/single_mode_sphere_maps.py /scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_critlat_sym_m2_t2010.33-2025.54.npz
```

In interactive Python (IPython / Jupyter):

```python
%run scripts/general/mode_eigenfunctions.py /scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_critlat_sym_m2_t2010.33-2025.54.npz
%run scripts/general/single_mode_sphere_maps.py /scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_critlat_sym_m2_t2010.33-2025.54.npz
```





### Output

```
<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/
    <id>_<family>_<label>_t<start>-<end>.npz     one per mode; <start>-<end> = first and last map used
<figure_dir>/<id>_<family>_<label>_spectra.png   figure of step 2 of the workflow
```

The figure is described in step 2 and the `.npz` contents in step 5 of the
[workflow](#workflow).

## `single_mode_sphere_maps.py`

[`scripts/general/single_mode_sphere_maps.py`](../scripts/general/single_mode_sphere_maps.py)

Orthographic (cartopy) maps of the four eigenfunctions in one `.npz` from
`single_mode_extraction.py` or `multi_mode_extraction.py`, as a snapshot Re[f(lat) exp(i(m lon − `PHASE`))]:
u_φ, u_θ, radial vorticity and horizontal divergence, with the flow
(`SHOW_FLOW`) as streamlines and the critical latitudes marked. One row per
view (`VIEWS`: north, equatorial, south), raw or smoothed (`SMOOTHED`).

Set `EF_FILE` (or give the file as the first argument), or leave it `None` for
the newest single-mode file under
`OUTPUT_ROOT/eigenfunctions_general`. `--saturate` (or `SATURATE`) sets the colour
limit of each column, in order u_φ, u_θ, ζ, δ (m/s, 1/s); `None` keeps the default,
max |f| of that field:

```bash
python scripts/general/single_mode_sphere_maps.py <file>.npz --saturate 5 2 None None
```

Output → `FIG_DIR/eigenfunctions_sphere/<file stem>.png`.

## `mode_eigenfunctions.py`

[`scripts/general/mode_eigenfunctions.py`](../scripts/general/mode_eigenfunctions.py)

u_φ, u_θ, radial vorticity and horizontal divergence of one mode against
latitude: raw SVD projection (points) and Legendre-smoothed (line, ±1σ band),
real and imaginary parts, critical latitude marked. Reads a `.npz` from either
extraction script, given as the first argument (or `NPZ_FILE`). Output →
`FIG_DIR/eigenfunctions_1d/<file stem>.png`.


---

## `single_mode_extraction.py`

[`scripts/general/single_mode_extraction.py`](../scripts/general/single_mode_extraction.py)

Extraction (as in `paper/modes_extraction.py`) and Legendre smoothing (as in
`paper/modes_smoothing_and_errors.py`) of one mode, chosen by `m`, `comp` and a
frequency range, over the full series or a chosen `TIME_RANGE`. See also the
[README quickstart](../README.md#3-extract-a-mode).

Workflow (settings cell):

1. Set `m`, `comp`, `FREQ_FIT_RANGE`, `TIME_RANGE` (`None` = full series),
   `SVD_FIELDS` and `SYMMETRIZE`. `VORTDIV` is the `vortdiv` of
   `multi_mode_extraction.py` (`'auto'`: stored vorticity and divergence for
   `hmi_lct_*`, computed otherwise; saved as `vortdiv_source`).
2. Either fit a Lorentzian to the 1D target spectrum (`DO_FIT = True`) or give
   the peak `NU0` and linewidth `GAMMA` by hand. `FIT_SMOOTH_NBINS` (odd, 1 =
   off) smooths the spectrum before the fit, as `fit_smooth_nbins` of
   `multi_mode_extraction.py`; the errors then come from the MC only.
   `FIT_INIT` and `FIT_TOL` are the `fit_init` and `fit_tol` of that script
   (`FIT_TOL` sets the N > 1 fit and the MC refits; the N = 1 fit uses BFGS).
3. With `SHOW_SPECTRUM = True` the spectra are plotted before the slow
   extraction: the 1D target spectrum (with the fit, or `NU0` marked) and the
   spectra of the SVD pair in the same band. Check them, then run the rest.

### The `comp` keyword

Three characters, e.g. `'hp-'`, `'lt+'`:

| Position | Meaning | Values |
|---|---|---|
| `comp[0]` | latitude band of the 1D target spectrum | `'h'` 60–75°, `'m'` 30–60°, `'l'` 0–15° |
| `comp[1]` | quantity of the target spectrum | `'p'` u_φ, `'t'` u_θ, `'v'` radial vorticity, `'d'` divergence |
| `comp[2]` | parity of that quantity's equatorial symmetrisation | `'+'` or `'-'` |

The band also sets the latitudes the SVD is done on: `'h'` ±80°, `'m'` ±72.5°,
`'l'` ±60°.

**Mode symmetry.** "Symmetric" and "antisymmetric" refer to the radial
vorticity of the mode about the equator. A symmetric mode has u_θ and vorticity
symmetric (+), u_φ and divergence antisymmetric (−); an antisymmetric mode has
the opposite. So `comp` = `'t+'`, `'v+'`, `'p-'` or `'d-'` means a symmetric mode,
and the other four combinations an antisymmetric one. For example
`'hp-'` is a symmetric high-latitude mode seen in u_φ, and `'lt+'` a symmetric
equatorial (Rossby) mode seen in u_θ.

`comp` sets the target spectrum, the SVD latitude range and the mode symmetry.
It does **not** choose the fields the SVD is done on; `SVD_FIELDS` does.

### `SVD_FIELDS` and `SYMMETRIZE`

- `SVD_FIELDS = 'vel'` (default): the time dependence comes from the SVD of u_φ
  and u_θ; `'vortdiv'`: of divergence and vorticity. All four fields are then
  projected onto that one time dependence, so they share one phase.
- `SYMMETRIZE = True` (default): fields are (anti)symmetrised about the equator
  before the Fourier transform, and the smoothing keeps only the l of matching
  parity. `False`: unsymmetrised throughout; `comp[2]` then only sets the
  nominal `mode_symmetry`.

### Output

```
OUTPUT_ROOT/eigenfunctions_general/<dataset>_r<radius>_<SVD_FIELDS>[_unsym]/
    <dataset>_<m>_<comp>_<nu0>_t<t0>-<t1>.npz
```

`<t0>-<t1>` is the time span actually used. The file holds the raw and smoothed
eigenfunctions of u_φ, u_θ, divergence and vorticity, the products
`rs = <u_φ u_θ>` and `dz = <δ ζ>`, the fit and the settings; the docstring lists
the keys. The mode is described by `m`, `comp`, `mode_name` (= `comp`),
`component` and `mode_symmetry`, as in the `multi_mode_extraction.py` output, so
both plotting scripts read either kind of file.
