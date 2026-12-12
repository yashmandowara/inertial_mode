# General tools (`scripts/general/`)

The place to start if you want a mode that is not in the paper. These scripts
read the flow maps through `read_flowmaps(map_ID)` (datasets in
[data.md](data.md)) and take their paths from
[`config.py`](../src/inertial_mode/config.py). Each script's docstring is the
full reference for its settings; this page shows how the scripts fit together.

| Script | What it does |
|---|---|
| [`power_spectra.py`](#power_spectrapy) | latitude–frequency and frequency–m power spectra, to choose a mode's band and frequency range |
| [`single_mode_extraction.py`](#single_mode_extractionpy) | **Start here.** Extract and smooth one mode over one time span |
| [`multi_mode_extraction.py`](#multi_mode_extractionpy) | the same extraction for many modes in one time span, driven by a TOML file |
| [`mode_eigenfunctions.py`](#workflow) | eigenfunctions of one mode from `multi_mode_extraction.py` against latitude (step 6 of the workflow) |
| [`single_mode_sphere_maps.py`](#single_mode_sphere_mapspy) | maps on the sphere of an eigenfunction from `single_mode_extraction.py` |

Typical order:

1. `power_spectra.py`: find the ridge of the mode, its latitudes and frequency.
2. `single_mode_extraction.py` for one mode, or `multi_mode_extraction.py` for a
   list of modes.
3. `single_mode_sphere_maps.py` to look at the result.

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
parity; the docstring explains the difference. Output → `FIG_DIR/power_spectra`.

## `single_mode_extraction.py`

[`scripts/general/single_mode_extraction.py`](../scripts/general/single_mode_extraction.py)

Extraction (as in `paper/modes_extraction.py`) and Legendre smoothing (as in
`paper/modes_smoothing_and_errors.py`) of one mode, chosen by `m`, `comp` and a
frequency range, over the full series or a chosen `TIME_RANGE`. See also the
[README quickstart](../README.md#3-extract-a-mode).

Workflow (settings cell):

1. Set `m`, `comp`, `FREQ_FIT_RANGE`, `TIME_RANGE` (`None` = full series),
   `SVD_FIELDS` and `SYMMETRIZE`.
2. Either fit a Lorentzian to the 1D target spectrum (`DO_FIT = True`) or give
   the peak `NU0` and linewidth `GAMMA` by hand.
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

The mode symmetry follows from `comp`: u_θ or vorticity even (`'t+'`, `'v+'`),
or u_φ or divergence odd (`'p-'`, `'d-'`), means an equatorially symmetric mode
(`sym = '+'`); the other four combinations mean an antisymmetric one. For example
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
  parity. `False`: unsymmetrised throughout; `comp[2]` then only sets the mode
  label, and the stored `sym_p`, `sym_t` are `'none'`.

### Output

```
OUTPUT_ROOT/eigenfunctions_general/<dataset>_r<radius>_<SVD_FIELDS>[_unsym]/
    <dataset>_<m>_<comp>_<nu0>_t<t0>-<t1>.npz
```

`<t0>-<t1>` is the time span actually used. The file holds the raw and smoothed
eigenfunctions of u_φ, u_θ, divergence and vorticity, the products
`rs = <u_φ u_θ>` and `dz = <δ ζ>`, the fit and the settings; the docstring lists
the keys.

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

**1. Declare** the mode: add a table to the TOML. Use `power_spectra.py` to find
the latitudes and frequency of its ridge. The keys are explained in
[TOML layout](#toml-layout).

```toml
[critlat_sym.m5c]
component = "phi"
fit_range_nhz = [-281, -205]
window_measurement_range_nhz = [-257, -233]
latitude_band_deg = [37.5, 52.5]
```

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
message names the table and key (see [TOML layout](#toml-layout)).
Otherwise the log prints the fit and the filter, and a figure is written to
`figure_dir`: `..._critlat_sym_m5c_spectra.png`. It is saved as a file, not
shown inline.

**3. Refine** the mode table from the figure and the log, then repeat step 2:

| What you see | Change |
|---|---|
| the ridge in the latitude–frequency map lies outside the blue dashed lines | `latitude_band_deg` |
| the Lorentzian does not follow the peak, or B ≈ 0 | `fit_range_nhz` (narrower or wider, to include some background on both sides) |
| Γ_ref is about one frequency bin (a single spike) or much wider than the peak | `filter_range_nhz` (the filter then no longer depends on Γ_ref) |
| the orange filter lines reach a neighbouring mode | `filter_range_nhz` |
| ν_w is pulled away from the peak | `window_measurement_range_nhz` |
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
`d = np.load(path)` and read a key with `d['nu_w']` (`d.files` lists all keys;
strings and scalars come back as 0-d arrays, `d['label'].item()`). Its contents:

| Key | Content |
|---|---|
| **Settings** | |
| `config_toml` | the mode's part of the TOML (text before the first table, `[dataset]`, `[time]`, `[extraction]`, its family and mode tables, with comments); a valid TOML for this one mode, so the run can be repeated from it |
| `git_commit` | commit of the code that wrote the file |
| `dataset`, `r`, `frame` | `map_ID`, radius (R☉) and frame of the flow maps |
| `family`, `label`, `m` | the mode: TOML family, table name (e.g. `m5c`) and azimuthal order |
| `component`, `parity`, `mode_symmetry`, `y_1d` | target component, parity of its spectrum, mode symmetry, and the spectrum's label (e.g. `$P_{\phi}^-$`) |
| `svd_fields`, `symmetrize`, `ac_type`, `sym`, `sym_p`, `sym_t`, `l_cutoff`, `lmmax` | extraction settings; `sym_p`, `sym_t` are the parities used for u_φ and u_θ |
| `lat`, `lon`, `colat_rad` | grid (deg; colatitude in rad), pole to pole |
| `lat_band`, `lat_lims` | latitudes averaged into the 1D spectrum; latitudes of the SVD |
| **Time span and spectrum** | |
| `time_span`, `t`, `t_range` | the span from the TOML, the map times used (decimal years), first and last map |
| `freq_w`, `spec_w` | frequencies (nHz) and 1D target power spectrum of the span |
| **Fit** (Lorentzian, on the span) | |
| `nu_ref`, `gamma_ref`, `A_ref`, `B_ref` | peak frequency, linewidth (FWHM), amplitude, background |
| `sigma_nu_ref`, `sigma_gamma_ref` | errors from the fit's Hessian |
| `nu_ref_err`, `gamma_ref_err` | Monte Carlo errors, [lower, upper] (NaN if `n_mc_fit` = 0) |
| `fit_range` | `fit_range_nhz` |
| **Frequency and filter** | |
| `nu_w`, `power_w`, `meas_range` | power-weighted frequency, power above the background, `window_measurement_range_nhz` |
| `nu0`, `gamma` | = `nu_w`, `gamma_ref` (names of `single_mode_extraction.py`) |
| `freq_filt`, `freq_bins`, `filter_from_toml` | SVD filter [lo, hi] (nHz), the frequency bins inside it, and whether it came from `filter_range_nhz` |
| `crit_lat`, `crit_lat_surf` | critical latitude of `nu_w` at the radius `r` and at the surface |
| **Other velocity component** (comparison only) | |
| `component_alt`, `y_1d_alt` | which component, label of its spectrum |
| `spec_w_alt`, `nu_ref_alt`, `gamma_ref_alt`, `A_ref_alt`, `B_ref_alt`, `nu_w_alt`, `power_w_alt` | its spectrum, fit and power-weighted frequency, as above |
| **Raw eigenfunctions** (X = `up`, `ut`, `uv`, `ud`: u_φ, u_θ, radial vorticity ζ, horizontal divergence δ) | |
| `time_dep`, `s` | complex time dependence from the SVD and the singular values |
| `X_ef` | complex eigenfunction of X as a function of latitude (projection onto `time_dep`) |
| `efp_arr`, `eft_arr`, `efv_arr`, `efd_arr` | the same projection at every time step |
| `rs`, `dz` | longitude-averaged products ⟨u_φ u_θ⟩ (horizontal Reynolds stress) and ⟨δ ζ⟩ |
| **Smoothed eigenfunctions** (Legendre projection, l ≤ `l_cutoff`, matching parity; zero beyond `lat_valid_deg`) | |
| `X_sm`, `X_sm2d` | smoothed eigenfunction (complex, vs latitude) and its real map on (lat, lon) |
| `X_err_r`, `X_err_i` | error of its real and imaginary part (Monte Carlo over the discarded l) |
| `rs_sm`, `rs_sm2d`, `rs_err`; `dz_sm`, `dz_sm2d`, `dz_err` | the same for the two products |
| `l_arr`, `fl_X`, `fl_rs`, `fl_dz`, `mask` | degrees l, Legendre coefficients, and the mask of the l kept |

**6. Plot the eigenfunctions** of one mode with
[`mode_eigenfunctions.py`](../scripts/general/mode_eigenfunctions.py): u_φ, u_θ,
vorticity and divergence against latitude, raw and smoothed. Output:
`FIG_DIR/eigenfunctions_1d/<file stem>.png`.

In the command line:

```bash
python scripts/general/mode_eigenfunctions.py /scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_critlat_sym_m2_t2010.33-2025.54.npz
```

In interactive Python (IPython / Jupyter):

```python
%run scripts/general/mode_eigenfunctions.py /scratch/seismo/mandowara/imode_general/efs/hmi_rda_05_new_300_r0.99725_vel/hmi_rda_05_new_300_critlat_sym_m2_t2010.33-2025.54.npz
```

Checking several modes in one run (`--only critlat_sym`, or `--check` alone) is
faster than one run per mode: the maps are loaded only once.

### TOML layout

The docstring has the full key list with defaults. In short:

| Table | Contents |
|---|---|
| `[dataset]` | `id` (a `map_ID`), `output_dir`, `figure_dir`, `frame` (`"Carrington"`); optional `carrington_rotation_nhz` (frame rate, default 456 nHz, used only for the critical latitude), `depth_index` |
| `[time]` | optional: `time_start`, `time_end` (decimal years); the maps with `time_start` ≤ t < `time_end`, used for everything (fit, ν_w, filter, SVD). A missing key (or table) means the start (end) of the data |
| `[extraction]` | optional: `svd_fields`, `symmetrize`, `ac_type`, `lmmax`, `filter_halfwidth_linewidths`, `l_cutoff`, `n_samples`, `lat_valid_deg`, `n_mc_fit` |
| `[<family>]` | any other table is a mode family: `symmetry` (`"symmetric"` / `"antisymmetric"`), and defaults for `component`, `latitude_band_deg`, `svd_latitude_range_deg` |
| `[<family>.m<m>]` | one mode: `component`, `fit_range_nhz`, `window_measurement_range_nhz`, optional `filter_range_nhz`, and overrides of the family defaults. Further modes of the same m: `m4b`, `m4c`, ... |

Instead of `comp`, a mode is given by `symmetry` (of the mode, per family),
`component` (`phi`, `theta`, `vorticity`, `divergence`) and the latitude band;
the parity of the target spectrum follows from the two. Relative paths are
relative to the TOML file. A family without mode tables is skipped.

The keys of a mode table:

| Key | | Meaning |
|---|---|---|
| `component` | required (here or in the family) | `phi`, `theta`, `vorticity` or `divergence`: the 1D target spectrum. Its parity follows from the family `symmetry` (a symmetric mode has u_θ⁺, u_φ⁻, ζ⁺, δ⁻) |
| `fit_range_nhz` | required | `[lo, hi]`: range of the Lorentzian fit to the target spectrum → ν_ref, Γ_ref, A, B |
| `window_measurement_range_nhz` | required | `[lo, hi]`: range in which ν_w, the power-weighted frequency of the same spectrum, is measured |
| `filter_range_nhz` | optional | `[lo, hi]`: the SVD filter, used as given. Without it the filter is ν_w ± `filter_halfwidth_linewidths` × Γ_ref |
| `latitude_band_deg` | required (here or in the family) | `[lo, hi]`, signed: grid latitudes averaged into the 1D spectrum |
| `svd_latitude_range_deg` | required (here or in the family) | `[lo, hi]`, signed: latitudes the SVD is done on |

All frequencies are in nHz, in the Carrington frame. Set `filter_range_nhz` when
the fitted Γ_ref is poor or the default filter would reach a neighbouring mode;
the example TOML does this for `critlat_sym.m5b`, `critlat_sym.m5c` and
`critlat_anti.m6b`. A hand-set filter does not follow ν_w, so the script warns if
ν_w falls outside it. (`reference_linewidth_nhz`, which set Γ for the filter, was
removed; a TOML that still has it stops with a message.)

### What it does for each mode

Only the maps of the time span (`[time]`) are used, for everything: mode
frequencies change with time, so a fit to the whole series would not describe the
chosen period.

1. **Fit.** A Lorentzian is fitted to the 1D target spectrum of the time span in
   `fit_range_nhz` → ν_ref, Γ_ref, A, B.
2. **Frequency.** The power-weighted frequency of the same spectrum in
   `window_measurement_range_nhz`: ν_w = Σ P ν / Σ P, with power above the
   fitted background E_w = max(Σ (P − B) Δν, 0).
3. **Filter.** The SVD filter is `filter_range_nhz` if the mode sets it, else
   ν_w ± `filter_halfwidth_linewidths` × Γ_ref.
4. **Extraction and smoothing** as in `single_mode_extraction.py`; one `.npz` per
   mode.

The frequency resolution is 1/T, e.g. 2.1 nHz for 15 years but 6.3 nHz for 5
years, so in a short span the fit has fewer bins and Γ_ref is less reliable; set
`filter_range_nhz` then.

Steps 1 and 2 are also done for the **other velocity component** of the same mode
symmetry (u_θ for a u_φ or divergence target, u_φ for a u_θ or vorticity target),
for comparison only: it does not change the filter, and a failed fit only gives a
warning. The log prints both fits (ν, Γ, amplitude A, background B). If the
other component has the clearer peak, set `component` in that mode's table.
The power is computed once per field and parity and reused by the following
modes.

### Output

```
<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/
    <id>_<family>_<label>_t<start>-<end>.npz     one per mode; <start>-<end> = first and last map used
<figure_dir>/<id>_<family>_<label>_spectra.png     target | other component | remaining two fields
```

- `_spectra.png` (2×4), all for the time span: one column per field, the target,
  the other velocity component and the remaining two fields (vorticity and
  divergence for a velocity target, at the parity of the mode symmetry; their fits
  are drawn but not stored). Top, the 1D spectra with the fit range, measurement
  range, SVD filter edges, the Lorentzian fits and ν_w (red dashed); bottom, the
  latitude–frequency power at this m (greyscale, darker = more power), with the
  averaging latitudes (blue dashed) and the SVD filter (orange); the colour scale
  is set by |lat| ≤ 75°, since the polar rows are noisy.

The contents of the `.npz` are listed in [step 5 of the workflow](#workflow).

## `single_mode_sphere_maps.py`

[`scripts/general/single_mode_sphere_maps.py`](../scripts/general/single_mode_sphere_maps.py)

Orthographic (cartopy) maps of the four eigenfunctions in one `.npz` from
`single_mode_extraction.py`, as a snapshot Re[f(lat) exp(i(m lon − `PHASE`))]:
u_φ, u_θ, horizontal divergence and radial vorticity, with the flow
(`SHOW_FLOW`) as streamlines and the critical latitudes marked. One row per
view (`VIEWS`: north, equatorial, south), raw or smoothed (`SMOOTHED`).

Set `EF_FILE`, or leave it `None` for the newest file under
`OUTPUT_ROOT/eigenfunctions_general`. Output →
`FIG_DIR/eigenfunctions_sphere/<file stem>.png`.
