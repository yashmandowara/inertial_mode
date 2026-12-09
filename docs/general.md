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
python scripts/general/multi_mode_extraction.py config.toml                            # all modes
python scripts/general/multi_mode_extraction.py config.toml --check                    # spectra and frequencies only
python scripts/general/multi_mode_extraction.py config.toml --only critlat_sym.m3b     # one mode
python scripts/general/multi_mode_extraction.py config.toml --only critlat_sym rossby.m3  # a family and a mode
```

- `--only` takes mode names (`family.label`, as in the TOML table headers) and/or
  family names (all modes of that family). Modes run in TOML order. The whole
  TOML is still checked.
- `--check` does the reference fits and the time-span frequencies and writes the
  figures, but no extraction, so the ranges can be checked first.

### TOML layout

The docstring has the full key list with defaults. In short:

| Table | Contents |
|---|---|
| `[dataset]` | `id` (a `map_ID`), `output_dir`, `figure_dir`, `frame` (`"Carrington"`); optional `carrington_rotation_nhz`, `depth_index` |
| `[time]` | optional: `time_start`, `time_end` (decimal years); the maps with `time_start` ≤ t < `time_end`. A missing key (or table) means the start (end) of the data |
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
| `fit_range_nhz` | required | `[lo, hi]`: range of the Lorentzian fit to the whole-series target spectrum → ν_ref, Γ_ref, A, B |
| `window_measurement_range_nhz` | required | `[lo, hi]`: range in which ν_w, the power-weighted frequency of the time-span spectrum, is measured |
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

1. **Reference fit.** A Lorentzian is fitted to the 1D target spectrum of the
   whole series in `fit_range_nhz` → ν_ref, Γ_ref, A, B.
2. **Frequency in the time span.** The power-weighted frequency of the time-span
   spectrum in `window_measurement_range_nhz`: ν_w = Σ P ν / Σ P, with power above the
   reference background E_w = max(Σ (P − B) Δν, 0).
3. **Filter.** The SVD filter is `filter_range_nhz` if the mode sets it, else
   ν_w ± `filter_halfwidth_linewidths` × Γ_ref.
4. **Extraction and smoothing** as in `single_mode_extraction.py`; one `.npz` per
   mode.

Steps 1 and 2 are also done for the **other velocity component** of the same mode
symmetry (u_θ for a u_φ or divergence target, u_φ for a u_θ or vorticity target),
for comparison only: it does not change the filter, and a failed fit only gives a
warning. The log prints both fits (ν, Γ, amplitude A, background B). If the
other component has the clearer peak, set `component` in that mode's table.
The whole-series power is computed once per field and parity and reused by the
following modes.

### Output

```
<output_dir>/<id>_r<radius>_<svd_fields>[_unsym]/
    <id>_<family>_<label>_t<start>-<end>.npz     one per mode; <start>-<end> = first and last map used
<figure_dir>/<id>_<family>_<label>_reference.png   whole series, target | other component | remaining two fields
<figure_dir>/<id>_<family>_<label>_span.png        time span, target | other component
```

- `_reference.png` (2×4): one column per field, the target, the other velocity
  component and the remaining two fields (vorticity and divergence for a velocity
  target, at the parity of the mode symmetry; their fits are drawn but not
  stored). Top, the 1D whole-series spectra with the fit range,
  measurement range, SVD filter edges and the Lorentzian fits; bottom, the
  latitude–frequency power at this m (greyscale, darker = more power), with the
  averaging latitudes (blue dashed)
  and the SVD filter (orange); the colour scale is set by |lat| ≤ 75°, since the
  polar rows are noisy.
- `_span.png` (1×2): the time-span spectra with the measurement range, the SVD
  filter, ν_ref, ν_w and the reference background. The x-range covers the whole
  filter plus background on both sides.

The `.npz` has the keys of `single_mode_extraction.py` plus `nu_w`, `power_w`,
`spec_w`, `freq_w`, `time_span`, `label` and the reference fit (`nu_ref`,
`gamma_ref`, their errors, `freq_ref`, `spec_ref`), the SVD filter (`freq_filt`,
`freq_bins`, and `filter_from_toml`, true if it came from `filter_range_nhz`;
`nu0` = ν_w, `gamma` = Γ_ref), and the same for the other
velocity component: `component_alt`, `spec_ref_alt`, `nu_ref_alt`, `gamma_ref_alt`,
`A_ref_alt`, `B_ref_alt`, `spec_w_alt`, `nu_w_alt`, `power_w_alt`. It also stores the git commit
(`git_commit`) and, in `config_toml`, the part of the TOML that concerns its
mode: the text before the first table, `[dataset]`, `[time]`, `[extraction]` and
the mode's family and mode tables, with their comments. That excerpt is a valid
TOML for the one mode, so the run can be repeated from it.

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
