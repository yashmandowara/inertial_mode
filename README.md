# inertial_mode — Solar Inertial Modes from Ring-Diagram Flow Maps

Analysis pipeline that measures **solar inertial modes** and their horizontal
**Reynolds stresses** from HMI and GONG ring-diagram flow maps. It takes maps of
the near-surface horizontal flows, decomposes them in longitude and time,
isolates each mode by frequency filtering and a singular value decomposition in
latitude, and returns its eigenfunction, frequency, linewidth and Reynolds
stress, with error bars.

## Contents

- [What this repository does](#what-this-repository-does)
- [Documentation](#documentation)
- [The pipeline, end to end](#the-pipeline-end-to-end)
- [Quickstart: running it from scratch](#quickstart-running-it-from-scratch)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Using the package in your own code](#using-the-package-in-your-own-code)
- [Related publications](#related-publications)
- [Author](#author)

---

## What this repository does

The Sun's convection zone supports large-scale, low-frequency oscillations,
**inertial modes**, restored by rotation rather than by pressure or buoyancy.
They include the retrograde equatorial Rossby (ER) modes and the high-latitude
(HL) modes.

This code measures them in 15 years of HMI 5° ring-diagram flow maps (and
optionally HMI 15° and GONG 15° maps). For each mode it extracts the latitudinal
profiles of u_φ and u_θ, smooths them by Legendre projection, and computes the
Reynolds stress ⟨u_θ′ u_φ′⟩ that the mode carries. The scripts in
[`scripts/paper/`](scripts/paper) reproduce every figure of the accompanying paper.

## Documentation

| file | contents |
|---|---|
| [docs/install.md](docs/install.md) | installation, FFTW and shtns, optional extras, importing from the package |
| [docs/data.md](docs/data.md) | paths and `config.py`, flow-map datasets (`map_ID`), building them, external inputs, array shapes and units |
| [docs/general.md](docs/general.md) | the `scripts/general/` tools: power spectra, single- and multi-mode extraction (TOML), sphere plots |
| [docs/paper_figures.md](docs/paper_figures.md) | from flow maps to each paper figure, with the line that writes it |
| [docs/scripts.md](docs/scripts.md) | every script under `scripts/` and what it produces |
| [docs/devel.md](docs/devel.md) | the scratch scripts in `devel/` |

## The pipeline, end to end

```mermaid
flowchart LR
    A[JSOC / GONG<br>ring-diagram fits] --> B[Flow maps]
    subgraph general [General]
        C[Power spectra] --> D[One mode:<br>extract + smooth]
        D --> E[Sphere plots]
    end
    subgraph paper [Paper]
        P1[16 modes extraction] --> P2[Smoothing + error bars]
        P2 --> P3[Figures]
    end
    B --> C
    B --> P1
```

<table>
<tr><th>Group</th><th>Step</th><th>Script(s)</th><th>Reads</th><th>Writes</th><th>Reference</th></tr>
<tr>
  <td></td>
  <td>Flow maps</td>
  <td><a href="scripts/flowmap"><code>scripts/flowmap/</code></a></td>
  <td>JSOC <code>hmi.rdubinserD_fd05</code> (or raw GONG / HMI 15°)</td>
  <td><code>MAIN_FOLDER_fd05</code> (≈ 60 GB, hours, restartable)</td>
  <td><a href="docs/data.md#building-the-hmi-5-maps-from-scratch-recommended">data.md: building the maps</a></td>
</tr>
<tr>
  <td rowspan="5"><b>General</b></td>
  <td>Power spectra <i>(optional)</i></td>
  <td><a href="scripts/general/power_spectra.py"><code>scripts/general/power_spectra.py</code></a></td>
  <td>flow maps</td>
  <td><code>FIG_DIR/power_spectra</code></td>
  <td><a href="docs/general.md#power_spectrapy">general.md: <code>power_spectra.py</code></a></td>
</tr>
<tr>
  <td>One mode: extract + smooth</td>
  <td><a href="scripts/general/single_mode_extraction.py"><code>scripts/general/single_mode_extraction.py</code></a></td>
  <td>flow maps</td>
  <td><code>OUTPUT_ROOT/eigenfunctions_general</code></td>
  <td><a href="docs/general.md#single_mode_extractionpy">general.md: <code>single_mode_extraction.py</code></a></td>
</tr>
<tr>
  <td>Many modes (TOML)</td>
  <td><a href="scripts/general/multi_mode_extraction.py"><code>scripts/general/multi_mode_extraction.py</code></a></td>
  <td>flow maps, TOML file</td>
  <td>TOML <code>output_dir</code>, <code>figure_dir</code></td>
  <td><a href="docs/general.md#multi_mode_extractionpy">general.md: <code>multi_mode_extraction.py</code></a></td>
</tr>
<tr>
  <td>1D eigenfunction plots</td>
  <td><a href="scripts/general/mode_eigenfunctions.py"><code>scripts/general/mode_eigenfunctions.py</code></a></td>
  <td>one <code>.npz</code> (single- or multi-mode)</td>
  <td><code>FIG_DIR/eigenfunctions_1d</code></td>
  <td><a href="docs/general.md#mode_eigenfunctionspy">general.md: <code>mode_eigenfunctions.py</code></a></td>
</tr>
<tr>
  <td>Sphere plots</td>
  <td><a href="scripts/general/single_mode_sphere_maps.py"><code>scripts/general/single_mode_sphere_maps.py</code></a></td>
  <td><code>eigenfunctions_general</code></td>
  <td><code>FIG_DIR/eigenfunctions_sphere</code></td>
  <td><a href="docs/general.md#single_mode_sphere_mapspy">general.md: <code>single_mode_sphere_maps.py</code></a></td>
</tr>
<tr>
  <td rowspan="3"><b>Paper</b></td>
  <td>16 modes extraction</td>
  <td><a href="scripts/paper/modes_extraction.py"><code>scripts/paper/modes_extraction.py</code></a></td>
  <td>flow maps</td>
  <td><code>SFF_DIR/*.npz</code></td>
  <td><a href="docs/paper_figures.md#workflow-stages-23--eigenfunctions">paper_figures.md: stage 2, extraction</a></td>
</tr>
<tr>
  <td>Smoothing + error bars</td>
  <td><a href="scripts/paper/modes_smoothing_and_errors.py"><code>scripts/paper/modes_smoothing_and_errors.py</code></a></td>
  <td><code>SFF_DIR/*.npz</code></td>
  <td><code>EF_DIR/k_&lt;n&gt;.npz</code></td>
  <td><a href="docs/paper_figures.md#workflow-stages-23--eigenfunctions">paper_figures.md: stage 3, smoothing</a></td>
</tr>
<tr>
  <td>Figures</td>
  <td>all other scripts in <a href="scripts/paper"><code>scripts/paper/</code></a></td>
  <td><code>EF_DIR/k_&lt;n&gt;.npz</code>, flow maps</td>
  <td><code>FIG_DIR/fig*.pdf</code></td>
  <td><a href="docs/paper_figures.md#figure-index">paper_figures.md: figure index</a></td>
</tr>
</table>

All locations (`MAIN_FOLDER_fd05`, `SFF_DIR`, `EF_DIR`, `FIG_DIR`, …) are
defined in one place, `src/inertial_mode/config.py`, which **you create and
edit** before running anything ([step 0](#0-install-and-set-your-paths)).
This README covers only what you need to get the chain running;
the linked docs have the details.

## Quickstart: running it from scratch

### 0. Install and set your paths

**Dependencies:**

- **Python** ≥ 3.11 ([`pyproject.toml`](pyproject.toml)); the paper used 3.13
- **numpy, scipy, astropy, matplotlib** and the rest of [`requirements.txt`](requirements.txt)
- **[shtns](https://bitbucket.org/nschaeff/shtns)** for spherical harmonic transforms.
It is compiled during `pip install` and needs **FFTW 3** and a C compiler.
The paper environment built shtns 3.7.3 against the system FFTW 3.3.9
with gcc 7.5 on SLES 15 SP4.
- **[drms](https://docs.sunpy.org/projects/drms/)** to download HMI data from JSOC (flow-map building only):
`pip install -e '.[flowmaps]'`

**Install:**

```bash
conda create -n inertial_mode python=3.13
conda activate inertial_mode
pip install -r requirements.txt   # exact pins used for the published results
pip install -e .
```

For ordinary development, `pip install -e .` alone is enough: it uses the lower
bounds in `pyproject.toml`. Full details, including the FFTW setup, are in
[docs/install.md](docs/install.md).

**Set your paths.** `config.py` is not part of the repository: create it from
the template,

```bash
cp src/inertial_mode/config_example.py src/inertial_mode/config.py
```

and **edit `src/inertial_mode/config.py`**: change `DATA_ROOT` (where flow maps
and other inputs are read from), `OUTPUT_ROOT` (where eigenfunctions and figures
go), and any other location in it that differs on your machine. Every script
reads its paths from this file, so do this before running anything.
[`config_yash.py`](src/inertial_mode/config_yash.py) holds the author's
original locations on the MPS storage, for reference. If your machine mounts
`/scratch/seismo`, copy `config_yash.py` to `config.py` instead: the flow maps
already exist there and you can skip step 1. See
[docs/data.md → Paths](docs/data.md#paths).

### 1. Build the flow maps

```bash
python scripts/flowmap/build_flowmaps_hmi_rda_05.py
```

Downloads the HMI 5° ring-diagram fits from JSOC (needs only
[`drms`](https://docs.sunpy.org/projects/drms/), installed with `pip install -e '.[flowmaps]'`) and builds the recommended
5° dataset, `hmi_rda_05_new_300`: Stonyhurst maps → outlier removal → 1-year
systematic subtracted → short gaps filled → Carrington grid. It is restartable
if interrupted. The other datasets, and instructions on how to
[bring your own flow maps](docs/data.md#using-your-own-flow-maps), are in [docs/data.md](docs/data.md).

### 2. Look at the power spectra *(optional)*

```bash
python scripts/general/power_spectra.py   # -> FIG_DIR/power_spectra/
```

Latitude–frequency and frequency–m spectra of u_φ, u_θ,
[vorticity and divergence](docs/data.md#vorticity-and-divergence) (computed
from the flow maps; for the LCT maps read the stored ones instead). Use them to
pick a mode's frequency and latitude band before extracting it.

### 3. Extract a mode

To extract **one mode of your choice**, edit the settings cell of
[`scripts/general/single_mode_extraction.py`](scripts/general/single_mode_extraction.py):

| setting | meaning |
|---|---|
| `dataset` | flow-map set to read; see [`map_ID`](docs/data.md#flow-map-datasets-map_id) |
| `m` | longitudinal wavenumber |
| `comp` | three characters, e.g. `'hp-'`: latitude band of the target spectrum (`h` 60–75°, `m` 30–60°, `l` 0–15°), quantity (`p` u_φ, `t` u_θ, `v` vorticity, `d` divergence), and its parity (`+`/`-`). Sets the mode symmetry and the SVD latitude range. |
| `FREQ_FIT_RANGE` | frequency range of the target spectrum to fit, nHz (negative = retrograde) |
| `DO_FIT` | `True`: fit a Lorentzian to find ν₀ and γ. `False`: give `NU0` and `GAMMA` by hand. |
| `TIME_RANGE` | `(start, end)` in decimal years; `None` (default) uses the full time series |
| `SVD_FIELDS` | pair the SVD is done on: `'vel'` (u_φ, u_θ) or `'vortdiv'` (divergence, vorticity). Eigenfunctions of all four are saved. |

```bash
python scripts/general/single_mode_extraction.py
# -> OUTPUT_ROOT/eigenfunctions_general/<dataset>_r<r>_<SVD_FIELDS>/<dataset>_<m>_<comp>_<nu0>_t<t0>-<t1>.npz
```

It first shows the target spectrum with the fit, so you can check it before
the slow extraction runs. The output holds the raw and Legendre-smoothed
eigenfunctions of u_φ, u_θ, divergence and vorticity, with error bars.

### 4. Plot the mode on the sphere

```bash
python scripts/general/single_mode_sphere_maps.py   # -> FIG_DIR/eigenfunctions_sphere/
```

Orthographic maps of u_φ, u_θ, the horizontal divergence and the vorticity with
streamlines, seen from the north pole, the equator and the south pole. It
plots the most recent file from step 3 unless you set `EF_FILE`.

## Reproducing the paper

Everything in this section concerns only the figures of the [paper](#related-publications).
It needs the flow maps from [step 1](#1-build-the-flow-maps) (`hmi_rda_05_new_300`); the full walkthrough,
including which line writes each figure, is in [docs/paper_figures.md](docs/paper_figures.md).

### 1. Extract the 16 paper modes

```bash
python scripts/paper/modes_extraction.py                         # -> SFF_DIR, one .npz per mode
```

### 2. Smooth them and compute error bars

```bash
python scripts/paper/modes_smoothing_and_errors.py               # -> EF_DIR/k_1..16.npz
```

Projects each eigenfunction onto Legendre polynomials, keeps the low-degree
part, and treats the rest as noise to get error bars on u_φ, u_θ and the
Reynolds stress. Errors on the mode frequency and linewidth come from a
Monte-Carlo fit. It reads one external file, `GLOBAL_HS_FITS`; check that path
first if this step fails on a new machine.

### 3. Make the figures

```bash
python scripts/paper/flowmap_snapshots_and_amp_correction.py     # fig1,  figb1
python scripts/paper/modes_frequency_and_linewidth.py            # fig2
python scripts/paper/modes_eigenfunction_and_reynolds_stress.py  # fig3-fig8, figa1
python scripts/paper/reynolds_stress_modes_vs_fluc.py            # fig9, fig10
python scripts/paper/reynolds_stress_direct_fourier.py           # fig11, figc1, figc2
```

Each script **overwrites** its figures in `FIG_DIR`. Which line writes which
figure is listed in [docs/paper_figures.md](docs/paper_figures.md#figure-index).

## Repository layout

```
src/inertial_mode/        the installable package
  config_example.py         template for config.py (copy it, then edit the paths)
  config_yash.py            the author's original paths, for reference
  pipeline_v2.py            flow maps, FFTs, symmetry, SVD extraction, mode fitting
  legendre_projection.py    Legendre projection, smoothing and error bars of eigenfunctions
  binning.py                latitude/frequency binning and regridding
  post_processing.py        Carrington <-> Stonyhurst longitude reindexing
  plotting_helpers.py       tick formatters, locators, NaN-aware smoothing
scripts/                  analysis and figure scripts -- see docs/scripts.md
  flowmap/                  building the flow-map datasets
  general/                  any mode: power spectra, single-mode extraction, sphere plots
  paper/                    reproducing the paper: 16 modes, smoothing, figures
  thesis/                   thesis figures
  conference/               talks, meetings, outreach
  others/                   variants, synthetic-data checks, other analyses
devel/                    scratch work, no guarantees -- see docs/devel.md
tests/                    smoke tests that run without data
docs/                     documentation
  install.md                installation details and how to import the package
  data.md                   paths, datasets, building them, array shapes and units
  paper_figures.md          from flow maps to each paper figure
  scripts.md                every script and what it produces
  general.md                the scripts/general/ tools (power spectra, mode extraction, TOML runs)
  devel.md                  the scratch scripts in devel/
```

## Testing

```bash
pip install -e '.[test]'
pytest
```

The tests in [`tests/`](tests) need no data. Scripts named `synthetic_check_*.py` in
`scripts/others/` are **not** unit tests: they check the algorithms on synthetic
data and need the flow maps (see [docs/scripts.md](docs/scripts.md#others)).

## Using the package in your own code

`import inertial_mode` loads nothing. Import each name from the submodule that
defines it (listed in [`__init__.py`](src/inertial_mode/__init__.py)):

```python
from inertial_mode.config import FIG_DIR
from inertial_mode.pipeline_v2 import read_flowmaps, calculate_fft
```

More in [docs/install.md → Importing](docs/install.md#importing-from-the-package).

## Related publications

- Mandowara, Y., Liang, Z.-C., Bogart, R. S., Bekki, Y., Gizon, L.,
  *Surface measurements of horizontal Reynolds stresses associated with solar
  inertial modes*, accepted by Astronomy & Astrophysics (30.11.26),
  [doi:10.1051/0004-6361/202661921](https://doi.org/10.1051/0004-6361/202661921).

## Author

**Yash Mandowara**

Doctoral Researcher, Max Planck Institute for Solar System Research
