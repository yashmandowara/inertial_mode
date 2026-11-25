# inertial_mode

Analysis pipeline for **solar inertial modes** measured from ring-diagram
helioseismology flow maps.

The Sun's convection zone supports large-scale, low-frequency oscillations —
inertial modes — restored by rotation rather than by pressure or buoyancy. This
code takes horizontal flow maps from HMI and GONG ring-diagram analysis,
decomposes them in longitude and time, isolates individual modes by frequency
filtering and an SVD in latitude, and returns their eigenfunctions, linewidths
and Reynolds stresses.

> **TODO:** add the DOI / arXiv link for the paper this supports, and populate
> `CITATION.cff`. The repository currently contains no reference to a
> publication, which is the first thing an outside reader looks for.

---

## Install

**Before installing, make sure a compatible FFTW 3 library is present.**
`shtns` (spherical harmonic transforms) is compiled during `pip install` and
needs FFTW and a C compiler; it is the usual point of failure.

For reference, the environment used for this work built `shtns` 3.7.3 against
the system FFTW 3.3.9 (`/usr/lib64/libfftw3.so.3`) with gcc 7.5, on SLES 15
SP4. No `module load` was needed.

```bash
conda create -n inertial_mode python=3.13
conda activate inertial_mode
pip install -r requirements.txt   # exact pins used for the published results
pip install -e .
```

For ordinary development, `pyproject.toml`'s lower bounds are enough
(`pip install -e .` alone). Check the install — the tests need no data:

```bash
pip install -e '.[test]'
MPLBACKEND=agg pytest
```

## Data

No data ships with the repository. Before running any script, **set your data
and output paths** — see [docs/data.md → Paths](docs/data.md#paths). Then
either:

- use the existing flow maps on institute storage (`/scratch/seismo`), or
- build the recommended dataset, `hmi_rda_05_new_300`, yourself from JSOC —
  see [docs/data.md → Building](docs/data.md#building-the-hmi-5-maps-from-scratch-recommended), or
- [bring your own flow maps](docs/data.md#using-your-own-flow-maps).

## Quick start

[`scripts/others/eigenfunction_for_others.py`](scripts/others/eigenfunction_for_others.py)
extracts a single mode end to end. Edit its `==> parameters <==` block first:

| parameter | meaning |
|---|---|
| `dataset` | flow-map set to read; see [`map_ID`](docs/data.md#flow-map-datasets-map_id) |
| `m` | longitudinal wavenumber |
| `comp` | `'p'`/`'t'` for u_φ / u_θ, `'+'`/`'-'` for symmetric / antisymmetric. `'p+'` ≡ `'t-'`, `'p-'` ≡ `'t+'` |
| `nu0` | central frequency of the filter, nHz (negative = retrograde) |
| `filtr` | half-width of the frequency filter, nHz. Leave at 30. |
| `lat_lims` | latitude range for the SVD. `[-80, 80]` for high-latitude modes, `[-72.5, 72.5]` for the rest. |

```bash
python scripts/others/eigenfunction_for_others.py   # writes an .npz to OTHERS_DIR
```

To reproduce the paper figures instead, follow
[docs/paper_figures.md](docs/paper_figures.md).

## Documentation

| | |
|---|---|
| [docs/data.md](docs/data.md) | paths, flow-map datasets, building them, array shapes and units, external inputs |
| [docs/paper_figures.md](docs/paper_figures.md) | the pipeline from flow maps to the paper figures, and which script writes each figure |
| [docs/scripts.md](docs/scripts.md) | every script, what it produces, which are superseded, known rough edges |
| [docs/devel.md](docs/devel.md) | the tracked scratch scripts in `devel/` and their status |

## Repository layout

> **Where the eigenfunction noise is computed:** in
> [`legendre_projection.py`](src/inertial_mode/legendre_projection.py), not in
> `pipeline_v2.py`. `project_onto_legendre_rs` smooths an eigenfunction by
> keeping Legendre coefficients up to `l_cutoff` and treats the rest as noise.
> Random realisations of that discarded part give the error bars on u_φ, u_θ
> and the Reynolds stress (`num_samples` draws). Errors on the fitted mode
> frequency and linewidth come separately from `estimate_errors_mc` in
> `pipeline_v2.py`.

```
src/inertial_mode/    the installable package
  config.py             all data and output locations (the only place with paths)
  pipeline_v2.py        flow maps, FFTs, symmetry, SVD extraction, mode fitting
  legendre_projection.py  Legendre projection, smoothing and noise (error bars) of eigenfunctions
  binning.py            latitude/frequency binning and regridding
  post_processing.py    Carrington <-> Stonyhurst longitude reindexing
  plotting_helpers.py   tick formatters, locators, NaN-aware smoothing
scripts/              analysis and figure scripts (tracked) -- see docs/scripts.md
  flowmap/              building the flow-map datasets
  paper/                the paper-figure workflow
  thesis/               thesis figures
  conference/           talks, meetings, outreach
  others/               general tools, variants, synthetic-data checks, other analyses
devel/                scratch work; mostly untracked, no guarantees -- see docs/devel.md
tests/                smoke tests that run without data
docs/                 documentation (see above)
```

## Notebooks

Notebooks are **not** tracked. The `.py` files are
[jupytext](https://jupytext.readthedocs.io) "percent" files: run them top to
bottom with `python`, or open them as notebooks in Jupyter or VS Code (cells are
marked `# %%`). If you create a notebook, pair it, or it will not be versioned.
Four notebooks in `scripts/` are currently unpaired.

```bash
pip install -e '.[notebooks]'
jupytext --set-formats ipynb,py:percent scripts/my_analysis.ipynb  # pair a new one
jupytext --sync scripts/my_analysis.ipynb                          # propagate edits
```

## Importing from the package

`import inertial_mode` loads nothing. Import each name from the submodule that
defines it (listed in [`__init__.py`](src/inertial_mode/__init__.py)):

```python
from inertial_mode.config import FIG_DIR
from inertial_mode.pipeline_v2 import read_flowmaps, calculate_fft
```

`from inertial_mode import *` no longer provides any functions. Each public name lives in exactly
one submodule's `__all__`; [`tests/test_import.py`](tests/test_import.py)
checks this.

## License

> **TODO:** not yet chosen. Until a license is added, this code carries no
> grant of reuse rights. MIT or BSD-3-Clause are the usual choices for this kind
> of astronomy analysis code; check whether your institute mandates one.
