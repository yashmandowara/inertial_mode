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

```bash
conda create -n inertial_mode python=3.13
conda activate inertial_mode
pip install -r requirements.txt
pip install -e .
```

`shtns` (spherical harmonic transforms) builds from source and needs a C
compiler and FFTW. It is the usual point of failure on a fresh machine — if
`pip install -r requirements.txt` fails, that is almost certainly where.

Two dependency files, on purpose:

- `pyproject.toml` — lower bounds. Use this for ordinary development.
- `requirements.txt` — exact pins, verified against the Python 3.13 environment
  the published results were produced in. Use this to reproduce them.

Check the install:

```bash
pip install -e '.[test]'
pytest
```

The test suite runs on synthetic arrays and needs **no data**, so it works on a
laptop. If it passes, your environment is correct.

## Data

None of the data is in this repository. It lives on institute storage under
`/scratch/seismo`. Without that mounted you can install the package, read the
code and run the tests, but not the analysis scripts.

**One exception, and it is the important one:** the HMI 5° ring-diagram flow
maps (`hmi_rda_05_new_300`) — the dataset the pipeline works best with — can be
rebuilt from scratch from the public JSOC archive if you have
[`drms`](https://docs.sunpy.org/projects/drms/) access:

```bash
pip install -e '.[flowmaps]'
python scripts/Build_flowmaps_and_post_processing_HMIRDA05.py
```

So you are not dependent on anyone else's storage to run the full analysis.
See [docs/data.md](docs/data.md#building-the-hmi-5-maps-from-scratch-recommended)
for the five build stages and what each writes.

All paths are defined in [`src/inertial_mode/config.py`](src/inertial_mode/config.py)
and can be redirected without editing it:

```bash
export INERTIAL_MODE_DATA=/path/to/inputs
export INERTIAL_MODE_OUT=/path/to/outputs
```

[**docs/data.md**](docs/data.md) describes the eight flow-map datasets, what
`read_flowmaps` returns, and — if you have your own flow maps — the exact array
shapes and units you need to supply to use the rest of the pipeline. The
pipeline itself never touches the filesystem, so substituting your own data is
straightforward.

## Quick start

`scripts/eigenfunction_for_others.py` extracts a single mode end to end and is
the intended entry point:

```bash
python scripts/eigenfunction_for_others.py
```

Edit the block marked `==> parameters <==` first:

| parameter | meaning |
|---|---|
| `dataset` | which flow-map set to read; see [docs/data.md](docs/data.md) |
| `m` | longitudinal wavenumber |
| `comp` | `'p'`/`'t'` for u_φ / u_θ, `'+'`/`'-'` for symmetric / antisymmetric. `'p+'` ≡ `'t-'`, `'p-'` ≡ `'t+'` |
| `nu0` | central frequency of the filter, nHz (negative = retrograde) |
| `filtr` | half-width of the frequency filter, nHz. Leave at 30. |
| `lat_lims` | latitude range for the SVD. `[-80, 80]` for high-latitude modes, `[-72.5, 72.5]` for the rest. |

It writes an `.npz` to `OTHERS_DIR`.

## Repository layout

```
src/inertial_mode/    the installable package
  config.py             all data and output locations (the only place with paths)
  pipeline_v2.py        flow maps, FFTs, symmetry, SVD extraction, mode fitting, noise
  legendre_projection.py  Legendre projection and smoothing of eigenfunctions
  binning.py            latitude/frequency binning and regridding
  post_processing.py    Carrington <-> Stonyhurst longitude reindexing
  plotting_helpers.py   tick formatters, locators, NaN-aware smoothing
scripts/              analysis and figure scripts (tracked) -- see docs/scripts.md
devel/                scratch work; mostly untracked, no guarantees
tests/                smoke tests that run without data
docs/                 dataset and script documentation
```

[**docs/scripts.md**](docs/scripts.md) lists every script, what it produces, and
which are superseded — including an honest list of known rough edges.

[**docs/paper_figures.md**](docs/paper_figures.md) is the figure workflow: how to
get from a bare checkout to the numbered paper figures (`fig*.pdf`), and which
script and line writes each one. Start there if you want to reproduce or
regenerate a figure rather than read every script.

## Notebooks

Notebooks are **not** tracked. The `.py` files in `scripts/` are the versioned
form: they are [jupytext](https://jupytext.readthedocs.io) "percent" files, with
`# %%` cell markers, and open directly as notebooks in Jupyter or VS Code. This
keeps diffs readable and cell output out of git.

```bash
pip install -e '.[notebooks]'
jupytext --set-formats ipynb,py:percent scripts/my_analysis.ipynb  # pair a new one
jupytext --sync scripts/my_analysis.ipynb                          # propagate edits
```

If you create a notebook, pair it — otherwise your work is not versioned. Four
notebooks in `scripts/` are currently unpaired and therefore untracked.

## A note on `import *`

The scripts use `from inertial_mode import *`. Every module declares `__all__`,
so this imports the project's own functions and nothing else — it no longer
leaks `numpy`, `shtns`, `scipy` helpers or `datetime` into the caller's
namespace, as it once did. `tests/test_import.py` enforces that.

## License

> **TODO:** not yet chosen. Until a license is added, this code carries no
> grant of reuse rights. MIT or BSD-3-Clause are the usual choices for this kind
> of astronomy analysis code; check whether your institute mandates one.
