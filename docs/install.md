# Installation and package use

## Before installing: FFTW and shtns

**Make sure a compatible FFTW 3 library is present.**
[`shtns`](https://bitbucket.org/nschaeff/shtns) (spherical harmonic transforms)
is compiled during `pip install` and needs FFTW and a C compiler; it is the
usual point of failure.

For reference, the environment used for the paper built `shtns` 3.7.3 against
the system FFTW 3.3.9 (`/usr/lib64/libfftw3.so.3`) with gcc 7.5, on SLES 15
SP4. No `module load` was needed.

## Install

```bash
conda create -n inertial_mode python=3.13
conda activate inertial_mode
pip install -r requirements.txt   # exact pins used for the published results
pip install -e .
```

For ordinary development, the lower bounds in
[`pyproject.toml`](../pyproject.toml) are enough (`pip install -e .` alone).
Python ≥ 3.11 is required; the paper used 3.13.

Optional extras:

| extra | what it adds | needed for |
|---|---|---|
| `test` | `pytest` | running the tests |
| `flowmaps` | [`drms`](https://docs.sunpy.org/projects/drms/) | downloading HMI data from JSOC to [build the flow maps](data.md#building-the-hmi-5-maps-from-scratch-recommended) |

```bash
pip install -e '.[test,flowmaps]'
```

## Set your paths

Before running the tests or any script, create `src/inertial_mode/config.py`
from the template and change the locations in it to your own (see
[data.md → Paths](data.md#paths)):

```bash
cp src/inertial_mode/config_example.py src/inertial_mode/config.py
```

## Check the install

The tests need no data, but they do need `config.py`:

```bash
pip install -e '.[test]'
pytest
```

## Importing from the package

`import inertial_mode` loads nothing. Import each name from the submodule that
defines it (listed in [`__init__.py`](../src/inertial_mode/__init__.py)):

```python
from inertial_mode.config import FIG_DIR
from inertial_mode.pipeline_v2 import read_flowmaps, calculate_fft
```

`from inertial_mode import *` does not provide any functions. Each public name
lives in exactly one submodule's `__all__`;
[`tests/test_import.py`](../tests/test_import.py) checks this.

| submodule | contents |
|---|---|
| `config` | all data and output locations (the only place with paths); your copy of [`config_example.py`](../src/inertial_mode/config_example.py), not versioned |
| [`pipeline_v2`](../src/inertial_mode/pipeline_v2.py) | flow maps, FFTs, symmetry, SVD extraction, mode fitting |
| [`legendre_projection`](../src/inertial_mode/legendre_projection.py) | Legendre projection, smoothing and error bars of eigenfunctions |
| [`binning`](../src/inertial_mode/binning.py) | latitude/frequency binning and regridding |
| [`post_processing`](../src/inertial_mode/post_processing.py) | Carrington ↔ Stonyhurst longitude reindexing |
| [`plotting_helpers`](../src/inertial_mode/plotting_helpers.py) | tick formatters, locators, NaN-aware smoothing |
