"""Install sanity checks: the package imports and its public surface is clean.

These run without any data. If they pass, your environment is set up correctly.
"""
import importlib
import importlib.util
import subprocess
import sys
import types

import pytest

SUBMODULES = ['config', 'pipeline_v2', 'post_processing', 'plotting_helpers',
              'legendre_projection', 'binning']



def test_config_exists():
    """config.py is not versioned: each user creates it from config_example.py.

    Without it the other submodules fail to import too.
    """
    assert importlib.util.find_spec('inertial_mode.config') is not None, (
        'src/inertial_mode/config.py is missing: copy config_example.py to '
        'config.py and edit the paths (see README, Quickstart step 0)')


def _load(name):
    return importlib.import_module(f'inertial_mode.{name}')


def test_package_imports():
    pipeline = _load('pipeline_v2')
    assert hasattr(pipeline, 'read_flowmaps')
    assert hasattr(pipeline, 'calculate_fft')


def test_shtns_available():
    """shtns is a compiled dependency and the usual install failure."""
    import shtns
    assert hasattr(shtns, 'sht')


def test_package_init_imports_no_submodules():
    """`import inertial_mode` loads nothing; scripts import the submodules they need."""
    code = ('import sys, inertial_mode; '
            'print([m for m in sys.modules if m.startswith("inertial_mode.")])')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert out == '[]', f'inertial_mode/__init__.py imported submodules: {out}'


@pytest.mark.parametrize('name', SUBMODULES)
def test_all_exports_only_own_names(name):
    """Each submodule's `__all__` lists its own functions only.

    Modules used to export numpy as `np`, `pickle`, `shtns`, `minimize`,
    `legendre` and `datetime` -- the last of which silently shadowed the
    stdlib module of the same name in any downstream script.
    """
    mod = _load(name)
    leaked = []
    for attr in mod.__all__:
        obj = getattr(mod, attr)
        if isinstance(obj, types.ModuleType):
            leaked.append(f'{attr} (module)')
            continue
        module = getattr(obj, '__module__', None)
        if module is not None and not module.startswith('inertial_mode'):
            leaked.append(f'{attr} (from {module})')
    assert not leaked, f'third-party names exported: {leaked}'


def test_no_duplicate_names_across_submodules():
    """Each public name has exactly one home, so its import path is unambiguous."""
    seen, dupes = set(), []
    for name in SUBMODULES:
        for attr in _load(name).__all__:
            if attr in seen:
                dupes.append(attr)
            seen.add(attr)
    assert not dupes, f'names defined in more than one submodule: {dupes}'
