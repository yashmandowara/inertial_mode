"""Install sanity checks: the package imports and its public surface is clean.

These run without any data. If they pass, your environment is set up correctly.
"""
import types

import inertial_mode as im


def test_package_imports():
    assert hasattr(im, 'read_flowmaps')
    assert hasattr(im, 'calculate_fft')


def test_shtns_available():
    """shtns is a compiled dependency and the usual install failure."""
    import shtns
    assert hasattr(shtns, 'sht')


def test_star_import_does_not_leak_third_party_names():
    """`from inertial_mode import *` must export this package's functions only.

    It used to also export numpy as `np`, `pickle`, `shtns`, `minimize`,
    `legendre` and `datetime` -- the last of which silently shadowed the
    stdlib module of the same name in any downstream script.
    """
    leaked = []
    for name in im.__all__:
        obj = getattr(im, name)
        module = getattr(obj, '__module__', None)
        if module is not None and not module.startswith('inertial_mode'):
            leaked.append(f'{name} (from {module})')
    assert not leaked, f'third-party names exported: {leaked}'


def test_star_import_exports_no_modules():
    modules = [n for n in im.__all__ if isinstance(getattr(im, n), types.ModuleType)]
    assert not modules, f'modules exported via __all__: {modules}'


def test_no_duplicate_names_across_submodules():
    """A name defined in two submodules would be silently shadowed by __init__."""
    seen, dupes = set(), []
    for mod in (im.pipeline_v2, im.post_processing, im.plotting_helpers,
                im.legendre_projection, im.binning):
        for name in mod.__all__:
            if name in seen:
                dupes.append(name)
            seen.add(name)
    assert not dupes, f'names defined in more than one submodule: {dupes}'
