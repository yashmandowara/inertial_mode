"""Solar inertial-mode analysis pipeline.

Submodules
----------
config              machine-specific data and output locations
pipeline_v2         the analysis pipeline: reading flow maps, FFTs, symmetry,
                    eigenfunction extraction, mode fitting and its errors
legendre_projection Legendre projection and smoothing of eigenfunctions, and
                    their noise (Monte-Carlo error bars)
binning             latitude/frequency binning and regridding helpers
post_processing     Carrington <-> Stonyhurst longitude reindexing
plotting_helpers    tick formatters, locators, NaN-aware smoothing

Importing the package does not import any submodule. Import what you need
from the submodule that defines it, e.g.::

    from inertial_mode.pipeline_v2 import read_flowmaps, calculate_fft
    from inertial_mode.config import FIG_DIR
"""
