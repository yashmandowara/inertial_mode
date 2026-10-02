"""Solar inertial-mode analysis pipeline.

Submodules
----------
config              machine-specific data and output locations
pipeline_v2         the analysis pipeline: reading flow maps, FFTs, symmetry,
                    eigenfunction extraction, mode fitting, noise estimation
legendre_projection Legendre projection and smoothing of eigenfunctions
binning             latitude/frequency binning and regridding helpers
post_processing     Carrington <-> Stonyhurst longitude reindexing
plotting_helpers    tick formatters, locators, NaN-aware smoothing

Each submodule declares ``__all__``, so ``from inertial_mode import *`` brings
in this package's own functions only -- not numpy, shtns or scipy internals.
"""

from . import config
from .config import *
from .pipeline_v2 import *
from .post_processing import *
from .plotting_helpers import *
from .legendre_projection import *
from .binning import *

from .config import __all__ as _config_all
from .pipeline_v2 import __all__ as _pipeline_all
from .post_processing import __all__ as _post_all
from .plotting_helpers import __all__ as _plot_all
from .legendre_projection import __all__ as _legendre_all
from .binning import __all__ as _binning_all

__all__ = list(_config_all) + list(_pipeline_all) + list(_post_all) + \
          list(_plot_all) + list(_legendre_all) + list(_binning_all)
