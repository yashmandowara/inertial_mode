"""The author's data locations (Yash Mandowara, MPS), kept as a reference.

This is not the config the package reads: scripts import
``inertial_mode.config``, which is not versioned. To run on the author's
machine, copy this file over it::

    cp src/inertial_mode/config_yash.py src/inertial_mode/config.py

On any other machine, start from ``config_example.py`` instead.

The paths below are the original folders on the MPS institute storage
(``/scratch/seismo``, ``/data/seismo``) where every dataset, auxiliary file
and output of the paper was produced. If you have access to that storage, look
here to find and retrieve a file directly.

Paths are plain strings (not ``pathlib.Path``) because the pipeline builds
filenames by concatenation. Use :func:`ensure_dir` before writing to a
directory that may not exist yet.

See ``docs/data.md`` for what each dataset is and how to substitute your own.
"""

import os

__all__ = [
    'DATA_ROOT', 'OUTPUT_ROOT', 'ensure_dir',
    'RAW_FOLDER_fd05', 'MAIN_FOLDER_fd05', 'RAW_FOLDER_fd15', 'MAIN_FOLDER_fd15',
    'PROXAUF_RDA_5DEG_FOLDER', 'PROXAUF_RDA_15DEG_FOLDER',
    'LEKSHMI_RDA_FOLDER', 'GONG_MAPS_FOLDER', 'GONG_LVL2_FOLDER',
    'FIG_DIR', 'SFF_DIR', 'EF_DIR', 'SFF_UNSYM_DIR', 'SPECTRA_DIR',
    'DIR_2025_05', 'DIR_2025_06',
    'GLOBAL_HS_FITS', 'ACTIVITY_RANGE_JSON', 'DWN_DATA_FOLDER',
    'EIGENMODE_ROOT', 'EIGENMODE_RZ_FINAL', 'TORSIONAL_RZ_ROOT',
    'EXT_DATA_FOLDER',
]

# --- roots -------------------------------------------------------------------
DATA_ROOT = os.environ.get('INERTIAL_MODE_DATA', '/scratch/seismo/mandowara')
OUTPUT_ROOT = os.environ.get('INERTIAL_MODE_OUT', DATA_ROOT)


def ensure_dir(path):
    """Create ``path`` (and parents) if missing; return it unchanged.

    Call this before the first ``savefig``/``np.savez`` in a script so a fresh
    checkout does not fail at the very end of a long computation.
    """
    os.makedirs(path, exist_ok=True)
    return path


# --- HMI ring-diagram flow maps (built by scripts/flowmap/build_flowmaps_*) ---
RAW_FOLDER_fd05 = f'{DATA_ROOT}/HMIRDA05/raw'
MAIN_FOLDER_fd05 = f'{DATA_ROOT}/HMIRDA05'
RAW_FOLDER_fd15 = f'{DATA_ROOT}/HMIRDA15/raw'
MAIN_FOLDER_fd15 = f'{DATA_ROOT}/HMIRDA15'

# --- read_flowmaps() dataset locations, keyed by map_ID ---
PROXAUF_RDA_5DEG_FOLDER = f'{DATA_ROOT}/Proxauf_RDA_data/run1-5deg'
PROXAUF_RDA_15DEG_FOLDER = f'{DATA_ROOT}/Proxauf_RDA_data/run1-15deg'
LEKSHMI_RDA_FOLDER = f'{DATA_ROOT}/Lekshmi_RDA_data'
GONG_MAPS_FOLDER = f'{DATA_ROOT}/GONG_maps'
GONG_LVL2_FOLDER = f'{DATA_ROOT}/GONG_LVL2'

# --- analysis products and figure output --------------------------------------
# Historically these were dated working directories. The names are kept so that
# existing output on disk is still found.
FIG_DIR = f'{OUTPUT_ROOT}/2025_07'              # destination of nearly every savefig()
SFF_DIR = f'{OUTPUT_ROOT}/2025_07/sff_old'       # raw extracted eigenfunctions, one .npz per mode
EF_DIR = f'{OUTPUT_ROOT}/2025_07/sff_old/ef_pp'  # post-processed eigenfunctions, k_<m>.npz
SFF_UNSYM_DIR = f'{OUTPUT_ROOT}/2025_07/sff_old_unsym'
SPECTRA_DIR = f'{OUTPUT_ROOT}/power_spectra_data'  # full power spectra (.npy), power_spectra.py SAVE_SPECTRA
DIR_2025_06 = f'{OUTPUT_ROOT}/2025_06'
DIR_2025_05 = f'{OUTPUT_ROOT}/2025_05'

# --- downloaded auxiliary data ------------------------------------------------
DWN_DATA_FOLDER = f'{DATA_ROOT}/dwn/data'
ACTIVITY_RANGE_JSON = f'{DATA_ROOT}/dwn/files_from_zc/activity-range.json'
# Global-helioseismology differential-rotation inversion, 2010-04-30 to 2025-09-14
GLOBAL_HS_FITS = (f'{DATA_ROOT}/dwn/files_from_zc/'
                  'hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits')

# --- External inputs owned by other people -----------------------------------
# These live outside DATA_ROOT and are the most fragile paths in the repo: they
# are other users' directories and can move or disappear without warning. If a
# script fails on one of these, that is the first thing to check.
EIGENMODE_ROOT = '/scratch/seismo/mukhopadhyay/Eigenmodes'
EIGENMODE_RZ_FINAL = f'{EIGENMODE_ROOT}/magnetic/RZ_final_nu_top_7e12'
TORSIONAL_RZ_ROOT = f'{EIGENMODE_ROOT}/rotation/Torsional_oscillations_RZ'

EXT_DATA_FOLDER = '/data/seismo/mandowara/ext_data'
