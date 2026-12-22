"""Template for ``config.py``, the file that holds every path.

``config.py`` is not versioned. Before running any script, copy this template
over it and **change the locations below to the folders on your machine**::

    cp src/inertial_mode/config_example.py src/inertial_mode/config.py

Every name in ``config.py`` is defined here too, because scripts import them.
Inputs live under DATA_ROOT and outputs under OUTPUT_ROOT. Only set the inputs
you have. A path that does not exist only fails in the scripts that read it.
See ``docs/data.md`` for what each input is, and ``config_yash.py`` for the
author's original locations.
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

# --- roots: the only lines you normally need to change ------------------------
DATA_ROOT = os.environ.get('INERTIAL_MODE_DATA', '/path/to/inputs')
OUTPUT_ROOT = os.environ.get('INERTIAL_MODE_OUT', '/path/to/outputs')


def ensure_dir(path):
    """Create ``path`` (and parents) if missing; return it unchanged."""
    os.makedirs(path, exist_ok=True)
    return path


# --- inputs: flow maps (read_flowmaps) ----------------------------------------
MAIN_FOLDER_fd05 = f'{DATA_ROOT}/HMIRDA05'           # hmi_rda_05_new*
RAW_FOLDER_fd05 = f'{MAIN_FOLDER_fd05}/raw'
MAIN_FOLDER_fd15 = f'{DATA_ROOT}/HMIRDA15'           # hmi_rda_15_new
RAW_FOLDER_fd15 = f'{MAIN_FOLDER_fd15}/raw'
PROXAUF_RDA_5DEG_FOLDER = f'{DATA_ROOT}/Proxauf_RDA_data/run1-5deg'    # hmi_rda_05_old*
PROXAUF_RDA_15DEG_FOLDER = f'{DATA_ROOT}/Proxauf_RDA_data/run1-15deg'  # hmi_rda_15_old
LEKSHMI_RDA_FOLDER = f'{DATA_ROOT}/Lekshmi_RDA_data'                   # gong_rda_15_old
GONG_MAPS_FOLDER = f'{DATA_ROOT}/GONG_maps'                            # gong_rda_15_new
GONG_LVL2_FOLDER = f'{DATA_ROOT}/GONG_LVL2'

# --- inputs: auxiliary files ---------------------------------------------------
GLOBAL_HS_FITS = f'{DATA_ROOT}/aux/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits'
ACTIVITY_RANGE_JSON = f'{DATA_ROOT}/aux/activity-range.json'
DWN_DATA_FOLDER = f'{DATA_ROOT}/aux'                 # Br_reduced.fits
EXT_DATA_FOLDER = f'{DATA_ROOT}/aux'                 # SN_m_tot_V2.0.csv, bfly_smoothed.npz
EIGENMODE_ROOT = f'{DATA_ROOT}/Eigenmodes'           # theoretical eigenmode models
EIGENMODE_RZ_FINAL = f'{EIGENMODE_ROOT}/magnetic/RZ_final_nu_top_7e12'
TORSIONAL_RZ_ROOT = f'{EIGENMODE_ROOT}/rotation/Torsional_oscillations_RZ'

# --- outputs -------------------------------------------------------------------
FIG_DIR = f'{OUTPUT_ROOT}/figures'
SFF_DIR = f'{OUTPUT_ROOT}/eigenfunctions'            # raw extracted eigenfunctions
EF_DIR = f'{SFF_DIR}/smoothed'                       # smoothed eigenfunctions, k_<m>.npz
SFF_UNSYM_DIR = f'{OUTPUT_ROOT}/eigenfunctions_unsym'
SPECTRA_DIR = f'{OUTPUT_ROOT}/power_spectra_data'  # full power spectra (.npy), power_spectra.py SAVE_SPECTRA
DIR_2025_05 = f'{OUTPUT_ROOT}/misc'                  # used by a few one-off scripts
DIR_2025_06 = f'{OUTPUT_ROOT}/misc'
