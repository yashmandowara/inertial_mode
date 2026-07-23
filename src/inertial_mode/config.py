"""Machine-specific data locations used across inertial_mode.

Update DATA_ROOT (and any paths below that don't derive from it) to point
at your own data locations.
"""

DATA_ROOT = '/scratch/seismo/mandowara'

# --- HMI ring-diagram flow maps (built by scripts/Build_flowmaps_and_post_processing_*) ---
RAW_FOLDER_fd05 = f'{DATA_ROOT}/HMIRDA05/raw'
MAIN_FOLDER_fd05 = f'{DATA_ROOT}/HMIRDA05'
RAW_FOLDER_fd15 = f'{DATA_ROOT}/HMIRDA15/raw'
MAIN_FOLDER_fd15 = f'{DATA_ROOT}/HMIRDA15'

# --- read_flowmaps() dataset locations, keyed by map_ID ---
PROXAUF_RDA_5DEG_FOLDER = f'{DATA_ROOT}/Proxauf_RDA_data/run1-5deg'
PROXAUF_RDA_15DEG_FOLDER = f'{DATA_ROOT}/Proxauf_RDA_data/run1-15deg'
LEKSHMI_RDA_FOLDER = f'{DATA_ROOT}/Lekshmi_RDA_data'
GONG_MAPS_FOLDER = f'{DATA_ROOT}/GONG_maps'

# --- reference differential-rotation profile used by critical-latitude calculations ---
DIFFROT_PROFILE_FILE = f'{DATA_ROOT}/dwn/files_from_yuto/diffrot_yuto/data_diffrot/diffrot_smoothed.dat'