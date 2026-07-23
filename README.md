# Usage

The current version is in `src/inertial_mode`.

## requirements

```bash
conda create -n inertial_mode python=3.13
conda activate inertial_mode
pip install -r requirements.txt
pip install -e .
```

## eigenfunction_for_others.py

```bash
vim eigenfunction_for_others.py # edit the parameters described in the next section
python eigenfunction_for_others.py
```

### parameters

Line 63-67 `eigenfunction_for_others.py`:
- lat_lims = [-85,85] # latitude limits for the SVD analysis, DO NOT CHANGE
- m    = 2    # longitudinal wavenumber
- comp = 'p+' # 'p' or 't' for u_phi or u_theta, respectively | '-' or '+' for anti-symmetric or symmetric modes
- filtr= 30   # frequency filter range, in nHz, DO NOT CHANGE
- nu0  = -180  # central frequency
