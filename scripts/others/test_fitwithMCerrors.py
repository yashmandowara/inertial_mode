
# %%

import numpy as np
from inertial_mode import (compute_lorentz_ln, compute_MLE_ln, fit_MLE_params,
                          generate_mc_realization, estimate_errors_mc)
from inertial_mode.config import FIG_DIR, SFF_DIR


### Claude function(s) for Monte Carlo error estimation


def libb1992(A, B, dnu, gamma, dof):
    """
    Libbrecht (1992) model for the background power spectrum.

    Parameters
    ----------
    A : float
        signal amplitude
    B : float
        background amplitude
    dnu : float
        frequency resolution
    gamma : float
        line-width of the mode
    dof : int
        degrees of freedom of the chi^2 noise distribution

    Returns
    -------
    1D numpy.array
        background power spectrum on the input frequency grid
    """
    b = B/A
    return np.sqrt(1+b) * (np.sqrt(1+b)+np.sqrt(b))**3 * gamma * dnu / (4*np.pi)

# %%

import glob

ffiles = glob.glob(f'{SFF_DIR}/*.npz')
data = np.load(ffiles[0])

# %%
data = np.load(f'{SFF_DIR}/hmi_rda_05_new_300_1_hp-_-89.0.npz')

pfit = data['pfit']
freq = data['freq']
freq_fit = data['freq_fit']

nu0, gamma, A, B = fit_MLE_params(freq[freq_fit], pfit[freq_fit])

_, med, errorup, errorlo = estimate_errors_mc(freq[freq_fit], nu0, gamma, A, B, n_mc=1000, seed=0, dof=7)

print(nu0, gamma, A, B)
print(med)
print(errorup)
print(errorlo)
# %%

samples, med, err_dn, err_up = estimate_errors_mc(freq[freq_fit], nu0, gamma, A, B, n_mc=1000, seed=0, dof=7)

for name, val, edn, eup in zip(['nu0', 'gamma', 'A', 'B'], [nu0, gamma, A, B], err_dn, err_up):
    print(f'{name} = {val:.4g}  -{edn:.2g} / +{eup:.2g}')
