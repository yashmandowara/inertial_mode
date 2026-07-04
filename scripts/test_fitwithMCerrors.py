
# %%

import numpy as np
from scipy.optimize import minimize

def compute_lorentz_ln(nu, v, w, a, b):
    '''
    Generate lorentzian profile.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid
    v : float
        peak frequency
    w : float
        log of the line-width
    a : float
        log of the lorentzian peak
    b : float
        log of the lorentzian background
    Returns
    -------
    lorentzian : 1D numpy.array
        lorentzian profile for the input parameters and frequency grid
    '''
    lorentzian = np.exp(a) / (1 + ((nu - v)/(0.5*np.exp(w)))**2) + np.exp(b)
    return lorentzian

def compute_MLE_ln(c, x, y):
    '''
    Generate log likelihood.

    Parameters
    ----------
    c : 1D tuple
        set of parameters
    x : nD numpy.array
        independent variable
    y : nD numpy.array
        depedent variable from data
    Returns
    -------
    log_likelihood : float
        total log likelihood to be minimized in fit_MLE_params()
    '''
    yfit = compute_lorentz_ln(x, *c)
    log_likelihood = np.sum(np.log(yfit) + y/yfit)
    return log_likelihood

def fit_MLE_params(nu, p):
    '''
    Maximum likelihood estimator routine.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid
    p : 1D numpy.array
        1D power spectrum to be fitted
    Returns
    -------
    Vfit : float
        fitted peak frequency
    Wfit : float
        fitted line-width
    Afit : float
        fitted loretzian amplitude
    Bfit : float
        fitted loretzian constant background
    '''
    nu0 = nu[np.argmax(p)]
    B = np.median(p)
    A = p.max() - B
    init = [nu0, np.log(20), np.log(A), np.log(B)]
    res  = minimize(compute_MLE_ln, init, args=(nu, p), method='BFGS', tol=1e-12)
    Vfit = res.x[0]
    Wfit, Afit, Bfit = np.exp(res.x[1:])

    return Vfit, Wfit, Afit, Bfit


### Claude function(s) for Monte Carlo error estimation

def generate_mc_realization(nu, Vfit, Wfit, Afit, Bfit, dof=8, rng=None):
    '''
    Draw one synthetic power spectrum realization from the best-fit model.

    Each power bin is drawn as chi^2 (dof degrees of freedom) distributed
    about the model, normalized so its mean equals the model value (i.e.
    model * chisquare(dof)/dof). dof=2 recovers the single-segment
    exponential noise statistics; dof=8 corresponds to power averaged over
    4 independent segments (2 dof each). Drawing realizations this way
    (rather than resampling the observed spectrum) reproduces the actual
    noise process of the data.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid used in the fit
    Vfit, Wfit, Afit, Bfit : float
        best-fit lorentzian parameters (linear, not log)
    dof : int, optional
        degrees of freedom of the chi^2 noise distribution (default: 8)
    rng : numpy.random.Generator, optional
        random generator to draw from; pass a seeded generator (e.g.
        np.random.default_rng(seed)) for reproducible realizations
        (default: an unseeded generator, i.e. non-reproducible)
    Returns
    -------
    p_sim : 1D numpy.array
        synthetic power spectrum realization on the same frequency grid
    '''
    if rng is None:
        rng = np.random.default_rng(6)
    model = compute_lorentz_ln(nu, Vfit, np.log(Wfit), np.log(Afit), np.log(Bfit))
    p_sim = model * rng.chisquare(dof, size=model.shape) / dof
    return p_sim

def estimate_errors_mc(nu, Vfit, Wfit, Afit, Bfit, n_mc=1000, dof=8, seed=None):
    '''
    Estimate errors on the MLE-fitted lorentzian parameters via Monte Carlo.

    Generates n_mc synthetic realizations of the power spectrum from the
    best-fit model (see generate_mc_realization()), refits each one with
    fit_MLE_params(), and uses the spread of recovered parameters as the
    parameter errors. This captures skew/non-Gaussianity in the parameter
    distributions that the Hessian-based (BFGS covariance) errors miss.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid used in the fit
    Vfit, Wfit, Afit, Bfit : float
        best-fit parameters from fit_MLE_params(nu, p)
    n_mc : int, optional
        number of Monte Carlo realizations (default: 1000)
    dof : int, optional
        degrees of freedom of the chi^2 noise distribution (default: 8)
    seed : int, optional
        seed for the random generator, for reproducible errors across runs
        (default: None, i.e. non-reproducible)
    Returns
    -------
    samples : 2D numpy.array, shape (n_mc, 4)
        recovered [V, W, A, B] for each realization
    med : 1D numpy.array, shape (4,)
        median of each parameter across realizations
    err_dn, err_up : 1D numpy.array, shape (4,)
        16th-50th and 50th-84th percentile spreads (asymmetric 1-sigma errors)
    '''
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_mc, 4))
    for j in range(n_mc):
        p_sim = generate_mc_realization(nu, Vfit, Wfit, Afit, Bfit, dof=dof, rng=rng)
        samples[j] = fit_MLE_params(nu, p_sim)

    p16, med, p84 = np.percentile(samples, [16, 50, 84], axis=0)
    err_dn, err_up = med - p16, p84 - med
    return samples, med, err_dn, err_up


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

ffiles = glob.glob('/scratch/seismo/mandowara/2025_07/sff_old/*.npz')
data = np.load(ffiles[0])

# %%
data = np.load('/scratch/seismo/mandowara/2025_07/sff_old/hmi_rda_05_new_300_1_hp-_-89.0.npz')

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
