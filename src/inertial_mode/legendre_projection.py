import numpy as np
from scipy import integrate
from scipy.special import legendre
from numpy.polynomial.legendre import legder, legval

__all__ = [
    'project_onto_legendre', 'project_onto_legendre_rs', 'derivative_legendre',
    'project_onto_legendre_1c',
]

def project_onto_legendre(ef_uphi, ef_uthe, lats, symmetryuphi='-', percentile=0.95, num_samples=10000):
    theta = np.deg2rad(90 - lats)
    dtheta = theta[1] - theta[0]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    ef_uphi = np.nan_to_num(ef_uphi)
    ef_uthe = np.nan_to_num(ef_uthe)

    l_array = np.arange(36)
    fl_uphi = np.zeros_like(l_array, dtype=np.complex128)
    fl_uthe = np.zeros_like(l_array, dtype=np.complex128)

    for l in l_array:
        norm = np.sqrt((2 * l + 1) / 2)
        P_l = legendre(l)(cos_theta)
        fl_uphi[l] = integrate.simpson(y=ef_uphi * P_l * sin_theta * norm, x=theta, dx=dtheta)
        fl_uthe[l] = integrate.simpson(y=ef_uthe * P_l * sin_theta * norm, x=theta, dx=dtheta)

    fl_uphi_sym = fl_uphi.copy()
    fl_uthe_sym = fl_uthe.copy()
    if symmetryuphi == '-':
        fl_uphi_sym[0::2] = 0.
        fl_uthe_sym[1::2] = 0.
    elif symmetryuphi == '+':
        fl_uphi_sym[1::2] = 0.
        fl_uthe_sym[0::2] = 0.

    power_uphi = np.abs(fl_uphi_sym)**2
    power_uthe = np.abs(fl_uthe_sym)**2

    def _filter_l(power):
        total_power = np.sum(power)
        cumulative_power = np.cumsum(power) / total_power
        idx_percentile = np.argmax(cumulative_power >= percentile)
        mask_percentile = np.arange(len(power)) <= idx_percentile
        return mask_percentile

    keep_mask = _filter_l(power_uphi+power_uthe)
    if np.sum(~keep_mask)==0:
        keep_mask[-1] = False

    l_keep = l_array[keep_mask]
    l_discard = l_array[~keep_mask]
    fl_uphi_keep = fl_uphi_sym[keep_mask]
    fl_uthe_keep = fl_uthe_sym[keep_mask]
    fl_uphi_discard = fl_uphi_sym[~keep_mask]
    fl_uthe_discard = fl_uthe_sym[~keep_mask]

    P_keep = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_keep
    ])
    P_discard = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_discard
    ])

    uphi_smooth = np.sum(fl_uphi_keep[:, None] * P_keep, axis=0)
    uthe_smooth = np.sum(fl_uthe_keep[:, None] * P_keep, axis=0)

    def _monte_carlo_errorbars(fl_discard, P_discard, num_samples=num_samples):

        f_random = []
        dof = 2
        for FL_abs in np.abs(fl_discard):
            f_random.append(np.random.chisquare(df=dof, size=num_samples) * FL_abs * np.exp(1j*np.random.uniform(-np.pi,np.pi,size=num_samples))/dof)
        f_random = np.array(f_random)
        samples_real = []
        samples_imag = []

        for j in range(num_samples):
            u_sample = np.sum(f_random[:, j, None] * P_discard, axis=0)
            samples_real.append(np.real(u_sample))
            samples_imag.append(np.imag(u_sample))

        std_real = np.std(samples_real, axis=0)
        std_imag = np.std(samples_imag, axis=0)
        return std_real, std_imag, samples_real, samples_imag

    uphi_error_real, uphi_error_imag, uphi_samples_real, uphi_samples_imag = _monte_carlo_errorbars(
        fl_uphi_discard, P_discard, num_samples=num_samples)
    uthe_error_real, uthe_error_imag, uthe_samples_real, uthe_samples_imag = _monte_carlo_errorbars(
        fl_uthe_discard, P_discard, num_samples=num_samples)

    rs_smooth = 0.5 * (uphi_smooth.real * uthe_smooth.real + uphi_smooth.imag * uthe_smooth.imag)
    samples_rs = []
    for j in range(num_samples):
        samples_rs.append(0.5 * ((uphi_smooth.real + uphi_samples_real[j]) * (uthe_smooth.real + uthe_samples_real[j]) + (uphi_smooth.imag + uphi_samples_imag[j]) * (uthe_smooth.imag + uthe_samples_imag[j])))
    rs_error = np.std(samples_rs, axis=0)

    return uphi_smooth, uthe_smooth, uphi_error_real, uphi_error_imag, uthe_error_real, uthe_error_imag, rs_smooth, rs_error, l_array, fl_uphi_sym, fl_uthe_sym, keep_mask



## focus on RS instead of individual components and get cutoff an an input parameter
def project_onto_legendre_rs(ef_uphi, ef_uthe, lats, symmetryuphi='-', num_samples=10000, l_cutoff=25):
    theta = np.deg2rad(90 - lats)
    dtheta = theta[1] - theta[0]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    ef_uphi = np.nan_to_num(ef_uphi)
    ef_uthe = np.nan_to_num(ef_uthe)
    rs = 0.5 * (ef_uphi.real * ef_uthe.real + ef_uphi.imag * ef_uthe.imag)

    l_array = np.arange(36)
    fl_uphi = np.zeros_like(l_array, dtype=np.complex128)
    fl_uthe = np.zeros_like(l_array, dtype=np.complex128)
    fl_rs = np.zeros_like(l_array, dtype=np.complex128)

    for l in l_array:
        norm = np.sqrt((2 * l + 1) / 2)
        P_l = legendre(l)(cos_theta)
        fl_uphi[l] = integrate.simpson(y=ef_uphi * P_l * sin_theta * norm, x=theta, dx=dtheta)
        fl_uthe[l] = integrate.simpson(y=ef_uthe * P_l * sin_theta * norm, x=theta, dx=dtheta)
        fl_rs[l] = integrate.simpson(y=rs * P_l * sin_theta * norm, x=theta, dx=dtheta)

    fl_uphi_sym = fl_uphi.copy()
    fl_uthe_sym = fl_uthe.copy()
    fl_rs_sym = fl_rs.copy()
    if symmetryuphi == '-':
        fl_uphi_sym[0::2] = 0.
        fl_uthe_sym[1::2] = 0.
    elif symmetryuphi == '+':
        fl_uphi_sym[1::2] = 0.
        fl_uthe_sym[0::2] = 0.
    fl_rs_sym[0::2] = 0.

    keep_mask = l_array <= l_cutoff

    l_keep = l_array[keep_mask]
    l_discard = l_array[~keep_mask]
    fl_uphi_keep = fl_uphi_sym[keep_mask]
    fl_uthe_keep = fl_uthe_sym[keep_mask]
    fl_uphi_discard = fl_uphi_sym[~keep_mask]
    fl_uthe_discard = fl_uthe_sym[~keep_mask]

    P_keep = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_keep
    ])
    P_discard = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_discard
    ])

    uphi_smooth = np.sum(fl_uphi_keep[:, None] * P_keep, axis=0)
    uthe_smooth = np.sum(fl_uthe_keep[:, None] * P_keep, axis=0)

    def _monte_carlo_errorbars(fl_discard, P_discard, num_samples=num_samples):

        f_random = []
        dof = 2
        for FL_abs in np.abs(fl_discard):
            f_random.append(np.random.chisquare(df=dof, size=num_samples) * FL_abs * np.exp(1j*np.random.uniform(-np.pi,np.pi,size=num_samples))/dof)
        f_random = np.array(f_random)
        samples_real = []
        samples_imag = []

        for j in range(num_samples):
            u_sample = np.sum(f_random[:, j, None] * P_discard, axis=0)
            samples_real.append(np.real(u_sample))
            samples_imag.append(np.imag(u_sample))

        std_real = np.std(samples_real, axis=0)
        std_imag = np.std(samples_imag, axis=0)
        return std_real, std_imag, samples_real, samples_imag

    uphi_error_real, uphi_error_imag, uphi_samples_real, uphi_samples_imag = _monte_carlo_errorbars(
        fl_uphi_discard, P_discard, num_samples=num_samples)
    uthe_error_real, uthe_error_imag, uthe_samples_real, uthe_samples_imag = _monte_carlo_errorbars(
        fl_uthe_discard, P_discard, num_samples=num_samples)

    rs_smooth = 0.5 * (uphi_smooth.real * uthe_smooth.real + uphi_smooth.imag * uthe_smooth.imag)
    samples_rs = []
    for j in range(num_samples):
        samples_rs.append(0.5 * ((uphi_smooth.real + uphi_samples_real[j]) * (uthe_smooth.real + uthe_samples_real[j]) + (uphi_smooth.imag + uphi_samples_imag[j]) * (uthe_smooth.imag + uthe_samples_imag[j])))
    rs_error = np.std(samples_rs, axis=0)

    return uphi_smooth, uthe_smooth, uphi_error_real, uphi_error_imag, uthe_error_real, uthe_error_imag, rs_smooth, rs_error, l_array, fl_uphi_sym, fl_uthe_sym, fl_rs_sym, keep_mask


def derivative_legendre(ef, lats, symmetry='-', l_cutoff=25):

    theta = np.deg2rad(90 - lats)
    dtheta = theta[1] - theta[0]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    ef = np.nan_to_num(ef)

    l_array = np.arange(36)
    fl = np.zeros_like(l_array, dtype=np.complex128)

    for l in l_array[1:]:
        norm = np.sqrt((2 * l + 1) / 2)
        P_l = legendre(l)(cos_theta)
        fl[l] = integrate.simpson(y=ef * P_l * sin_theta * norm, x=theta, dx=dtheta)

    dfl = legder(fl, m=1)
    dydt = legval(cos_theta, dfl)
    return dydt


def project_onto_legendre_1c(ef, lats, symmetry='-', percentile=0.95, method='power', l_cutoff=25):
    theta = np.deg2rad(90 - lats)
    dtheta = theta[1] - theta[0]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    ef = np.nan_to_num(ef)

    l_array = np.arange(36)
    fl = np.zeros_like(l_array, dtype=np.complex128)

    for l in l_array:
        norm = np.sqrt((2 * l + 1) / 2)
        P_l = legendre(l)(cos_theta)
        fl[l] = integrate.simpson(y=ef * P_l * sin_theta * norm, x=theta, dx=dtheta)

    if symmetry == '-':
        l = l_array[1::2]
        fl_sym = fl[1::2]
    elif symmetry == '+':
        l = l_array[0::2]
        fl_sym = fl[0::2]
    else:
        l = l_array
        fl_sym = fl

    power = np.abs(fl_sym)**2

    def _filter_l(power):
        total_power = np.sum(power)
        cumulative_power = np.cumsum(power) / total_power
        idx_percentile = np.argmax(cumulative_power >= percentile)
        mask_percentile = np.arange(len(power)) <= idx_percentile
        return mask_percentile

    if method=='power':
        keep_mask = _filter_l(power)
        if np.sum(~keep_mask)==0:
            keep_mask[-1] = False

        l_keep = l[keep_mask]
        fl_keep = fl_sym[keep_mask]

        P_keep = np.array([
            np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_keep
        ])
        u_smooth = np.sum(fl_keep[:, None] * P_keep, axis=0)
    elif method=='l_fix':
        keep_mask = l <= l_cutoff
        l_keep = l[keep_mask]
        fl_keep = fl_sym[keep_mask]

        P_keep = np.array([
            np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_keep
        ])
        u_smooth = np.sum(fl_keep[:, None] * P_keep, axis=0)

    return u_smooth, l, fl, keep_mask
