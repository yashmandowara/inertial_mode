import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
from scipy.special import legendre

def monte_carlo_errorbars(theta, l_discard, fl_discard, num_samples=1000):
    P = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_discard
    ])  # shape (num_l, num_theta)

    samples_real = []
    samples_imag = []

    for _ in range(num_samples):
        phases = np.exp(1j * 2 * np.pi * np.random.rand(len(fl_discard)))
        f_random = np.abs(fl_discard) * phases
        u_sample = np.sum(f_random[:, None] * P, axis=0)
        samples_real.append(np.real(u_sample))
        samples_imag.append(np.imag(u_sample))

    std_real = np.std(samples_real, axis=0)
    std_imag = np.std(samples_imag, axis=0)
    return std_real, std_imag

def monte_carlo_errorbars_product(theta, l_discard_uphi, fl_discard_uphi, l_keep_uphi, fl_keep_uphi, l_discard_uthe, fl_discard_uthe, l_keep_uthe, fl_keep_uthe, num_samples=1000):
    l_discard_uphi = np.array(l_discard_uphi)
    l_discard_uthe = np.array(l_discard_uthe)
    l_keep_uphi = np.array(l_keep_uphi)
    l_keep_uthe = np.array(l_keep_uthe)
    theta = np.array(theta)
    fl_discard_uphi = np.array(fl_discard_uphi)
    fl_discard_uthe = np.array(fl_discard_uthe)
    fl_keep_uphi = np.array(fl_keep_uphi)
    fl_keep_uthe = np.array(fl_keep_uthe)
    P_discard_uphi = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_discard_uphi
    ])  # shape (num_l, num_theta)
    P_discard_uthe = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_discard_uthe
    ])  # shape (num_l, num_theta)
    P_keep_uphi = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_keep_uphi
    ])  # shape (num_l, num_theta)
    P_keep_uthe = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_keep_uthe
    ])  # shape (num_l, num_theta)

    samples_rs = []

    for _ in range(num_samples):
        phases = np.exp(1j * 2 * np.pi * np.random.rand(len(fl_discard_uphi)))
        f_random_uphi = np.abs(fl_discard_uphi) * phases
        # print(f_random_uphi.shape, P_discard_uphi.shape, P_keep_uphi.shape, fl_keep_uphi.shape, f_random_uphi, P_discard_uphi, P_keep_uphi, fl_keep_uphi)
        uphi_sample = np.sum(f_random_uphi[:, None] * P_discard_uphi, axis=0) + np.sum(fl_keep_uphi[:, None] * P_keep_uphi, axis=0)
        phases = np.exp(1j * 2 * np.pi * np.random.rand(len(fl_discard_uthe)))
        f_random_uthe = np.abs(fl_discard_uthe) * phases
        uthe_sample = np.sum(fl_discard_uthe[:, None] * P_discard_uthe, axis=0) + np.sum(fl_keep_uthe[:, None] * P_keep_uthe, axis=0)
        samples_rs.append(0.5 * (uphi_sample.real * uthe_sample.real + uphi_sample.imag * uthe_sample.imag))
    std_rs = np.std(samples_rs, axis=0)
    return std_rs

def monte_carlo_legendre_error_random_amp_phase(theta_array, discarded_fl, l_array, num_samples=500):
    """
    Monte Carlo error estimate using randomized amplitude and phase of discarded Legendre coefficients.

    Parameters:
    - theta_array: 1D array of colatitude in radians.
    - discarded_fl: array of discarded complex Legendre coefficients.
    - l_array: array of corresponding l values for discarded_fl.
    - num_trials: number of Monte Carlo samples.

    Returns:
    - std_real: 1D array of standard deviation of real part at each theta.
    - std_imag: 1D array of standard deviation of imaginary part at each theta.
    """
    theta_array = np.array(theta_array)
    n_theta = len(theta_array)
    trials = np.zeros((num_trials, n_theta), dtype=np.complex128)

    # Loop over trials
    for i in range(num_trials):
        u_recon = np.zeros(n_theta, dtype=np.complex128)
        for fl, l in zip(discarded_fl, l_array):
            amp_mean = np.abs(fl)
            amp_std = 0.2 * amp_mean  # You can adjust 20% std based on confidence
            amp_sample = np.random.normal(loc=amp_mean, scale=amp_std)
            phase = np.random.uniform(0, 2 * np.pi)
            fl_sample = amp_sample * np.exp(1j * phase)

            norm = np.sqrt((2*l + 1)/2)
            pl = norm * legendre(l)(np.cos(theta_array))
            u_recon += fl_sample * pl

        trials[i] = u_recon

    std_real = np.std(trials.real, axis=0)
    std_imag = np.std(trials.imag, axis=0)
    return std_real, std_imag

def fl_errorbars(theta, l_discard, fl_discard):
    P = np.array([
        np.sqrt((2 * l + 1) / 2) * legendre(l)(np.cos(theta)) for l in l_discard
    ])
    u_total = np.sum(np.array([f * p for f, p in zip(fl_discard, P)]), axis=0)
    return np.abs(u_total), np.abs(u_total)

def project_onto_legendre(
    ef_uphi, ef_uthe, lats,
    symmetryuphi='-', l_max=21,
    l_theory_cutoff=15, noise_factor=3,
    num_mc_samples=500, error_method='monte_carlo'
):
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

    if symmetryuphi == '-':
        l_uphi = l_array[1::2]
        l_uthe = l_array[0::2]
        fl_uphi_sym = fl_uphi[1::2]
        fl_uthe_sym = fl_uthe[0::2]
    else:
        l_uphi = l_array[0::2]
        l_uthe = l_array[1::2]
        fl_uphi_sym = fl_uphi[0::2]
        fl_uthe_sym = fl_uthe[1::2]

    power_uphi = np.abs(fl_uphi_sym)**2
    power_uthe = np.abs(fl_uthe_sym)**2

    def filter_l(power, l_vals):
        total_power = np.sum(power)
        cumulative_power = np.cumsum(power) / total_power
        idx_95 = np.argmax(cumulative_power >= 0.95)
        noise_floor = np.median(power[-10:])
        mask_95 = np.arange(len(power)) <= idx_95
        mask_noise = power > noise_factor * noise_floor
        mask_low = l_vals <= l_theory_cutoff
        mask_high = (l_vals > l_theory_cutoff) & mask_95 & mask_noise
        # print(mask_low, mask_high)
        return mask_low | mask_high

    keep_mask_uphi = filter_l(power_uphi, l_uphi)
    keep_mask_uthe = filter_l(power_uthe, l_uthe)

    l_uphi_keep = l_uphi[keep_mask_uphi]
    l_uthe_keep = l_uthe[keep_mask_uthe]

    # print(f"u_phi: keeping \u2113 = {l_uphi_keep}")
    # print(f"u_theta: keeping \u2113 = {l_uthe_keep}")

    uphi_recon = np.zeros_like(theta, dtype=np.complex128)
    uthe_recon = np.zeros_like(theta, dtype=np.complex128)

    for l in l_array:
        if l >= l_max:
            continue
        norm = np.sqrt((2 * l + 1) / 2)
        P_l = legendre(l)(cos_theta)
        if l in l_uphi_keep:
            uphi_recon += fl_uphi[l] * norm * P_l
        if l in l_uthe_keep:
            uthe_recon += fl_uthe[l] * norm * P_l

    l_discard_uphi = [l for l in l_array if l not in l_uphi_keep and l > l_max]
    l_discard_uthe = [l for l in l_array if l not in l_uthe_keep and l > l_max]
    l_keep_uphi = [l for l in l_array if l not in l_discard_uphi]
    l_keep_uthe = [l for l in l_array if l not in l_discard_uthe]
    # print(f"u_phi: discarding \u2113 = {l_discard_uphi}")
    # print(f"u_theta: discarding \u2113 = {l_discard_uthe}")

    fl_discard_uphi = [fl_uphi[l] for l in l_discard_uphi]
    fl_discard_uthe = [fl_uthe[l] for l in l_discard_uthe]
    fl_keep_uphi = [fl_uphi[l] for l in l_keep_uphi]
    fl_keep_uthe = [fl_uthe[l] for l in l_keep_uthe]

    if error_method == 'monte_carlo':
        uphi_err_real, uphi_err_imag = monte_carlo_errorbars(theta, l_discard_uphi, fl_discard_uphi, num_samples=num_mc_samples)
        uthe_err_real, uthe_err_imag = monte_carlo_errorbars(theta, l_discard_uthe, fl_discard_uthe, num_samples=num_mc_samples)
        rs_err = monte_carlo_errorbars_product(theta, l_discard_uphi, fl_discard_uphi, l_keep_uphi, fl_keep_uphi, l_discard_uthe, fl_discard_uthe, l_keep_uthe, fl_keep_uthe, num_samples=num_mc_samples)
    elif error_method == 'fl_sum':
        uphi_err_real, uphi_err_imag = fl_errorbars(theta, l_discard_uphi, fl_discard_uphi)
        uthe_err_real, uthe_err_imag = fl_errorbars(theta, l_discard_uthe, fl_discard_uthe)
    elif error_method == 'monte_carlo_amp':
        uphi_err_real, uphi_err_imag = monte_carlo_legendre_error_random_amp_phase(theta, fl_discard_uphi, l_discard_uphi, num_samples=num_mc_samples)
        uthe_err_real, uthe_err_imag = monte_carlo_legendre_error_random_amp_phase(theta, fl_discard_uthe, l_discard_uthe, num_samples=num_mc_samples)
    else:
        raise ValueError("Unknown error_method. Use 'monte_carlo' or 'fl_sum'")

    theta_deg = np.rad2deg(theta)
    equator_idx = np.argmin(np.abs(theta_deg - 90))
    phase = -1j * np.angle(uthe_recon[equator_idx])
    uphi_recon *= np.exp(phase)
    uthe_recon *= np.exp(phase)
    rs_recon = 0.5 * (uphi_recon.real * uthe_recon.real + uphi_recon.imag * uthe_recon.imag)

    return uphi_recon, uthe_recon, uphi_err_real, uphi_err_imag, uthe_err_real, uthe_err_imag, rs_recon, rs_err
