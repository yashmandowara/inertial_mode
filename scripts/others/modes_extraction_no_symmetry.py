# %% ### NO SYMMETRY, DO NOT USE
import numpy as np
from inertial_mode.config import GLOBAL_HS_FITS, SFF_UNSYM_DIR, ensure_dir
ensure_dir(SFF_UNSYM_DIR)
from inertial_mode.pipeline_v2 import (apply_rotation_factor,
                                       calculate_fft_custom_window,
                                       calculate_frequency,
                                       calculate_vort_and_div_shtns,
                                       concatenate_fourier_transforms,
                                       expand_grid_all_lats,
                                       find_rotation_factor,
                                       find_time_dependence, fit_MLE_params,
                                       freq_filter, gen_lat_mask,
                                       get_eigenfunction_2d, noise_mc_v2,
                                       project_time_dependence, read_flowmaps)
from astropy.io import fits

# %%
# reading data
r_idx       = -1
dataset     = 'hmi_rda_05_new_300'
up, ut, lat, lon, r, t, dtt = read_flowmaps(dataset)
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
up = expand_grid_all_lats(up, lat)[0]
ut, lat, colat = expand_grid_all_lats(ut, lat)
lmmax = 30
vort, div = calculate_vort_and_div_shtns(up, ut, colat, lon, lmmax, lmmax)
nt, nr, nlat, nlon = up.shape
lat_anchor = 0
u_factor = 2e-9 * dtt / (nt * nlon * nlon)

# %%
## high res diffrot profile for critical latitude
infile = f'{GLOBAL_HS_FITS}'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - r[r_idx]))

# %%
# symmetry and f transform
freq = calculate_frequency(nt, dtt)
freq_sh = np.fft.fftshift(freq)

ac_type = 'old'
# symmetry
fupm = calculate_fft_custom_window(up, '-', ac_type)
futm = calculate_fft_custom_window(ut, '-', ac_type)
fupp = calculate_fft_custom_window(up, '+', ac_type)
futp = calculate_fft_custom_window(ut, '+', ac_type)
fup = calculate_fft_custom_window(up, 'none', ac_type)
fut = calculate_fft_custom_window(ut, 'none', ac_type)

# %%
# fit for lorentzian parameters - rossby type (ut, equator focused) and freq filter range

DT = 3840; dt = 960
M = [1, 1, 2, 2, 3, 3,4,5,6,7,8,9,10,11,12,13]
FIT_RANGE = [[-250, 50], [-300, 100], [-300, 100], [-400, 50], [-400, 0], [-350, -50], [-350, -50], [-350, -50], [-300, 0], [-300, 0], [-300, 0], [-300, 0], [-300, 0], [-300, 50], [-300, 50], [-300, 50]]
COMP = ['hp-', 'hp+', 'hp-', 'hp+', 'hp+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+', 'lt+']
DO_FIT = [True] + [False] + [True] * 14  # do not fit for second mode, fit for all others

alternate = [[-110,-80]]
a_idx = 0

# %%
for jj in range(len(M)):
    m = M[jj]
    freq_fit_range = FIT_RANGE[jj]
    comp = COMP[jj]
    do_fit = DO_FIT[jj]
    freq_fit = freq_filter(freq, freq_fit_range)

    if   comp[1:]=='p+':
        fmain=fupp
    elif comp[1:]=='p-':
        fmain=fupm
    elif comp[1:]=='t+':
        fmain=futp
    elif comp[1:]=='t-':
        fmain=futm
    if   comp[0]=='h':
        lat_filt = (abs(lat)<=75) & (abs(lat)>=60)
        lat_lims = [-80, 80]
    elif comp[0]=='m':
        lat_filt = (abs(lat)<=60) & (abs(lat)>=30)
        lat_lims = [-72.5, 72.5]
    elif comp[0]=='l':
        lat_filt = (abs(lat)<=15)
        lat_lims = [-60, 60]

    pfit = np.mean(abs(fmain[:,r_idx,lat_filt,m])**2 * u_factor, axis=-1)
    nu0, gamma, A, B, sigma_nu0, (gamma_dn, gamma_up), (A_dn, A_up), (B_dn, B_up) = fit_MLE_params(freq[freq_fit], pfit[freq_fit], estimate_errors=True)
    L_fit_values = [nu0, gamma, A, B]
    filtr = 2*gamma
    freq_filt = [nu0-filtr, nu0+filtr]
    if do_fit==False:
        nu0 = freq[freq_fit][np.argmax(pfit[freq_fit])]
        A = np.max(pfit[freq_fit])
        gamma = 7.5
        freq_filt = alternate[a_idx]
        a_idx += 1


    crit_lat = latMesh[np.argmin(np.abs(m*(om[r_index]-456)-nu0))]
    print(m, comp, nu0, gamma, freq_filt, freq_fit_range)
    freq_filt_idx = freq_filter(freq, freq_filt)
    sym = 'none'
    lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=2)
    time_dep, singular_values = find_time_dependence(concatenate_fourier_transforms([fup, fut]), freq_filt_idx, lat_impt, m, r_idx)
    up_ef, efp_arr = project_time_dependence(fup, freq_filt_idx, time_dep, m)
    ut_ef, eft_arr = project_time_dependence(fut, freq_filt_idx, time_dep, m)

    rotation_factor = find_rotation_factor(ut_ef, lat, lat_anchor)
    up_ef = apply_rotation_factor(up_ef, rotation_factor)
    ut_ef = apply_rotation_factor(ut_ef, rotation_factor)
    err_p, err_t, err_rs = noise_mc_v2(freq_filt_idx, freq, fup, fut, sym, m, lat_lims, r_idx, nlat, lat, lat_anchor, nu0, gamma, A, B, filtr, up_ef, ut_ef)

    ut_ef2d = get_eigenfunction_2d(ut_ef[r_idx], m ,lon)
    up_ef2d = get_eigenfunction_2d(up_ef[r_idx], m ,lon)
    rs = np.mean(ut_ef2d * up_ef2d, axis=-1)

    ### Independent chunks
    t_cm, up_all, ut_all, rs_all  = [], [], [], []
    n_chunks = 4
    for up_c, ut_c, t_c in  zip(np.array_split(up, n_chunks, axis=0),
                                np.array_split(ut, n_chunks, axis=0),
                                np.array_split(t, n_chunks, axis=0)):

        fup_c = calculate_fft_custom_window(up_c, 'none', ac_type)
        fut_c = calculate_fft_custom_window(ut_c, 'none', ac_type)

        freq_c = calculate_frequency(fup_c.shape[0], dtt)
        freq_filt_idx_c = freq_filter(freq_c, freq_filt)
        td_c, s_c = find_time_dependence(concatenate_fourier_transforms([fup_c, fut_c]), freq_filt_idx_c, lat_impt, m, r_idx)
        up_efc, efp_arrc = project_time_dependence(fup_c, freq_filt_idx_c, td_c, m)
        ut_efc, eft_arrc = project_time_dependence(fut_c, freq_filt_idx_c, td_c, m)
        ut_ef2d = get_eigenfunction_2d(ut_efc[r_idx], m ,lon)
        up_ef2d = get_eigenfunction_2d(up_efc[r_idx], m ,lon)
        rsc = np.mean(ut_ef2d * up_ef2d, axis=-1)
        rs_all.append(rsc)
        up_all.append(up_efc)
        ut_all.append(ut_efc)
        t_cm.append((t_c[0]+t_c[-1])/2.)
    t_cm_ind = np.array(t_cm)
    up_all_ind = np.array(up_all)
    ut_all_ind = np.array(ut_all)
    rs_all_ind = np.array(rs_all)

    ### Overlapping chunks
    t_cm, up_all, ut_all, uv_all, ud_all  = [], [], [], [], []
    j = 0
    while (True):
        _c = np.ones_like(t) * np.nan
        _c[j*dt:j*dt+DT] = 1.
        if np.nansum(_c)!=DT:
            break
        up_c, ut_c = up[j*dt:j*dt+DT], ut[j*dt:j*dt+DT]
        freq_c = calculate_frequency(up_c.shape[0], dtt)
        freq_filt_idx_c = freq_filter(freq_c, freq_filt)


        fup_c = calculate_fft_custom_window(up_c, 'none', ac_type)
        fut_c = calculate_fft_custom_window(ut_c, 'none', ac_type)

        td_c, s_c = find_time_dependence(concatenate_fourier_transforms([fup_c, fut_c]), freq_filt_idx_c, lat_impt, m, r_idx)
        up_efc, efp_arrc = project_time_dependence(fup_c, freq_filt_idx_c, td_c, m)
        ut_efc, eft_arrc = project_time_dependence(fut_c, freq_filt_idx_c, td_c, m)
        ut_ef2d = get_eigenfunction_2d(ut_efc[r_idx], m ,lon)
        up_ef2d = get_eigenfunction_2d(up_efc[r_idx], m ,lon)
        qxyc = np.mean(ut_ef2d * up_ef2d, axis=-1)
        rs_all.append(qxyc)
        up_all.append(up_efc)
        ut_all.append(ut_efc)
        t_cm.append((t[j*dt]+t[j*dt+DT])/2.)
        j = j+1
    t_cm_mavg = np.array(t_cm)
    up_all_mavg = np.array(up_all)
    ut_all_mavg = np.array(ut_all)
    rs_all_mavg = np.array(rs_all)

    ### active sun
    t_mask = (t>=2012) & (t<=2015)
    up_act, ut_act, t_act = up[t_mask], ut[t_mask], t[t_mask]
    fup_a = calculate_fft_custom_window(up_act, 'none', ac_type)
    fut_a = calculate_fft_custom_window(ut_act, 'none', ac_type)
    freq_a = calculate_frequency(fup_a.shape[0], dtt)
    freq_filt_idx_a = freq_filter(freq_a, freq_filt)
    td_a, s_a = find_time_dependence(concatenate_fourier_transforms([fup_a, fut_a]), freq_filt_idx_a, lat_impt, m, r_idx)
    up_efa, efp_arra = project_time_dependence(fup_a, freq_filt_idx_a, td_a, m)
    ut_efa, eft_arra = project_time_dependence(fut_a, freq_filt_idx_a, td_a, m)
    rs_a = (up_efa.real * ut_efa.real + up_efa.imag * ut_efa.imag)/2

    ### quiet sun
    t_mask = (t>=2018) & (t<=2021)
    up_qui, ut_qui, t_qui = up[t_mask], ut[t_mask], t[t_mask]

    fup_q = calculate_fft_custom_window(up_qui, 'none', ac_type)
    fut_q = calculate_fft_custom_window(ut_qui, 'none', ac_type)

    freq_q = calculate_frequency(fup_q.shape[0], dtt)
    freq_filt_idx_q = freq_filter(freq_q, freq_filt)
    td_q, s_q = find_time_dependence(concatenate_fourier_transforms([fup_q, fut_q]), freq_filt_idx_q, lat_impt, m, r_idx)
    up_efq, efp_arrq = project_time_dependence(fup_q, freq_filt_idx_q, td_q, m)
    ut_efq, eft_arrq = project_time_dependence(fut_q, freq_filt_idx_q, td_q, m)
    rs_q = (up_efq.real * ut_efq.real + up_efq.imag * ut_efq.imag)/2

    ffname = f'{SFF_UNSYM_DIR}/{dataset}_{m}_{comp}_{np.round(nu0)}.npz'
    np.savez(ffname,
        up_ef=up_ef, ut_ef=ut_ef, lat=lat, lon=lon, rs=rs, lat_lims=lat_lims, efp_arr=efp_arr, eft_arr=eft_arr,
        up_all_ind=up_all_ind, ut_all_ind=ut_all_ind, rs_all_ind=rs_all_ind, t_cm_ind=t_cm_ind,
        up_all_mavg=up_all_mavg, ut_all_mavg=ut_all_mavg, rs_all_mavg=rs_all_mavg, t_cm_mavg=t_cm_mavg,
        time_dep=time_dep, s=singular_values, freq_bins=freq_filt_idx, t=t, freq_filt=freq_filt,
        nu0=nu0, gamma=gamma, A=A, B=B, filtr=filtr, crit_lat=crit_lat, fit_range=freq_fit_range,
        freq=freq, pfit=pfit, freq_fit=freq_fit, do_fit=do_fit, L_fit_values=L_fit_values,
        up_efa=up_efa, ut_efa=ut_efa, rs_efa=rs_a, t_efa=t_act,
        up_efq=up_efq, ut_efq=ut_efq, rs_efq=rs_q, t_efq=t_qui,
        sigma_nu0=sigma_nu0, sigma_gamma=(gamma_dn, gamma_up), sigma_A=(A_dn, A_up), sigma_B=(B_dn, B_up))
    print(ffname)

# %%
